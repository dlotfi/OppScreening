import glob
import sys, os
import argparse

# Add DINO-Reg directory to system path for module imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'DINO-Reg'))

import numpy as np
import torch
from scipy.ndimage import zoom
from dinov2.eval.setup import build_model_for_eval
from dinov2.configs import load_and_merge_config
import torchvision.transforms as tt
import nibabel as nib
from skimage.transform import resize
from sklearn.decomposition import PCA
import time

from convex_adam_utils import *
import einops
from utils.img_operations import pca_lowrank_transform, to_lungCT_window
from utils.convexAdam_3D import convex_adam_3d_param
from scipy.ndimage import map_coordinates

# --- Configuration ---
configs = {
    'smooth_weight' : 2,
    'lr' : 3,
    'num_iter' : 1000,
    'feature_size' : (112, 96), # Downsampled feature map size (H, W)
    'useSavedPCA' : False,
    'DINOReg_useMask' : True,
    'iter_smooth_num': 5,
    'iter_smooth_kernel': 7,
    'reg_featureDim': 24, # Number of PCA components
}
"""
'smooth_weight': This is a regularization parameter that controls the smoothness of the calculated deformation field. 
    A higher value will produce a smoother, more gradual transformation, which can help prevent unrealistic distortions.
    It's the lambda_weight in the optimization function.
'lr': This stands for "learning rate." It determines the step size that the ConvexAdam optimizer takes during each
    iteration as it searches for the best alignment.
'num_iter': This is the total number of optimization iterations to run. More iterations can lead to a more accurate
    registration but will increase the processing time.
'feature_size': This sets the spatial dimensions (Height, Width) of the feature maps extracted by the DINO model.
    The images are resized so that the DINO feature maps have this size. This is done to reduce memory usage and 
    computational load during the optimization step.
'useSavedPCA': A boolean flag. If this were set to True, the script would attempt to load a pre-computed PCA 
    transformation. Since it's False, it calculates a new PCA for each image pair.
'DINOReg_useMask': A boolean flag to control whether to use masks during registration. In your script, the 
    case_preprocess function generates body masks to focus the registration on the patient's anatomy and ignore the background.
'iter_smooth_num': The number of times a smoothing filter is applied to the displacement field within each 
    optimization iteration.
'iter_smooth_kernel': The kernel size (e.g., 7x7x7) of the smoothing filter applied at each iteration. A larger kernel
    results in more aggressive smoothing.
'reg_featureDim': This is the number of dimensions to keep after applying PCA to the DINO features. It reduces the
    high-dimensional features (1024) to a much smaller number (24) to make the optimization faster and more stable.
"""
# --- End Configuration ---


def _ras_to_lps(x):
    x = np.asarray(x).copy()
    x[..., 0] *= -1
    x[..., 1] *= -1
    return x

def _lps_box_to_ras_minmax(lps_min, lps_max):
    # Convert LPS min/max box to corresponding RAS min/max
    ras_min = np.array([-lps_max[0], -lps_max[1], lps_min[2]])
    ras_max = np.array([-lps_min[0], -lps_min[1], lps_max[2]])
    return ras_min, ras_max

def get_physical_bounding_box(img_nifti):
    """
    Return (min_lps, max_lps) physical bounding box.
    NIfTI affine assumed RAS; convert to LPS to match SimpleITK / Elastix logging.
    """
    shape = img_nifti.shape
    affine = img_nifti.affine
    corners_vox = np.array([
        [0, 0, 0, 1],
        [shape[0]-1, 0, 0, 1],
        [0, shape[1]-1, 0, 1],
        [0, 0, shape[2]-1, 1],
        [shape[0]-1, shape[1]-1, 0, 1],
        [shape[0]-1, 0, shape[2]-1, 1],
        [0, shape[1]-1, shape[2]-1, 1],
        [shape[0]-1, shape[1]-1, shape[2]-1, 1]
    ]).T
    corners_ras = (affine @ corners_vox)[:3, :].T
    corners_lps = _ras_to_lps(corners_ras)
    return corners_lps.min(axis=0), corners_lps.max(axis=0)

def crop_nifti_to_physical_space(img_nifti, common_min_lps, common_max_lps):
    """
    Crop image to LPS-space bounding box (common_min_lps/common_max_lps).
    Steps imitate Elastix:
      1. Convert LPS box to RAS box.
      2. Transform each corner (min & max) separately to voxel.
      3. Round, reorder, clamp, slice.
    """
    affine = img_nifti.affine
    inv_affine = np.linalg.inv(affine)

    ras_min, ras_max = _lps_box_to_ras_minmax(common_min_lps, common_max_lps)

    # Transform each point independently (homogeneous)
    def phys_to_vox(pt_ras):
        pt_h = np.append(pt_ras, 1.0)
        return (inv_affine @ pt_h)[:3]

    start_idx_f = phys_to_vox(ras_min)
    end_idx_f   = phys_to_vox(ras_max)

    start_idx = np.round(start_idx_f).astype(int)
    end_idx   = np.round(end_idx_f).astype(int)

    # Order like Elastix (min per axis, then size)
    ordered_start = np.minimum(start_idx, end_idx)
    ordered_end   = np.maximum(start_idx, end_idx)

    # Clamp
    shape = np.array(img_nifti.shape)
    ordered_start = np.clip(ordered_start, 0, shape - 1)
    ordered_end   = np.clip(ordered_end,   0, shape - 1)

    slices = tuple(slice(s, e + 1) for s, e in zip(ordered_start, ordered_end))
    cropped_data = img_nifti.get_fdata()[slices]

    # New affine origin = physical coord (RAS) of voxel ordered_start
    origin_vox = np.append(ordered_start, 1)
    new_affine = affine.copy()
    new_affine[:3, 3] = (affine @ origin_vox)[:3]

    return nib.Nifti1Image(cropped_data, new_affine, img_nifti.header)


class DinoReg:
    def __init__(self, device_id=0, feat_size=(80,80)):
        self.device_id = device_id
        self.transform = tt.Compose([])
        self.embed_dim = 1024
        self.patch_size = 14
        self.model = self.load_model()
        self.img_size = (self.patch_size * feat_size[0], self.patch_size * feat_size[1])
        self.feature_height = feat_size[0]
        self.feature_width = feat_size[1]
        self.reg_featureDim = configs['reg_featureDim']

    def load_model(self):
        conf_fn = os.path.join(os.path.dirname(__file__), 'DINO-Reg/dinov2/configs/eval/vitl14_reg4_pretrain')
        model_fn = os.path.join(os.path.dirname(__file__), 'DINO-Reg/models/dinov2/dinov2_vitl14_reg4_pretrain.pth')
        model_url = 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth'

        if not os.path.exists(model_fn):
            import urllib.request
            os.makedirs(os.path.dirname(model_fn), exist_ok=True)
            print(f"Downloading DINOv2 model from {model_url} to {model_fn}...")
            urllib.request.urlretrieve(model_url, model_fn)
            print("Download complete.")
        else:
            print("DINOv2 model found.")

        conf = load_and_merge_config(conf_fn)
        model = build_model_for_eval(conf, model_fn)
        model.to(device=torch.device('cuda', self.device_id))
        return model

    def extract_dinov2_feature(self, input_array):
        input_rgb_array = input_array[np.newaxis, :, :, :]
        input_tensor = torch.Tensor(np.transpose(input_rgb_array, [0, 3, 1, 2]))
        input_tensor = self.transform(input_tensor)
        feature_array = self.model.forward_features(input_tensor.to(device=torch.device('cuda', self.device_id)))['x_norm_patchtokens'].detach().cpu().numpy()
        del input_tensor
        return feature_array

    def encode_3d_gap(self, input_arr, gap=3):
        _, _, slice_num = input_arr.shape

        input_arr_resized = resize(input_arr, (self.feature_height * self.patch_size, self.feature_width * self.patch_size, slice_num), anti_aliasing=True)
        
        img_feature = np.zeros([self.feature_height * self.feature_width, slice_num, self.embed_dim], dtype=np.float32)
        encoding_slice_idx = np.arange(0, slice_num, gap).tolist()
        if slice_num - 1 not in encoding_slice_idx:
            encoding_slice_idx.append(slice_num - 1)

        for i, slice_id in enumerate(encoding_slice_idx):
            input_slice = input_arr_resized[:, :, slice_id, np.newaxis]
            input_slice = np.repeat(input_slice, 3, axis=2)
            feature = self.extract_dinov2_feature(input_slice)
            feature = einops.rearrange(feature, '1 n c -> n c')
            img_feature[:, slice_id, :] = feature
            print(f"\rEncoded slice {i+1}/{len(encoding_slice_idx)}", end="")

        # Linear interpolation for gapped slices
        for i in range(len(encoding_slice_idx) - 1):
            start_idx, end_idx = encoding_slice_idx[i], encoding_slice_idx[i+1]
            if end_idx - start_idx > 1:
                start_feat = img_feature[:, start_idx, :]
                end_feat = img_feature[:, end_idx, :]
                for j in range(1, end_idx - start_idx):
                    interp_slice_idx = start_idx + j
                    weight = j / (end_idx - start_idx)
                    img_feature[:, interp_slice_idx, :] = (1 - weight) * start_feat + weight * end_feat
        print()
        return img_feature.reshape([self.feature_height * self.feature_width * slice_num, self.embed_dim]), slice_num

    def case_preprocess(self, mov_arr, fix_arr):
        # Apply a soft-tissue window for abdominal CT and normalize to [0, 1]
        fix_arr_norm = to_lungCT_window(fix_arr, wl=40, ww=400)
        mov_arr_norm = to_lungCT_window(mov_arr, wl=40, ww=400)

        # Create a body mask by thresholding air outside the body
        mask_fixed = (fix_arr > -500).astype(np.float32)
        mask_moving = (mov_arr > -500).astype(np.float32)

        return mov_arr_norm, fix_arr_norm, mask_fixed, mask_moving

    def case_inference(self, mov_arr, fix_arr):
        orig_img_shape = fix_arr.shape
        
        # 1. Preprocess
        mov_arr_proc, fix_arr_proc, mask_moving_arr, mask_fixed_arr = self.case_preprocess(mov_arr, fix_arr)
        print('Preprocessed images.')

        # 2. Feature Extraction
        mov_feature, mov_slice_num = self.encode_3d_gap(mov_arr_proc, gap=3)
        fix_feature, fix_slice_num = self.encode_3d_gap(fix_arr_proc, gap=3)
        print('Extracted DINO features.')

        # 3. PCA
        all_features = np.concatenate([mov_feature, fix_feature], axis=0)
        reduced_patches, _ = pca_lowrank_transform(all_features, self.reg_featureDim)
        
        mov_pca = reduced_patches[:mov_feature.shape[0], :]
        fix_pca = reduced_patches[mov_feature.shape[0]:, :]
        
        mov_pca = mov_pca.reshape([self.feature_height, self.feature_width, mov_slice_num, -1])
        fix_pca = fix_pca.reshape([self.feature_height, self.feature_width, fix_slice_num, -1])
        print('PCA complete.')

        # 4. ConvexAdam on low-resolution features
        print('Starting ConvexAdam optimization on downsampled features...')
        disp_low_res = convex_adam_3d_param(
            fix_pca.numpy(),
            mov_pca.numpy(),
            loss_func="SSD",
            grid_sp_adam=1,
            lambda_weight=configs['smooth_weight'],
            selected_niter=configs['num_iter'],
            lr=configs['lr'],
            iter_smooth_kernel=configs['iter_smooth_kernel'],
            iter_smooth_num=configs['iter_smooth_num'],
            end_smooth_kernel=1,
            final_upsample=1  # No upsampling inside convex_adam
        )
        print('Optimization finished.')

        # 5. Upsample displacement field to original resolution
        print('Upsampling displacement field...')
        disp_high_res = np.zeros((orig_img_shape[0], orig_img_shape[1], orig_img_shape[2], 3), dtype=np.float32)
        for i in range(3):
            # Upsample each component of the displacement field
            zoomed_disp = zoom(disp_low_res[:, :, :, i], 
                               (orig_img_shape[0] / disp_low_res.shape[0],
                                orig_img_shape[1] / disp_low_res.shape[1],
                                orig_img_shape[2] / disp_low_res.shape[2]),
                               order=2) # Use quadratic interpolation
            # Scale displacement values
            disp_high_res[:, :, :, i] = zoomed_disp * (orig_img_shape[i % 3] / disp_low_res.shape[i % 3])

        return disp_high_res

def main():
    parser = argparse.ArgumentParser(description='Register multi-phase CT images to the Non-contrast phase using DINO-Reg.')
    parser.add_argument('--cts_dir', type=str, required=True, help='Directory containing the CT scans.')
    parser.add_argument('--rois_dir', type=str, required=True, help='Directory containing the ROI annotations.')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save the registered images and ROIs.')
    args = parser.parse_args()

    output_cts_dir = os.path.join(args.output_dir, 'CTs')
    output_rois_dir = os.path.join(args.output_dir, 'ROIs')
    os.makedirs(output_cts_dir, exist_ok=True)
    os.makedirs(output_rois_dir, exist_ok=True)
    error_log_path = os.path.join(args.output_dir, 'registration_errors.log')
    cropping_log_path = os.path.join(args.output_dir, 'cropping_details.log')

    # Group files by examination number
    examinations = {}
    for f in os.listdir(args.cts_dir):
        if f.endswith('.nii.gz'):
            base_name = f.replace('.nii.gz', '')
            if base_name.endswith(('A', 'P', 'D')):
                exam_no = base_name[:-1]
                phase_postfix = base_name[-1]
            else:
                exam_no = base_name
                phase_postfix = '' # Non-contrast

            if exam_no not in examinations:
                examinations[exam_no] = {}
            examinations[exam_no][phase_postfix] = f

    dino_reg = DinoReg(feat_size=configs['feature_size'])

    for exam_no, phases in examinations.items():
        if '' not in phases:
            print(f"Non-contrast phase not found for examination {exam_no}. Skipping.")
            continue

        # Load images & compute LPS bounding boxes
        images_in_exam = {}
        image_bounding_boxes = {}
        for phase_postfix, image_name in phases.items():
            image_path = os.path.join(args.cts_dir, image_name)
            img = nib.load(image_path)
            images_in_exam[phase_postfix] = img
            image_bounding_boxes[image_name] = get_physical_bounding_box(img)  # (min_lps, max_lps)

        # Common LPS intersection (identical to Elastix logic)
        all_mins = np.array([bb[0] for bb in image_bounding_boxes.values()])
        all_maxs = np.array([bb[1] for bb in image_bounding_boxes.values()])
        common_min = all_mins.max(axis=0)  # LPS
        common_max = all_maxs.min(axis=0)  # LPS
        if np.any(common_min >= common_max):
            error_message = f"Skipping examination {exam_no} due to no common overlapping region.\n"
            print(error_message)
            with open(error_log_path, 'a') as log_file:
                log_file.write(error_message)
            continue

        needs_cropping_in_exam = any(
            not (np.allclose(bb[0], common_min) and np.allclose(bb[1], common_max))
            for bb in image_bounding_boxes.values()
        )
        if needs_cropping_in_exam:
            with open(cropping_log_path, 'a') as log_file:
                log_file.write(f"--- Examination: {exam_no} ---\n")
                log_file.write(f"Common physical space min: {common_min}, max: {common_max}\n")

        # Crop images with LPS box
        cropped_images = {}
        for phase_postfix, img in images_in_exam.items():
            image_name = phases[phase_postfix]
            original_bbox = image_bounding_boxes[image_name]
            needs_cropping = not (np.allclose(original_bbox[0], common_min) and np.allclose(original_bbox[1], common_max))
            cropped_img = crop_nifti_to_physical_space(img, common_min, common_max)
            cropped_images[phase_postfix] = cropped_img
            if needs_cropping and needs_cropping_in_exam:
                with open(cropping_log_path, 'a') as log_file:
                    log_file.write(f"Image: {image_name}\n")
                    log_file.write(f"  Original - Size: {img.shape}, BBox(LPS): min={original_bbox[0]}, max={original_bbox[1]}\n")
                    log_file.write(f"  Cropped  - Size: {cropped_img.shape}\n")

        # Save fixed image & ROI (uses new LPS logic)
        cropped_fixed_image = cropped_images['']
        output_fixed_image_name = f'{exam_no}.nii.gz'
        nib.save(cropped_fixed_image, os.path.join(output_cts_dir, output_fixed_image_name))

        fixed_roi_name = f'{exam_no}.nii.gz'
        fixed_roi_path = os.path.join(args.rois_dir, fixed_roi_name)
        if os.path.exists(fixed_roi_path):
            fixed_roi = nib.load(fixed_roi_path)
            original_bbox = get_physical_bounding_box(fixed_roi)
            needs_cropping = not (np.allclose(original_bbox[0], common_min) and np.allclose(original_bbox[1], common_max))
            if needs_cropping and needs_cropping_in_exam:
                with open(cropping_log_path, 'a') as log_file:
                    log_file.write(f"Image: {fixed_roi_name} (ROI)\n")
                    log_file.write(f"  Original - Size: {fixed_roi.shape}, BBox(LPS): min={original_bbox[0]}, max={original_bbox[1]}\n")
            cropped_fixed_roi = crop_nifti_to_physical_space(fixed_roi, common_min, common_max)
            if needs_cropping and needs_cropping_in_exam:
                with open(cropping_log_path, 'a') as log_file:
                    log_file.write(f"  Cropped  - Size: {cropped_fixed_roi.shape}\n")
            nib.save(cropped_fixed_roi, os.path.join(output_rois_dir, fixed_roi_name))

        print(f"--- Processing Examination: {exam_no} ---")
        arr_fixed = cropped_fixed_image.get_fdata().astype(np.float32)
        aff_fixed = cropped_fixed_image.affine

        for phase_postfix, moving_image_name in phases.items():
            if phase_postfix == '':
                continue
            try:
                warped_filename = f'{exam_no}{phase_postfix}.nii.gz'
                warped_filepath = os.path.join(output_cts_dir, warped_filename)
                if os.path.exists(warped_filepath):
                    print(f"Skipping already registered file: {warped_filename}")
                    continue

                print(f"Registering phase '{phase_postfix}' to Non-Contrast...")
                cropped_moving_image = cropped_images[phase_postfix]
                arr_moving = cropped_moving_image.get_fdata().astype(np.float32)

                # Run registration
                disp_field = dino_reg.case_inference(arr_moving, arr_fixed)

                # Save displacement field
                disp_img = nib.Nifti1Image(disp_field, aff_fixed)
                disp_filename = f'{exam_no}{phase_postfix}_disp.nii.gz'
                nib.save(disp_img, os.path.join(output_cts_dir, disp_filename))
                print(f"Saved displacement field to {disp_filename}")

                # Warp moving image
                identity = np.meshgrid(np.arange(arr_fixed.shape[0]), np.arange(arr_fixed.shape[1]), np.arange(arr_fixed.shape[2]), indexing='ij')
                # Transpose disp_field from (H, W, D, 3) to (3, H, W, D) for map_coordinates
                disp_for_warp = np.transpose(disp_field, (3, 0, 1, 2))
                warped_image_arr = map_coordinates(arr_moving, identity + disp_for_warp, order=1)
                warped_image = nib.Nifti1Image(warped_image_arr, aff_fixed)
                nib.save(warped_image, warped_filepath)
                print(f"Saved warped image to {warped_filename}")

                # Warp ROI if it exists
                moving_roi_name = f'{exam_no}{phase_postfix}.nii.gz'
                moving_roi_path = os.path.join(args.rois_dir, moving_roi_name)
                if os.path.exists(moving_roi_path):
                    moving_roi = nib.load(moving_roi_path)
                    original_bbox = get_physical_bounding_box(moving_roi)
                    needs_cropping = not (np.allclose(original_bbox[0], common_min) and np.allclose(original_bbox[1], common_max))
                    if needs_cropping and needs_cropping_in_exam:
                        with open(cropping_log_path, 'a') as log_file:
                            log_file.write(f"Image: {moving_roi_name} (ROI)\n")
                            log_file.write(f"  Original - Size: {moving_roi.shape}, BBox(LPS): min={original_bbox[0]}, max={original_bbox[1]}\n")
                    # Crop ROI before warping
                    cropped_moving_roi = crop_nifti_to_physical_space(moving_roi, common_min, common_max)
                    if needs_cropping and needs_cropping_in_exam:
                        with open(cropping_log_path, 'a') as log_file:
                            log_file.write(f"  Cropped  - Size: {cropped_moving_roi.shape}\n")
                    arr_roi = cropped_moving_roi.get_fdata()
                    warped_roi_arr = map_coordinates(arr_roi, identity + disp_for_warp, order=0) # Nearest neighbor for masks
                    warped_roi = nib.Nifti1Image(warped_roi_arr, aff_fixed)
                    warped_roi_filename = f'{exam_no}{phase_postfix}.nii.gz'
                    nib.save(warped_roi, os.path.join(output_rois_dir, warped_roi_filename))
                    print(f"Saved warped ROI to {warped_roi_filename}")

            except Exception as e:
                error_message = f"Failed to register {moving_image_name} to {phases['']}. Error: {e}\n"
                print(error_message)
                with open(error_log_path, 'a') as log_file:
                    log_file.write(error_message)
                continue

if __name__ == '__main__':
    main()
