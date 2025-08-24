import os, glob, json, argparse
import numpy as np
import nibabel as nib
from scipy.ndimage import map_coordinates
from registration_utils import (
    get_roi_items,
    crop_nifti_to_physical_space,
)

def apply_dinoreg_to_rois(rois_dir, reg_root, out_rois_dir):
    exams = [d for d in os.listdir(reg_root) if os.path.isdir(os.path.join(reg_root,d))]
    for exam_no in exams:
        exam_dir = os.path.join(reg_root, exam_no)
        json_path = os.path.join(exam_dir, 'registration.json')
        if not os.path.exists(json_path):
            continue
        with open(json_path) as f:
            cfg = json.load(f)
        common_min = np.array(cfg['common_min'])
        common_max = np.array(cfg['common_max'])
        # NEW: read fixed image metadata (no need to load fixed CT)
        fixed_shape = tuple(cfg['fixed_shape'])
        aff_fixed = np.array(cfg['fixed_affine'])
        identity = np.meshgrid(
            np.arange(fixed_shape[0]),
            np.arange(fixed_shape[1]),
            np.arange(fixed_shape[2]),
            indexing='ij'
        )

        # Fixed ROIs
        is_folder_fixed, fixed_items = get_roi_items(rois_dir, exam_no, '')
        if fixed_items:
            dest_fixed_dir = os.path.join(out_rois_dir, exam_no) if is_folder_fixed else out_rois_dir
            os.makedirs(dest_fixed_dir, exist_ok=True)
            for in_path, rel_name in fixed_items:
                roi_img = nib.load(in_path)
                roi_cropped = crop_nifti_to_physical_space(roi_img, common_min, common_max)
                # Ensure shape matches fixed_shape (pad/trim if minor off due to rounding)
                if roi_cropped.shape != fixed_shape:
                    data = roi_cropped.get_fdata()
                    new_data = np.zeros(fixed_shape, dtype=data.dtype)
                    common_slices = tuple(slice(0, min(a,b)) for a,b in zip(fixed_shape, data.shape))
                    new_data[common_slices] = data[common_slices]
                    roi_cropped = nib.Nifti1Image(new_data, aff_fixed, roi_cropped.header)
                out_path = os.path.join(dest_fixed_dir, rel_name if is_folder_fixed else f'{exam_no}.nii.gz')
                nib.save(roi_cropped, out_path)

        # Moving phases: displacement fields now stored in exam_dir
        disp_files = glob.glob(os.path.join(exam_dir, f'{exam_no}[APD]_disp.nii.gz'))
        for disp_path in sorted(disp_files):
            phase = os.path.basename(disp_path)[len(exam_no)]
            is_folder_mov, mov_items = get_roi_items(rois_dir, exam_no, phase)
            if not mov_items:
                continue
            disp_img = nib.load(disp_path)
            disp = disp_img.get_fdata()  # (H,W,D,3)
            disp_for_warp = np.transpose(disp, (3,0,1,2))
            dest_mov_dir = os.path.join(out_rois_dir, f'{exam_no}{phase}') if is_folder_mov else out_rois_dir
            os.makedirs(dest_mov_dir, exist_ok=True)
            for in_path, rel_name in mov_items:
                roi_img = nib.load(in_path)
                roi_cropped = crop_nifti_to_physical_space(roi_img, common_min, common_max)
                arr_roi = roi_cropped.get_fdata()
                # Adjust size if mismatch
                if arr_roi.shape != fixed_shape:
                    new_arr = np.zeros(fixed_shape, dtype=arr_roi.dtype)
                    common_slices = tuple(slice(0, min(a,b)) for a,b in zip(fixed_shape, arr_roi.shape))
                    new_arr[common_slices] = arr_roi[common_slices]
                    arr_roi = new_arr
                warped_arr = map_coordinates(arr_roi, identity + disp_for_warp, order=0)
                warped_roi = nib.Nifti1Image(warped_arr, aff_fixed)
                out_path = os.path.join(dest_mov_dir, rel_name if is_folder_mov else f'{exam_no}{phase}.nii.gz')
                nib.save(warped_roi, out_path)

def main():
    parser = argparse.ArgumentParser(description='Apply DINO-Reg registration to ROIs.')
    parser.add_argument('--reg_dir', required=True, help='Directory containing registration data.')
    parser.add_argument('--rois_dir', required=True, help='Original ROIs directory.')
    parser.add_argument('--output_dir', required=True, help='Output directory for registered ROIs.')
    args = parser.parse_args()

    output_rois_dir = os.path.join(args.output_dir, 'ROIs')
    os.makedirs(output_rois_dir, exist_ok=True)
    apply_dinoreg_to_rois(args.rois_dir, args.reg_dir, output_rois_dir)

if __name__ == '__main__':
    main()
