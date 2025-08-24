import os, glob, re, json, argparse
import numpy as np
import SimpleITK as sitk
from registration_utils import (
    get_roi_items,
    crop_image_to_physical_space_sitk,
)

def apply_elastix_to_rois(rois_dir, reg_root, out_rois_dir):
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

        # Fixed phase ROIs
        is_folder_fixed, fixed_items = get_roi_items(rois_dir, exam_no, '')
        if fixed_items:
            dest_fixed_dir = os.path.join(out_rois_dir, exam_no) if is_folder_fixed else out_rois_dir
            os.makedirs(dest_fixed_dir, exist_ok=True)
            for in_path, rel_name in fixed_items:
                roi_img = sitk.ReadImage(in_path, sitk.sitkInt16)
                cropped = crop_image_to_physical_space_sitk(roi_img, common_min, common_max)
                out_path = os.path.join(dest_fixed_dir, rel_name if is_folder_fixed else f'{exam_no}.nii.gz')
                sitk.WriteImage(cropped, out_path)

        # Moving phases (discover via transform parameter files)
        tf_files = glob.glob(os.path.join(exam_dir, '*_Transform_0.txt'))
        phase_postfixes = sorted({os.path.basename(f)[len(exam_no):][0]
                                  for f in tf_files if len(os.path.basename(f)) > len(exam_no)})
        for phase in phase_postfixes:
            is_folder_mov, mov_items = get_roi_items(rois_dir, exam_no, phase)
            if not mov_items:
                continue
            pm_files = sorted(glob.glob(os.path.join(exam_dir, f'{exam_no}{phase}_Transform_*.txt')),
                              key=lambda x: int(re.search(r'_(\d+)\.txt$', x).group(1)))
            if not pm_files:
                continue
            pm_vector = sitk.VectorOfParameterMap()
            for pf in pm_files:
                pm_vector.append(sitk.ReadParameterFile(pf))

            dest_mov_dir = os.path.join(out_rois_dir, f'{exam_no}{phase}') if is_folder_mov else out_rois_dir
            os.makedirs(dest_mov_dir, exist_ok=True)

            for in_path, rel_name in mov_items:
                roi_img = sitk.ReadImage(in_path, sitk.sitkInt16)
                roi_cropped = crop_image_to_physical_space_sitk(roi_img, common_min, common_max)
                tfx = sitk.TransformixImageFilter()
                tfx.SetTransformParameterMap(pm_vector)
                tfx.SetMovingImage(roi_cropped)
                tfx.Execute()
                warped = tfx.GetResultImage()
                out_path = os.path.join(dest_mov_dir, rel_name if is_folder_mov else f'{exam_no}{phase}.nii.gz')
                sitk.WriteImage(warped, out_path)

def main():
    parser = argparse.ArgumentParser(description='Apply Elastix registration to ROIs.')
    parser.add_argument('--reg_dir', required=True, help='Directory containing registration data.')
    parser.add_argument('--rois_dir', required=True, help='Original ROIs directory.')
    parser.add_argument('--output_dir', required=True, help='Output directory for registered ROIs.')
    args = parser.parse_args()

    output_rois_dir = os.path.join(args.output_dir, 'ROIs')
    os.makedirs(output_rois_dir, exist_ok=True)
    apply_elastix_to_rois(args.rois_dir, args.reg_dir, output_rois_dir)

if __name__ == '__main__':
    main()
