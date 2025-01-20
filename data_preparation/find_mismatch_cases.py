import os
import re
import pandas as pd
import nibabel as nib
from tqdm import tqdm

def get_file_pairs(roi_directories, ct_directory):
    roi_files = []
    ct_files = []

    for roi_directory in roi_directories:
        for root, _, files in os.walk(roi_directory):
            for file in files:
                if file.endswith('.nii.gz'):
                    roi_files.append(os.path.join(root, file))

    for root, _, files in os.walk(ct_directory):
        for file in files:
            if file.endswith('.nii.gz'):
                ct_files.append(os.path.join(root, file))

    return roi_files, ct_files

def find_corresponding_ct(roi_file, ct_files):
    roi_base = re.sub(r'-label\d+', '', os.path.basename(roi_file))
    for ct_file in ct_files:
        ct_base = re.sub(r'_', '', os.path.basename(ct_file))
        if roi_base == ct_base:
            return ct_file
    return None

def find_corresponding_roi(ct_file, roi_files):
    ct_base = re.sub(r'_', '', os.path.basename(ct_file))
    for roi_file in roi_files:
        roi_base = re.sub(r'-label\d+', '', os.path.basename(roi_file))
        if roi_base == ct_base:
            return roi_base
    return None

def get_nifti_size(file_path):
    img = nib.as_closest_canonical(nib.load(file_path))
    return img.shape

def main(roi_directories, ct_directory, output_csv):
    roi_files, ct_files = get_file_pairs(roi_directories, ct_directory)
    base_roi_path = os.path.commonpath(roi_directories)

    report = []

    for roi_file in tqdm(roi_files):
        corresponding_ct_file = find_corresponding_ct(roi_file, ct_files)
        if corresponding_ct_file:
            roi_size = get_nifti_size(roi_file)
            ct_size = get_nifti_size(corresponding_ct_file)
            size_match = roi_size == ct_size
            report.append([os.path.relpath(roi_file, base_roi_path),
                           os.path.relpath(corresponding_ct_file, ct_directory),
                           roi_size, ct_size, size_match])
        else:
            report.append([os.path.relpath(roi_file, base_roi_path), None, None, None, False])

    for ct_file in tqdm(ct_files):
        corresponding_roi_file = find_corresponding_roi(ct_file, roi_files)
        if not corresponding_roi_file:
            report.append([None, os.path.relpath(ct_file, ct_directory), None, None, False])

    df = pd.DataFrame(report, columns=['ROI File', 'CT File', 'ROI Size', 'CT Size', 'Size Match'])
    df.to_csv(output_csv, index=False)

if __name__ == "__main__":
    roi_directory = "/mnt/SSD/Data/Datasets/Abdominal_CT_Shenzhen_Hospital/ROI1-90"
    roi_nc_directory = "/mnt/SSD/Data/Datasets/Abdominal_CT_Shenzhen_Hospital/Non-Contrast-ROI"
    ct_directory = "/mnt/SSD/Data/Datasets/Abdominal_CT_Shenzhen_Hospital/CT1-90_nii"
    output_csv = "mismatch_report.csv"

    main([roi_directory, roi_nc_directory], ct_directory, output_csv)
