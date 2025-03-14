import os

import numpy as np
import pandas as pd
import nibabel as nib
from nibabel.orientations import aff2axcodes


def check_files_exist(root_dir, csv_path, csv_out_path):
    # Read the CSV file
    df = pd.read_csv(csv_path)

    # Initialize the CTs and ROIs columns
    df['CTs_Spacings'] = ''
    df['CTs_Orientations'] = ''
    df['CTs_unmatched_spacing'] = ''
    df['ROIs_Spacings'] = ''
    df['ROIs_Orientations'] = ''
    df['CT_ROI_unmatched_spacing'] = ''

    # Iterate over each row in the DataFrame
    for index, row in df.iterrows():
        exam_no = row['ExaminationNo']
        cts_spacing, cts_orientation = [], []
        rois_spacing, rois_orientation = [], []

        # Check for the existence of files in the CTs folder
        for suffix in ['', 'A', 'P', 'D']:
            file_name = f"{exam_no}{suffix}.nii.gz"
            file_path = os.path.join(root_dir, 'CTs', file_name)
            if os.path.exists(file_path):
                img = nib.load(file_path)
                cts_spacing.append(tuple(img.header.get_zooms()))
                cts_orientation.append(''.join(aff2axcodes(img.affine)))

        # Check for the existence of files in the ROIs folder
        for suffix in ['', 'A', 'P', 'D']:
            file_name = f"{exam_no}{suffix}.nii.gz"
            file_path = os.path.join(root_dir, 'ROIs', file_name)
            if os.path.exists(os.path.join(root_dir, 'ROIs', file_name)):
                img = nib.load(file_path)
                rois_spacing.append(tuple(img.header.get_zooms()))
                rois_orientation.append(''.join(aff2axcodes(img.affine)))

        # Update the DataFrame with the results
        df.at[index, 'CTs_Spacings'] = cts_spacing
        df.at[index, 'CTs_Orientations'] = cts_orientation
        df.at[index, 'ROIs_Spacings'] = rois_spacing
        df.at[index, 'ROIs_Orientations'] = rois_orientation
        if len(cts_spacing) == 0:
            continue
        z_spacings = np.array(cts_spacing).T[-1]
        df.at[index, 'CTs_unmatched_z_spacing'] = max(z_spacings) - min(z_spacings) > 0.05
        if len(rois_spacing) == 0:
            continue
        if len(cts_spacing) != len(rois_spacing):
            avail_indices = [i for i, phase in enumerate(row['CTs'].split(',')) if phase in row['ROIs']]
            cts_spacing = [cts_spacing[i] for i in avail_indices]
        assert len(cts_spacing) == len(rois_spacing), f"CTs and ROIs spacings do not match for {exam_no}"
        df.at[index, 'CT_ROI_unmatched_z_spacing'] = any(
            abs(ct_spc[-1] - roi_spc[-1]) > 0.05
            for ct_spc, roi_spc in zip(cts_spacing, rois_spacing)
        )

    # Save the updated DataFrame back to the CSV file
    df.to_csv(csv_out_path, index=False)


# Example usage
root_directory = '../datasets/Shenzhen_Hospital'
csv_file_path = '../datasets/Shenzhen_Hospital/metadata4.csv'
csv_out_file_path = '../datasets/Shenzhen_Hospital/metadata4_spacings.csv'
check_files_exist(root_directory, csv_file_path, csv_out_file_path)
