import os

import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm


def check_files_exist(root_dir, csv_path, csv_out_path):
    # Read the CSV file
    df = pd.read_csv(csv_path)

    # Initialize the columns
    df['CTs_Spacings'] = ''
    df['CTs_Orientations'] = ''
    df['CTs_unmatched_spacing'] = ''
    df['ROIs_Spacings'] = ''
    df['ROIs_Orientations'] = ''
    df['CT_ROI_unmatched_spacing'] = ''

    # Iterate over each row in the DataFrame
    for index, row in tqdm(df.iterrows(), total=len(df)):
        exam_no = row['ExaminationNo']
        cts_spacing, cts_orientation = [], []
        rois_spacing, rois_orientation = [], []

        # Check for the existence of files in the CTs folder
        for suffix in ['', 'A', 'P', 'D']:
            file_name = f"{exam_no}{suffix}.nii.gz"
            file_path = os.path.join(root_dir, 'CTs', file_name)
            if os.path.exists(file_path):
                img = sitk.ReadImage(file_path)
                cts_spacing.append(tuple(img.GetSpacing()))
                # Get orientation from direction cosines
                direction = img.GetDirection()
                orientation = get_orientation_from_direction(direction)
                cts_orientation.append(orientation)

        # Check for the existence of files in the ROIs folder
        for suffix in ['', 'A', 'P', 'D']:
            file_name = f"{exam_no}{suffix}.nii.gz"
            file_path = os.path.join(root_dir, 'ROIs', file_name)
            if os.path.exists(file_path):
                img = sitk.ReadImage(file_path)
                rois_spacing.append(tuple(img.GetSpacing()))
                # Get orientation from direction cosines
                direction = img.GetDirection()
                orientation = get_orientation_from_direction(direction)
                rois_orientation.append(orientation)

        # Update the DataFrame with the results
        df.at[index, 'CTs_Spacings'] = cts_spacing
        df.at[index, 'CTs_Orientations'] = cts_orientation
        df.at[index, 'ROIs_Spacings'] = rois_spacing
        df.at[index, 'ROIs_Orientations'] = rois_orientation

        if len(cts_spacing) == 0:
            continue

        # SimpleITK returns spacings as (x,y,z) while nibabel returns as (i,j,k)
        # We need to check the z-spacing (last element)
        z_spacings = np.array(cts_spacing).T[2]
        df.at[index, 'CTs_unmatched_z_spacing'] = max(z_spacings) - min(z_spacings) > 0.05

        if len(rois_spacing) == 0:
            continue

        if len(cts_spacing) != len(rois_spacing):
            avail_indices = [i for i, phase in enumerate(row['CTs'].split(',')) if phase in row['ROIs']]
            cts_spacing = [cts_spacing[i] for i in avail_indices]

        assert len(cts_spacing) == len(rois_spacing), f"CTs and ROIs spacings do not match for {exam_no}"

        df.at[index, 'CT_ROI_unmatched_z_spacing'] = any(
            abs(ct_spc[2] - roi_spc[2]) > 0.05
            for ct_spc, roi_spc in zip(cts_spacing, rois_spacing)
        )

    # Save the updated DataFrame back to the CSV file
    df.to_csv(csv_out_path, index=False)


def get_orientation_from_direction(direction):
    """
    Convert SimpleITK direction cosines to orientation string (e.g., 'RAS', 'LPI')
    """
    # Reshape direction matrix (1D tuple to 3x3 matrix)
    dir_matrix = np.array(direction).reshape(3, 3)

    # Initialize orientation string
    orientation = ''

    # For each axis
    for i in range(3):
        # Find which reference axis has the largest absolute value (main direction)
        axis_dir = np.argmax(np.abs(dir_matrix[:, i]))
        value = dir_matrix[axis_dir, i]

        # Determine positive or negative direction
        if axis_dir == 0:  # X axis
            orientation += 'R' if value > 0 else 'L'
        elif axis_dir == 1:  # Y axis
            orientation += 'A' if value > 0 else 'P'
        else:  # Z axis
            orientation += 'S' if value > 0 else 'I'

    return orientation


# Example usage
root_directory = '../datasets/Shenzhen_Hospital'
csv_file_path = '../datasets/Shenzhen_Hospital/metadata4.csv'
csv_out_file_path = '../datasets/Shenzhen_Hospital/metadata4_spacings_itk.csv'
check_files_exist(root_directory, csv_file_path, csv_out_file_path)
