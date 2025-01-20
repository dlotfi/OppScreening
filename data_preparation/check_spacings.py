import os
import pandas as pd
import nibabel as nib
from nibabel.orientations import aff2axcodes


def check_files_exist(root_dir, csv_path):
    # Read the CSV file
    df = pd.read_csv(csv_path)

    # Initialize the CTs and ROIs columns
    df['CTs_Spacings'] = ''
    df['CTs_Orientations'] = ''
    df['ROIs_Spacings'] = ''
    df['ROIs_Orientations'] = ''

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

    # Save the updated DataFrame back to the CSV file
    df.to_csv(csv_path, index=False)


# Example usage
root_directory = '../datasets/Shenzhen_Hospital'
csv_file_path = '../datasets/Shenzhen_Hospital/metadata.csv'
check_files_exist(root_directory, csv_file_path)
