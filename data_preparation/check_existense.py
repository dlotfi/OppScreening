import os
import pandas as pd


def check_files_exist(root_dir, csv_path):
    # Read the CSV file
    df = pd.read_csv(csv_path)

    # Initialize the CTs and ROIs columns
    df['CTs'] = ''
    df['ROIs'] = ''

    # Iterate over each row in the DataFrame
    for index, row in df.iterrows():
        exam_no = row['ExaminationNo']
        cts_files = []
        rois_files = []

        # Check for the existence of files in the CTs folder
        for suffix in ['', 'A', 'P', 'D']:
            file_name = f"{exam_no}{suffix}.nii.gz"
            if os.path.exists(os.path.join(root_dir, 'CTs', file_name)):
                cts_files.append(suffix or 'N')

        # Check for the existence of files in the ROIs folder
        for suffix in ['', 'A', 'P', 'D']:
            file_name = f"{exam_no}{suffix}.nii.gz"
            if os.path.exists(os.path.join(root_dir, 'ROIs', file_name)):
                rois_files.append(suffix or 'N')

        # Update the DataFrame with the results
        df.at[index, 'CTs'] = ','.join(cts_files)
        df.at[index, 'ROIs'] = ','.join(rois_files)

    # Save the updated DataFrame back to the CSV file
    df.to_csv(csv_path, index=False)


# Example usage
root_directory = '../datasets/Shenzhen_Hospital'
csv_file_path = '../datasets/Shenzhen_Hospital/metadata.csv'
check_files_exist(root_directory, csv_file_path)
