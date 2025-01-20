import argparse
import os
import SimpleITK as sitk
import pydicom
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict


def sanitize_filename(filename):
    """
    Sanitize the filename by replacing or removing invalid characters.
    This helps avoid any issues with special characters in the file name.
    """
    return "".join(c if c.isalnum() or c in ('_', '-') else '_' for c in filename).strip()


def get_nifti_filename(dicom_file, acquisition_number=None):
    """
    Extract the Accession Number and Series Description from a DICOM file.

    Parameters:
    dicom_file (str): Path to a DICOM file.
    acquisition_number (str): Acquisition number to include in the filename.

    Returns:
    filename (str): The formatted NIfTI filename.
    series_number (str): The series number for the DICOM file.
    """
    dicom_data = pydicom.dcmread(dicom_file)

    accession_number = dicom_data.get("AccessionNumber", "UnknownAccession")
    series_description = dicom_data.get("SeriesDescription", "UnknownSeries")
    series_number = dicom_data.get("SeriesNumber", "UnknownSeriesNo")

    if series_description.lower().startswith("abdomen") or \
       "non contrast" in series_description.lower():
        suffix = ""
    elif "portal" in series_description.lower() or \
         "venous" in series_description.lower():
        suffix = "P"
    elif "arter" in series_description.lower() or \
         "aorta" in series_description.lower():
        suffix = "A"
    elif "delay" in series_description.lower():
        suffix = "D"
    else:
        suffix = f"_{sanitize_filename(series_description)}"

    if acquisition_number:
        suffix += f"_component{acquisition_number}"

    return f"{accession_number}{suffix}", sanitize_filename(str(series_number))


def dicom_series_to_nifti(dicom_dir, output_dir):
    """
    Convert all DICOM series in a directory to NIfTI files, naming the files
    based on Accession Number and Series Description.

    Parameters:
    dicom_dir (str): Directory containing the DICOM series.
    output_dir (str): Directory to save the output NIfTI files.
    """

    print(f"Starting conversion for DICOM directory: {dicom_dir}")

    # Create the output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Read the DICOM series
    reader = sitk.ImageSeriesReader()
    series_IDs = reader.GetGDCMSeriesIDs(dicom_dir)

    if not series_IDs:
        print("ERROR: No DICOM series found in the directory.")
        return

    print(f"Found {len(series_IDs)} series in the directory.")

    # Iterate over all series found in the directory
    for series_id in series_IDs:
        dicom_series = reader.GetGDCMSeriesFileNames(dicom_dir, series_id)
        print(f"Processing series ID: {series_id} with {len(dicom_series)} files.")

        # Group DICOM files by Acquisition Number
        acquisition_groups = defaultdict(list)
        for dicom_file in dicom_series:
            dicom_data = pydicom.dcmread(dicom_file)
            acquisition_number = dicom_data.get("AcquisitionNumber", "UnknownAcquisition")
            acquisition_groups[acquisition_number].append(dicom_file)

        # Process each acquisition group separately
        for acquisition_number, files in acquisition_groups.items():
            if len(acquisition_groups) == 1:
                acquisition_number = None
            else:
                # Reverse the order of files for multi-component series (I don't know why but it solves the problem)
                files = files[::-1]
            reader.SetFileNames(files)

            # Load the first DICOM file to extract metadata
            first_dicom_file = files[0]
            filename, series_number = get_nifti_filename(first_dicom_file, acquisition_number)

            # Load the DICOM series into a SimpleITK image
            image = reader.Execute()

            # Create a NIfTI file name based on the Accession Number and Series Description
            output_nifti = os.path.join(output_dir, filename + ".nii.gz")

            # Check if the file already exists and append series_number if it does
            if os.path.exists(output_nifti):
                output_nifti = os.path.join(output_dir, f"{filename}_{series_number}.nii.gz")

            # Write to NIfTI format
            sitk.WriteImage(image, output_nifti)
            if acquisition_number:
                print(f"Component {acquisition_number} of the series {series_id} converted successfully to {output_nifti}")
            else:
                print(f"Series {series_id} converted successfully to {output_nifti}")

    print(f"Finished conversion for DICOM directory: {dicom_dir}")


def convert_all_dicom_series(base_dir, output_base_dir, max_workers):
    tasks = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for root, dirs, files in os.walk(base_dir):
            if not dirs:  # Check if the directory has no subdirectories
                relative_path = os.path.relpath(root, base_dir)
                relative_path, _ = os.path.split(relative_path)
                relative_path, _ = os.path.split(relative_path)
                output_dir = os.path.join(output_base_dir, relative_path)
                tasks.append(executor.submit(dicom_series_to_nifti, root, output_dir))

        for task in tasks:
            task.result()  # Wait for all tasks to complete


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert DICOM series to NIfTI files.")
    parser.add_argument("--in_dir", type=str, help="Base directory containing DICOM files.")
    parser.add_argument("--out_dir", type=str, help="Base directory to save NIfTI files.")
    parser.add_argument("--max_workers", type=int, default=None, help="Maximum number of processes to use.")
    args = parser.parse_args()

    # Convert all DICOM series to NIfTI
    convert_all_dicom_series(args.in_dir, args.out_dir, args.max_workers)