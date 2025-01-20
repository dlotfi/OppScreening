import os
import re
import numpy as np
import nibabel as nib
from tqdm import tqdm


def find_files(directory, pattern):
    """Recursively find all files matching the pattern in the directory."""
    matches = []
    for root, _, files in os.walk(directory):
        for filename in files:
            if re.search(pattern, filename):
                matches.append(os.path.join(root, filename))
    return matches


def merge_masks(files):
    """Merge masks from files ending with '-label#'."""
    merged_mask = None
    intersection_found = False
    affine = None
    for file in files:
        img = nib.load(file)
        mask = img.get_fdata()
        if merged_mask is None:
            merged_mask = mask
            affine = img.affine
        else:
            if not np.array_equal(affine, img.affine):
                raise ValueError(f"Affine matrices do not match for file {file}")
            if merged_mask.shape != mask.shape:
                raise ValueError(f"Dimensions do not match for file {file}")
            intersection = np.logical_and(merged_mask, mask)
            if np.any(intersection):
                intersection_found = True
            merged_mask = np.maximum(merged_mask, mask)
    return merged_mask, intersection_found, affine


def main(directory):
    pattern = r'.*-label\d+\.nii\.gz$'
    label_files = find_files(directory, pattern)
    base_names = set(re.sub(r'-label\d+', '', os.path.basename(f)) for f in label_files)

    for base_name in tqdm(base_names, desc="Processing files"):
        files_to_merge = [f for f in label_files if re.sub(r'-label\d+', '', os.path.basename(f)) == base_name]
        merged_mask, intersection_found, affine = merge_masks(files_to_merge)

        # Save the merged mask
        if merged_mask is not None:
            merged_img = nib.Nifti1Image(merged_mask, affine)
            output_file = os.path.join(os.path.dirname(files_to_merge[0]), base_name)
            if not os.path.exists(output_file):
                nib.save(merged_img, output_file)
                print(f"Merged file saved to {output_file}. Intersection found: {intersection_found}")
            else:
                print(f"File {output_file} already exists. Skipping.")


if __name__ == "__main__":
    directory = "/mnt/SSD/Data/Datasets/Abdominal_CT_Shenzhen_Hospital/ROI1-90"
    # directory = "/mnt/SSD/Data/Datasets/Abdominal_CT_Shenzhen_Hospital/Non-Contrast-ROI"
    main(directory)
