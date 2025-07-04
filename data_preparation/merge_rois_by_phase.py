import os
import re
import numpy as np
import nibabel as nib
from tqdm import tqdm
import argparse
from collections import defaultdict

def get_examination_rois(rois_dir):
    """
    Groups ROI file paths by examination number.

    Args:
        rois_dir (str): Path to the directory containing ROI files.

    Returns:
        dict: A dictionary where keys are examination numbers and values are lists of ROI file paths.
    """
    examination_rois = defaultdict(list)
    for filename in os.listdir(rois_dir):
        if filename.endswith(".nii.gz"):
            match = re.match(r"(\d+)([APD])?\.nii\.gz", filename)
            if match:
                exam_no = match.group(1)
                examination_rois[exam_no].append(os.path.join(rois_dir, filename))
    return examination_rois

def merge_rois(roi_files, strategy='average', threshold=0.5):
    """
    Merges multiple ROI masks into a single hard mask using the specified strategy.

    Args:
        roi_files (list): A list of file paths to the ROI masks.
        strategy (str): The merging strategy ('union', 'intersection', 'majority_vote', 'average').
        threshold (float): Threshold to convert soft ROIs to hard masks.

    Returns:
        tuple: A tuple containing the merged mask (np.ndarray), affine matrix, and header.
    """
    if not roi_files:
        return None, None, None

    masks_data = []
    affine = None
    header = None
    for file_path in roi_files:
        img = nib.load(file_path)
        if affine is None:
            affine = img.affine
            header = img.header
        if not np.array_equal(affine, img.affine):
            raise ValueError(f"Affine matrices do not match for file {file_path}")
        masks_data.append(img.get_fdata())

    if not masks_data:
        return None, None, None

    if strategy == 'average':
        # Average soft ROIs first, then threshold
        avg_mask = np.mean(masks_data, axis=0)
        merged_mask = (avg_mask > threshold).astype(np.uint8)
    else:
        # For other strategies, first convert to hard masks
        hard_masks = [(data > threshold) for data in masks_data]
        if strategy == 'union':
            merged_mask = np.logical_or.reduce(hard_masks).astype(np.uint8)
        elif strategy == 'intersection':
            merged_mask = np.logical_and.reduce(hard_masks).astype(np.uint8)
        elif strategy == 'majority_vote':
            sum_masks = np.sum(hard_masks, axis=0)
            merged_mask = (sum_masks > len(hard_masks) / 2).astype(np.uint8)
        else:
            raise ValueError(f"Unknown merging strategy: {strategy}")

    return merged_mask, affine, header


def main():
    parser = argparse.ArgumentParser(description="Merge ROIs from different phases of an examination.")
    parser.add_argument("--rois_dir", type=str, required=True, help="Directory containing the ROI files.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the merged ROIs.")
    parser.add_argument("--strategy", type=str, default='average',
                        choices=['union', 'intersection', 'majority_vote', 'average'],
                        help="Merging strategy.")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Threshold for converting soft ROIs to hard masks.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    examination_rois = get_examination_rois(args.rois_dir)

    for exam_no, roi_files in tqdm(examination_rois.items(), desc="Merging ROIs"):
        merged_mask, affine, header = merge_rois(roi_files, args.strategy, args.threshold)

        if merged_mask is not None:
            output_filename = os.path.join(args.output_dir, f"{exam_no}.nii.gz")
            merged_img = nib.Nifti1Image(merged_mask, affine, header)
            merged_img.set_data_dtype(np.uint8)
            nib.save(merged_img, output_filename)
            # print(f"Saved merged ROI for examination {exam_no} to {output_filename}")

if __name__ == "__main__":
    main()
