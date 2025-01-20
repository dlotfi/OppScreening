import os
import re
import numpy as np
import pandas as pd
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
    for file in files:
        mask = nib.as_closest_canonical(nib.load(file)).get_fdata()
        if merged_mask is None:
            merged_mask = mask
        else:
            intersection = np.logical_and(merged_mask, mask)
            if np.any(intersection):
                intersection_found = True
            merged_mask = np.maximum(merged_mask, mask)
    return merged_mask, intersection_found

def calculate_iou(mask1, mask2):
    """Calculate Intersection over Union (IoU) between two masks."""
    if mask1.shape != mask2.shape:
        return None, True
    intersection = np.logical_and(mask1, mask2)
    union = np.logical_or(mask1, mask2)
    iou = np.sum(intersection) / (np.sum(union) + 1e-10)
    return iou, False

def calculate_percentage(mask, reference_mask):
    """Calculate the percentage of mask within the reference mask."""
    if mask.shape != reference_mask.shape:
        return None, True
    intersection = np.logical_and(mask, reference_mask)
    percentage = np.sum(intersection) / (np.sum(mask) + 1e-10)
    return percentage, False

def main(roi_directory, auto_segmented_roi_directory, output_csv):
    manual_files = find_files(roi_directory, r'^\d+P(-label\d+)?\.nii\.gz$')
    report = []
    processed_files = set()

    for manual_file in tqdm(manual_files, desc="Processing files"):
        base_name = re.sub(r'-label\d+', '', os.path.basename(manual_file).replace('.nii.gz', ''))
        if base_name in processed_files:
            continue
        processed_files.add(base_name)

        auto_file = os.path.join(auto_segmented_roi_directory, base_name + '_auto.nii.gz')

        if not os.path.exists(auto_file):
            report.append([manual_file, auto_file, None, None, None, None])
            continue

        label_files = find_files(roi_directory, rf'{base_name}-label\d+\.nii\.gz$')
        if label_files:
            manual_mask, intersection_found = merge_masks(label_files)
        else:
            manual_mask = nib.as_closest_canonical(nib.load(manual_file)).get_fdata()
            intersection_found = None

        auto_mask = nib.as_closest_canonical(nib.load(auto_file)).get_fdata()

        pancreas_mask = auto_mask == 11
        lesion_mask = auto_mask == 28

        iou, size_mismatch_1 = calculate_iou(manual_mask, lesion_mask)
        percentage, size_mismatch_2 = calculate_percentage(manual_mask, pancreas_mask)

        report.append([
            os.path.relpath(manual_file, roi_directory),
            os.path.relpath(auto_file, auto_segmented_roi_directory),
            iou,
            percentage,
            lesion_mask.sum() > 0,
            # intersection_found,
            size_mismatch_1 or size_mismatch_2
        ])

    df = pd.DataFrame(report, columns=['Manual File', 'Auto File', 'IoU', 'Inside Pancreas',
                                       'Lesion Detected', 'Size Mismatch'])
    df.to_csv(output_csv, index=False)

if __name__ == "__main__":
    roi_directory = "/mnt/SSD/Data/Datasets/Abdominal_CT_Shenzhen_Hospital/ROI1-90"
    auto_segmented_roi_directory = "/mnt/SSD/Data/Datasets/Abdominal_CT_Shenzhen_Hospital/ROI1-90_pancreas_SuPreM"
    output_csv = "iou_report.csv"
    main(roi_directory, auto_segmented_roi_directory, output_csv)
