import os
import re
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from tqdm import tqdm
import argparse
from collections import defaultdict
from registration_utils import get_roi_items
import multiprocessing as mp

def merge_rois(roi_files, strategy, threshold):
    """
    Merges multiple ROI masks into a single hard mask and computes an uncertainty map.

    Args:
        roi_files (list): A list of file paths to the ROI masks.
        strategy (str): The merging strategy ('average', 'max', 'min', 'staple',
            'union', 'intersection', 'majority_vote').
        threshold (float): Threshold to convert soft ROIs to hard masks.

    Returns:
        tuple: A tuple containing the merged mask (np.ndarray), uncertainty map (np.ndarray),
               affine matrix, and header.
    """
    if not roi_files:
        return None, None, None, None

    masks_data = []
    affine = None
    header = None
    for file_path in roi_files:
        img = nib.load(file_path)
        if affine is None:
            affine = img.affine
            header = img.header
        if not np.allclose(affine, img.affine):
            raise ValueError(f"Affine matrices do not match for file {file_path}")
        masks_data.append(img.get_fdata())

    if not masks_data:
        return None, None, None, None

    # Calculate uncertainty map from soft masks (standard deviation)
    uncertainty_map = np.std(masks_data, axis=0)

    if strategy in ['average', 'max', 'min']:
        # Strategies that work on soft masks first
        if strategy == 'average':
            merged_soft_mask = np.mean(masks_data, axis=0)
        elif strategy == 'max':
            merged_soft_mask = np.max(masks_data, axis=0)
        elif strategy == 'min':
            merged_soft_mask = np.min(masks_data, axis=0)
        merged_mask = (merged_soft_mask > threshold).astype(np.uint8)
    elif strategy in ['staple', 'union', 'intersection', 'majority_vote']:
        # Strategies that work on hard masks
        hard_masks = [(mask > threshold) for mask in masks_data]
        if strategy == 'staple':
            # STAPLE requires SimpleITK images
            hard_masks_sitk = [sitk.GetImageFromArray(mask.astype(np.uint8)) for mask in hard_masks]
            # The STAPLE filter returns a soft/probability map. Using STAPLEImageFilter
            # allows setting a maximum number of iterations to prevent it from getting stuck.
            staple_filter = sitk.STAPLEImageFilter()
            staple_filter.SetMaximumIterations(20)  # Limit iterations to prevent long run times
            staple_filter.SetForegroundValue(1)
            staple_result_img = staple_filter.Execute(hard_masks_sitk)
            staple_result_np = sitk.GetArrayFromImage(staple_result_img)
            # Threshold the resulting probability map
            merged_mask = (staple_result_np > threshold).astype(np.uint8)
        elif strategy == 'union':
            merged_mask = np.logical_or.reduce(hard_masks).astype(np.uint8)
        elif strategy == 'intersection':
            merged_mask = np.logical_and.reduce(hard_masks).astype(np.uint8)
        elif strategy == 'majority_vote':
            sum_masks = np.sum(hard_masks, axis=0)
            merged_mask = (sum_masks > len(hard_masks) / 2).astype(np.uint8)
    else:
        raise ValueError(f"Unknown merging strategy: {strategy}")

    return merged_mask, uncertainty_map, affine, header

def _process_merge_task(task):
    (roi_files, output_filename, strategy, threshold, save_uncertainty) = task
    try:
        merged_mask, uncertainty_map, affine, header = merge_rois(roi_files, strategy, threshold)
        if merged_mask is None:
            return (output_filename, False, "empty merge")

        merged_img = nib.Nifti1Image(merged_mask, affine, header)
        merged_img.set_data_dtype(np.uint8)
        nib.save(merged_img, output_filename)

        if save_uncertainty and uncertainty_map is not None:
            uncertainty_filename = output_filename.replace('.nii.gz', '_uncertainty.nii.gz')
            uncertainty_img = nib.Nifti1Image(uncertainty_map.astype(np.float32), affine, header)
            nib.save(uncertainty_img, uncertainty_filename)
        return (output_filename, True, "")
    except Exception as e:
        return (output_filename, False, str(e))

def collect_exam_label_files(rois_dir, include_non_contrast=False):
    """
    Build mapping: exam_no -> label -> list of ROI file paths across phases.
    label is organ/tumor filename stem if folders are used, otherwise exam_no for single-file ROIs.
    """
    exam_nos = set()
    for entry in os.listdir(rois_dir):
        path = os.path.join(rois_dir, entry)
        if os.path.isdir(path):
            m = re.match(r"^(\d+)[APD]$", entry)
            if m:
                exam_nos.add(m.group(1))
            elif include_non_contrast:
                m2 = re.match(r"^(\d+)$", entry)
                if m2:
                    exam_nos.add(m2.group(1))
        elif entry.endswith('.nii.gz'):
            m = re.match(r"^(\d+)[APD]\.nii\.gz$", entry)
            if m:
                exam_nos.add(m.group(1))
            elif include_non_contrast:
                m2 = re.match(r"^(\d+)\.nii\.gz$", entry)
                if m2:
                    exam_nos.add(m2.group(1))

    exam_label_files = {}
    phases = ['A','P','D']
    for exam_no in sorted(exam_nos):
        label_files = defaultdict(list)
        phase_list = phases + ([''] if include_non_contrast else [])
        for phase in phase_list:
            is_folder, items = get_roi_items(rois_dir, exam_no, phase)
            if not items:
                continue
            if is_folder:
                # Multiple ROI files inside folder
                for fpath, rel_name in items:
                    label = rel_name[:-7]  # strip .nii.gz
                    label_files[label].append(fpath)
            else:
                # Single file ROI for that phase
                fpath, _ = items[0]
                label_files[exam_no].append(fpath)
        if label_files:
            exam_label_files[exam_no] = label_files
    return exam_label_files

def main():
    parser = argparse.ArgumentParser(description="Merge ROIs from different phases of an examination.")
    parser.add_argument("--rois_dir", type=str, required=True, help="Directory containing ROI files/folders.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save merged ROIs.")
    parser.add_argument("--strategy", type=str, required=True,
                        choices=['average', 'max', 'min', 'staple', 'union', 'intersection', 'majority_vote'],
                        help="Merging strategy.")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Threshold for converting soft ROIs to hard masks.")
    parser.add_argument("--include_non_contrast", action="store_true",
                        help="Also include ROIs without A/P/D postfix (non-contrast) in merging.")
    parser.add_argument("--save_uncertainty", action="store_true",
                        help="Save the uncertainty map (standard deviation of soft masks).")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="Number of parallel worker processes (0 or 1 = no multiprocessing, default 0).")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    exam_label_files = collect_exam_label_files(args.rois_dir, args.include_non_contrast)

    # Build tasks
    tasks = []
    skipped_count = 0
    for exam_no, label_dict in exam_label_files.items():
        multi_labels = len(label_dict) > 1
        if multi_labels:
            dest_exam_dir = os.path.join(args.output_dir, exam_no)
            os.makedirs(dest_exam_dir, exist_ok=True)
        for label, roi_files in label_dict.items():
            if multi_labels:
                output_filename = os.path.join(args.output_dir, exam_no, f"{label}.nii.gz")
            else:
                output_filename = os.path.join(args.output_dir, f"{exam_no}.nii.gz")

            if os.path.exists(output_filename):
                skipped_count += 1
                continue

            tasks.append((
                roi_files,
                output_filename,
                args.strategy,
                args.threshold,
                args.save_uncertainty,
            ))

    if skipped_count > 0:
        print(f"Skipped {skipped_count} already merged files.")

    if not tasks:
        print("All files are already merged. Nothing to do.")
        return

    num_workers = args.num_workers
    if num_workers <= 1:
        # Sequential fallback
        for t in tqdm(tasks, desc="Merging ROIs (sequential)"):
            _process_merge_task(t)
    else:
        if num_workers > mp.cpu_count():
            num_workers = mp.cpu_count()
        with mp.get_context("spawn").Pool(processes=num_workers) as pool:
            for _ in tqdm(pool.imap_unordered(_process_merge_task, tasks),
                          total=len(tasks), desc=f"Merging ROIs ({num_workers} workers)"):
                pass

if __name__ == "__main__":
    main()
