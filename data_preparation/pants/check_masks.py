import os
import csv
import argparse
from datetime import datetime

import nibabel as nib
import numpy as np
from typing import Optional, Tuple, List, Dict
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm.auto import tqdm


def configure_logging(log_file: Optional[str], level: int = logging.INFO) -> None:
    fmt = logging.Formatter("%(asctime)s [%(processName)s] %(levelname)s: %(message)s")
    handlers: List[logging.Handler] = []
    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        handlers.append(fh)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    handlers.append(ch)
    logging.basicConfig(level=level, handlers=handlers, force=True)

def load_nifti(path: str):
    """Load a NIfTI file and return image object and data array, or (None, None) on failure."""
    try:
        img = nib.load(path)
        data = img.get_fdata()
        return img, data
    except Exception as e:
        logging.error(f"ERROR loading {path}: {e}")
        return None, None

def compute_volume(mask: np.ndarray, voxel_dims: Tuple[float, float, float]) -> float:
    """Compute volume (mm^3) of non-zero voxels in mask."""
    if mask is None:
        return 0.0
    non_zero = np.count_nonzero(mask)
    return float(non_zero * np.prod(voxel_dims))

# REPLACED worker to return dict row (style similarity)
def process_seg_dir(seg_dir: str, lesion_filename: str, pancreas_filename: str, pancreas_component_filenames: List[str]) -> Dict[str, str]:
    patient_id = os.path.basename(os.path.dirname(seg_dir))
    lesion_path = os.path.join(seg_dir, lesion_filename)
    pancreas_path = os.path.join(seg_dir, pancreas_filename)

    lesion_volume = ""
    fraction_inside = ""
    pancreas_vs_components_dsc = ""
    components_overlap = ""
    pancreas_volume = ""
    pancreas_head_volume = ""
    pancreas_body_volume = ""
    pancreas_tail_volume = ""

    # Load pancreas first (needed for both lesion fraction + union check)
    pancreas_img, pancreas_data = load_nifti(pancreas_path)
    pancreas_binary = None
    if pancreas_img is not None:
        pancreas_binary = (pancreas_data > 0)
        pancreas_voxel_dims = pancreas_img.header.get_zooms()[:3]
        pancreas_volume_val = compute_volume(pancreas_binary, pancreas_voxel_dims)
        pancreas_volume = f"{pancreas_volume_val:.4f}"

    # Lesion computations (unchanged except pancreas load moved earlier)
    lesion_img, lesion_data = load_nifti(lesion_path)
    if lesion_img is not None:
        voxel_dims = lesion_img.header.get_zooms()[:3]
        lesion_binary = (lesion_data > 0)
        lesion_volume_val = compute_volume(lesion_binary, voxel_dims)
        lesion_volume = f"{lesion_volume_val:.4f}"
        if lesion_volume_val > 0 and pancreas_binary is not None:
            if pancreas_binary.shape == lesion_binary.shape:
                intersection_mask = lesion_binary & pancreas_binary
                intersection_volume_val = compute_volume(intersection_mask, voxel_dims)
                fraction_inside = f"{(intersection_volume_val / lesion_volume_val):.6f}"
            else:
                logging.warning("Shape mismatch (skipped intersection) for %s", patient_id)
    else:
        logging.warning("Failed to load lesion mask for %s", patient_id)

    # Pancreas components union check
    if pancreas_binary is not None:
        component_names_unique = []
        for n in pancreas_component_filenames:
            if n not in component_names_unique:
                component_names_unique.append(n)
        comp_arrays: List[np.ndarray] = []
        shapes_ok = True
        for fname in component_names_unique:
            comp_path = os.path.join(seg_dir, fname)
            if not os.path.exists(comp_path):
                shapes_ok = False
                break
            c_img, c_data = load_nifti(comp_path)
            if c_img is None:
                shapes_ok = False
                break
            c_bin = (c_data > 0)
            if c_bin.shape != pancreas_binary.shape:
                logging.warning("Pancreas component shape mismatch for %s (%s)", patient_id, fname)
                shapes_ok = False
                break
            comp_arrays.append(c_bin)
            # compute per-component volume
            c_voxel_dims = c_img.header.get_zooms()[:3]
            c_vol_val = compute_volume(c_bin, c_voxel_dims)
            c_vol_fmt = f"{c_vol_val:.4f}"
            if fname == "pancreas_head.nii.gz":
                pancreas_head_volume = c_vol_fmt
            elif fname == "pancreas_body.nii.gz":
                pancreas_body_volume = c_vol_fmt
            elif fname == "pancreas_tail.nii.gz":
                pancreas_tail_volume = c_vol_fmt
        if shapes_ok and comp_arrays:
            union_components = np.zeros_like(pancreas_binary, dtype=bool)
            for c in comp_arrays:
                union_components |= c
            # Compute Dice coefficient instead of 0/1 exact match flag
            intersection = union_components & pancreas_binary
            sum_intersection = np.count_nonzero(intersection)
            sum_union_components = np.count_nonzero(union_components)
            sum_pancreas = np.count_nonzero(pancreas_binary)
            denom = (sum_union_components + sum_pancreas)
            if denom > 0:
                dice = (2.0 * sum_intersection) / denom
                pancreas_vs_components_dsc = f"{dice:.4f}"
            # Overlap check (only if >=2 components)
            if len(comp_arrays) >= 2:
                stacked = np.stack(comp_arrays, axis=0)
                overlap_exists = np.any(stacked.sum(axis=0) > 1)
                components_overlap = "1" if overlap_exists else "0"

    return {
        "PanTS ID": patient_id,
        "lesion_volume_mm3": lesion_volume,
        "pancreas_volume_mm3": pancreas_volume,
        "lesion_in_pancreas": fraction_inside,
        "pancreas_head_volume_mm3": pancreas_head_volume,
        "pancreas_body_volume_mm3": pancreas_body_volume,
        "pancreas_tail_volume_mm3": pancreas_tail_volume,
        "pancreas_vs_components_dsc": pancreas_vs_components_dsc,
        "components_overlap": components_overlap
    }

def analyze_lesion_volumes(
    root_path: str,
    output_csv_path: str,
    workers: int = 1
):
    """
    Traverse patient folders under root_path, locate segmentation folder containing the lesion
    and pancreas masks, compute lesion volume, intersection volume with pancreas, and write CSV.
    """
    lesion_filename = "pancreatic_lesion.nii.gz"
    pancreas_filename = "pancreas.nii.gz"
    pancreas_component_filenames = ["pancreas_head.nii.gz", "pancreas_body.nii.gz", "pancreas_tail.nii.gz"]
    if not os.path.isdir(root_path):
        logging.error("Root path does not exist: %s", root_path)
        return 0, 0, 0

    segmentation_dirs: List[str] = []
    for subdir, dirs, files in os.walk(root_path):
        if os.path.basename(subdir) == "segmentations":
            segmentation_dirs.append(subdir)

    if not segmentation_dirs:
        logging.error("No 'segmentations' folders found.")
        return 0, 0, 0

    segmentation_dirs.sort()
    total = len(segmentation_dirs)

    rows: List[Dict[str, str]] = []

    workers = max(1, min(workers, total))
    # Parallel execution (similar style to copy_affine_mismatch.py)
    try:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=configure_logging,
            initargs=(None, logging.getLogger().level)
        ) as ex:
            futures = {
                ex.submit(
                    process_seg_dir,
                    seg_dir,
                    lesion_filename,
                    pancreas_filename,
                    pancreas_component_filenames
                ): seg_dir
                for seg_dir in segmentation_dirs
            }
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Analyzing lesions"):
                seg_dir = futures[fut]
                try:
                    row = fut.result()
                except Exception:
                    logging.exception("Worker failed for %s", seg_dir)
                    continue
                rows.append(row)
    except Exception:
        logging.exception("Parallel execution failure")

    # Sort rows by patient ID for deterministic output
    rows.sort(key=lambda r: r["PanTS ID"])

    # Stats
    patients_processed = len(rows)
    lesions_non_empty = sum(1 for r in rows if r["lesion_volume_mm3"] not in ("", "0.0000"))
    with_fraction = sum(1 for r in rows if r["lesion_in_pancreas"])

    # Write CSV
    try:
        out_dir = os.path.dirname(output_csv_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output_csv_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "PanTS ID",
                    "lesion_volume_mm3",
                    "pancreas_volume_mm3",
                    "lesion_in_pancreas",
                    "pancreas_head_volume_mm3",
                    "pancreas_body_volume_mm3",
                    "pancreas_tail_volume_mm3",
                    "pancreas_vs_components_dsc",
                    "components_overlap"
                ]
            )
            writer.writeheader()
            writer.writerows(rows)
    except IOError as e:
        logging.error("Error writing CSV '%s': %s", output_csv_path, e)

    return patients_processed, lesions_non_empty, with_fraction

def main():
    parser = argparse.ArgumentParser(
        description="Analyze pancreatic lesion volumes, fraction inside pancreas, and check pancreas component union."
    )
    parser.add_argument("--src-dir", required=True, help="Path to source root directory containing patient folders.")
    parser.add_argument("--out-csv", required=True, help="Output CSV path.")
    parser.add_argument("--workers", type=int, default=(os.cpu_count() or 1), help="Worker processes.")
    args = parser.parse_args()

    out_csv = args.out_csv

    out_dir = os.path.dirname(out_csv) or "."
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base, _ = os.path.splitext(out_csv)
    log_file = f"{base}_{ts}.log"
    configure_logging(log_file)

    patients_processed, lesions_non_empty, with_fraction = analyze_lesion_volumes(
        root_path=args.src_dir,
        output_csv_path=out_csv,
        workers=args.workers
    )

    print("\n==== Lesion Volume Summary ====")
    print(f"Patients processed                : {patients_processed}")
    print(f"Lesions with non-zero volume      : {lesions_non_empty}")
    print(f"Lesions with computed fraction    : {with_fraction}")
    print(f"Output CSV                        : {out_csv}")
    print(f"Log file                          : {log_file}")
    print("Pancreas vs components dsc column    : pancreas_vs_components_dsc (Dice similarity between union of components and pancreas; blank=not computed)")
    print("Pancreas components overlap column  : components_overlap (1=overlap detected, 0=no overlap, blank=not computed)")
    print("Pancreas components volumes columns : pancreas_volume_mm3, pancreas_head_volume_mm3, pancreas_body_volume_mm3, pancreas_tail_volume_mm3")

if __name__ == "__main__":
    main()
