import os
import re
import csv
import argparse
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import nibabel as nib
from tqdm.auto import tqdm

# Pattern for PanTS case directories
CASE_DIR_PATTERN = re.compile(r"^PanTS_\d{8}$")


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


def list_case_dirs(root: str) -> List[str]:
    try:
        return [d for d in os.listdir(root) if CASE_DIR_PATTERN.match(d) and os.path.isdir(os.path.join(root, d))]
    except FileNotFoundError:
        logging.error("Root directory not found: %s", root)
        return []


def load_nifti(path: str):
    try:
        return nib.load(path)
    except Exception:
        logging.exception("Failed to load NIfTI: %s", path)
        return None


def format_shape(shape: Tuple[int, ...]) -> str:
    return f"({', '.join(str(int(s)) for s in shape)})"


def format_spacing(spacing: Tuple[float, ...]) -> str:
    return f"({', '.join(f'{float(s):.6g}' for s in spacing)})"


def compare_arrays(
    case_id: str,
    image_path: str,
    seg_dir: str
) -> Tuple[str, Dict[str, object]]:
    """Compare image (ct.nii.gz) with each segmentation in seg_dir.

    Returns (case_id, row_dict) where row_dict has:
      - PanTS ID
      - shape (string)
      - spacing (string)
      - mismatch (True/False)
      - mismatch details (string)
    """
    row: Dict[str, object] = {"PanTS ID": case_id, "shape": "", "spacing": "", "mismatch": False, "mismatch details": ""}
    details: List[str] = []

    # Load image (assumed to exist). If it fails, we log and return empty mismatch details.
    img = load_nifti(image_path)
    if img is None:
        logging.error("Image load failed for case %s (path=%s).", case_id, image_path)
        # We cannot derive shape/spacing; leave mismatch False (user requested errors not in CSV)
        return case_id, row

    img_data = np.asanyarray(img.dataobj)
    img_shape = img_data.shape
    img_spacing = img.header.get_zooms()[:len(img_shape)]
    img_affine = img.affine

    row["shape"] = format_shape(img_shape)
    row["spacing"] = format_spacing(img_spacing)

    # Enumerate segmentation files (assumed directory exists & contains files)
    try:
        seg_files = [f for f in os.listdir(seg_dir) if f.endswith('.nii') or f.endswith('.nii.gz')]
    except Exception:
        logging.exception("Failed listing segmentations for case %s (dir=%s)", case_id, seg_dir)
        return case_id, row  # No mismatch details recorded

    for seg_name in seg_files:
        seg_path = os.path.join(seg_dir, seg_name)
        seg_img = load_nifti(seg_path)
        if seg_img is None:
            # Log only; do not add to mismatch details per user request
            logging.error("Segmentation load failed for case %s file %s", case_id, seg_name)
            continue
        seg_data = np.asanyarray(seg_img.dataobj)
        seg_shape = seg_data.shape
        seg_spacing = seg_img.header.get_zooms()[:len(seg_shape)]
        seg_affine = seg_img.affine

        issue_parts: List[str] = []
        if seg_shape != img_shape:
            issue_parts.append("shape")
        comp_len = min(len(img_spacing), len(seg_spacing))
        if not np.allclose(img_spacing[:comp_len], seg_spacing[:comp_len]):
            issue_parts.append("spacing")
        if not np.allclose(img_affine, seg_affine):
            issue_parts.append("affine")
        if issue_parts:
            details.append(f"{seg_name}:[{','.join(issue_parts)}]")

    if details:
        row["mismatch"] = True
        row["mismatch details"] = ";".join(details)

    return case_id, row


def main():
    parser = argparse.ArgumentParser(description="Find mismatches (shape/spacing/affine) between image ct.nii.gz and segmentation files.")
    parser.add_argument("--image-src-dir", required=True, help="Path containing PanTS_* case folders with ct.nii.gz")
    parser.add_argument("--label-src-dir", required=True, help="Path containing PanTS_* case folders with segmentations subfolder")
    parser.add_argument("--out-csv", required=True, help="Output CSV path")
    parser.add_argument("--workers", type=int, default=(os.cpu_count() or 1), help="Number of worker processes")
    args = parser.parse_args()

    image_src_dir = args.image_src_dir
    label_src_dir = args.label_src_dir
    out_csv = args.out_csv
    workers = max(1, int(args.workers or 1))

    # Prepare output directory & logging
    out_dir = os.path.dirname(out_csv) or "."
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base, _ = os.path.splitext(out_csv)
    log_file = f"{base}_{ts}.log"
    configure_logging(log_file)

    # Discover cases (assume present in both directories)
    image_cases = set(list_case_dirs(image_src_dir))
    label_cases = set(list_case_dirs(label_src_dir))
    # Just intersect to be safe, without logging missing ones (user states there are none)
    case_ids = sorted(image_cases & label_cases)

    if not case_ids:
        logging.error("No cases found. Check directory paths.")
        print(f"Saved CSV to: {out_csv}\nLog file: {log_file}")
        return

    fieldnames = ["PanTS ID", "shape", "spacing", "mismatch", "mismatch details"]
    results: Dict[str, Dict[str, object]] = {}

    try:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=configure_logging,
            initargs=(log_file,)
        ) as ex:
            futures = {
                ex.submit(
                    compare_arrays,
                    case_id,
                    os.path.join(image_src_dir, case_id, "ct.nii.gz"),
                    os.path.join(label_src_dir, case_id, "segmentations")
                ): case_id for case_id in case_ids
            }
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Checking cases"):
                cid = futures[fut]
                try:
                    case_id, row = fut.result()
                except Exception:
                    logging.exception("Worker failed for case %s", cid)
                    # Per user request do not include error tokens in details
                    row = {"PanTS ID": cid, "shape": "", "spacing": "", "mismatch": False, "mismatch details": ""}
                    case_id = cid
                results[case_id] = row
    except Exception:
        logging.exception("Parallel execution failure")

    # Write CSV sorted by case id
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for cid in case_ids:
            writer.writerow(results.get(cid, {"PanTS ID": cid, "shape": "", "spacing": "", "mismatch": False, "mismatch details": ""}))

    print(f"Saved CSV to: {out_csv}\nLog file: {log_file}")


if __name__ == "__main__":
    main()
