import os
import csv
import argparse
import math
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import nibabel as nib
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm.auto import tqdm


PanTS_SuPreM_Map = {
    ("adrenal_gland_left", 1): ("adrenal_gland_left", 13),
    ("adrenal_gland_right", 2): ("adrenal_gland_right", 12),
    ("aorta", 3): ("aorta", 8),
    ("bladder", 4): ("bladder", 21),
    ("celiac_artery", 5): ("celiac_truck", 25),
    ("colon", 6): ("colon", 18),
    ("common_bile_duct", 7): None,
    ("duodenum", 8): ("duodenum", 14),
    ("femur_left", 9): ("femur_left", 23),
    ("femur_right", 10): ("femur_right", 24),
    ("gall_bladder", 11): ("gall_bladder", 4),
    ("kidney_left", 12): ("kidney_left", 3),
    ("kidney_right", 13): ("kidney_right", 2),
    ("liver", 14): ("liver", 6),
    ("lung_left", 15): ("lung_left", 17),
    ("lung_right", 16): ("lung_right", 16),
    ("pancreas", 17): ("pancreas", 11),
    ("pancreas_body", 18): None,
    ("pancreas_head", 19): None,
    ("pancreas_tail", 20): None,
    ("pancreatic_duct", 21): None,
    ("pancreatic_lesion", 22): ("pancreas_tumor", 28),
    ("postcava", 23): ("postcava", 9),
    ("prostate", 24): ("prostate", 22),
    ("spleen", 25): ("spleen", 1),
    ("stomach", 26): ("stomach", 7),
    ("superior_mesenteric_artery", 27): None,
    ("veins", 28): None,
}

# OrganSubSegmenter has also a "background" class (0) but we don't use it
PanTS_OrganSubSegmenter_Map = {
    ('adrenal_gland_left', 1): ('adrenal_gland_left', 8),
    ('adrenal_gland_right', 2): ('adrenal_gland_right', 9),
    ('aorta', 3): ('aorta', 1),
    ('bladder', 4): ('bladder', 10),
    ('celiac_artery', 5): ('celiac_trunk', 11),
    ('colon', 6): ('colon', 12),
    ('common_bile_duct', 7): None,
    ('duodenum', 8): ('duodenum', 13),
    ('femur_left', 9): ('femur_left', 15),
    ('femur_right', 10): ('femur_right', 16),
    ('gall_bladder', 11): ('gall_bladder', 2),
    ('kidney_left', 12): ('kidney_left', 3),
    ('kidney_right', 13): ('kidney_right', 4),
    ('liver', 14): ('liver', 35),
    ('lung_left', 15): ('lung_left', 19),
    ('lung_right', 16): ('lung_right', 20),
    ('pancreas', 17): ('pancreas', 36),
    ('pancreas_body', 18): ('pancreas_body', 33),
    ('pancreas_head', 19): ('pancreas_head', 32),
    ('pancreas_tail', 20): ('pancreas_tail', 34),
    ('pancreatic_duct', 21): None,
    ('pancreatic_lesion', 22): None,
    ('postcava', 23): ('postcava', 5),
    ('prostate', 24): ('prostate', 22),
    ('spleen', 25): ('spleen', 6),
    ('stomach', 26): ('stomach', 7),
    ('superior_mesenteric_artery', 27): None,
    ('veins', 28): None
}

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


def dice_score(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return float("nan")
    a = a.astype(bool)
    b = b.astype(bool)
    inter = np.logical_and(a, b).sum()
    total = a.sum() + b.sum()
    if total == 0:
        return 1.0
    return 2.0 * float(inter) / float(total)


def find_mask(seg_dir: str, basename: str) -> Optional[str]:
    candidate = os.path.join(seg_dir, f"{basename}.nii.gz")
    if os.path.isfile(candidate):
        return candidate
    return None


def load_mask(path: str) -> Optional[np.ndarray]:
    try:
        img = nib.load(path)
        data = np.asanyarray(img.dataobj)
        return data
    except Exception:
        logging.error("Failed to load mask: %s", path, exc_info=True)
        return None


def compute_case_dice(
    case_id: str,
    src_seg_dir: str,
    ref_seg_dir: str,
    cat_map: Dict[str, str]
) -> Dict[str, float]:
    result: Dict[str, float] = {}

    for cat, mapped_name in cat_map.items():
        src_path = find_mask(src_seg_dir, cat)
        ref_path = find_mask(ref_seg_dir, mapped_name)

        if not src_path or not ref_path:
            logging.warning("Missing mask for case %s category '%s' (src: %s, ref: %s)",
                            case_id, cat, bool(src_path), bool(ref_path))
            result[cat] = float("nan")
            continue

        src_arr = load_mask(src_path)
        ref_arr = load_mask(ref_path)

        if src_arr is None or ref_arr is None:
            result[cat] = float("nan")
            continue

        if src_arr.shape != ref_arr.shape:
            logging.warning("Shape mismatch for case %s category '%s' (src: %s, ref: %s)",
                            case_id, cat, src_arr.shape, ref_arr.shape)
            result[cat] = float("nan")
            continue

        # Binarize masks: any nonzero voxel is foreground
        d = dice_score(src_arr > 0, ref_arr > 0)
        result[cat] = d

    return result


def _to_float(val: object) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if s == "":
        return None
    try:
        return float(s)
    except Exception:
        return None


def process_case(
    case_id: str,
    src_dir: str,
    ref_dir: str,
    ref_seg_subdir: str,
    categories: List[str],
    cat_map: Dict[str, str],
    threshold: float,
    existing_row: Optional[Dict[str, object]] = None
) -> Tuple[str, Dict[str, object]]:
    try:
        src_seg_dir = os.path.join(src_dir, case_id, "segmentations")
        ref_seg_dir = os.path.join(ref_dir, case_id, ref_seg_subdir)

        row: Dict[str, object] = {"PanTS ID": case_id}

        # Decide which categories actually need computing (only empty ones)
        needs_compute: List[str] = []
        if existing_row:
            for cat in categories:
                if str(existing_row.get(cat, "")).strip() == "":
                    needs_compute.append(cat)
        else:
            needs_compute = list(categories)

        # If segmentations directories are missing, preserve existing values and keep missing as empty
        if not os.path.isdir(src_seg_dir) or not os.path.isdir(ref_seg_dir):
            logging.warning("Missing segmentations folder(s) for case %s", case_id)
            mismatch_list: List[str] = []
            for cat in categories:
                if existing_row and str(existing_row.get(cat, "")).strip() != "":
                    f = _to_float(existing_row.get(cat))
                    if f is None:
                        row[cat] = ""
                        mismatch_list.append(cat)
                    else:
                        row[cat] = f
                        if f < threshold:
                            mismatch_list.append(cat)
                else:
                    row[cat] = ""
                    mismatch_list.append(cat)
            row["mismatch"] = ";".join(mismatch_list)
            return case_id, row

        # Compute Dice only for categories that need it
        sub_map = {k: cat_map[k] for k in needs_compute}
        dice_map = compute_case_dice(case_id, src_seg_dir, ref_seg_dir, sub_map) if needs_compute else {}

        mismatch_list: List[str] = []
        for cat in categories:
            if cat in dice_map:
                d = dice_map.get(cat, float("nan"))
                if d is None or (isinstance(d, float) and math.isnan(d)):
                    row[cat] = ""
                    mismatch_list.append(cat)
                else:
                    row[cat] = round(d, 4)
                    if d < threshold:
                        mismatch_list.append(cat)
            else:
                # Keep existing value if present, otherwise mark missing
                if existing_row and str(existing_row.get(cat, "")).strip() != "":
                    f = _to_float(existing_row.get(cat))
                    if f is None:
                        row[cat] = ""
                        mismatch_list.append(cat)
                    else:
                        row[cat] = f
                        if f < threshold:
                            mismatch_list.append(cat)
                else:
                    row[cat] = ""
                    mismatch_list.append(cat)

        row["mismatch"] = ";".join(mismatch_list)
        return case_id, row
    except Exception:
        logging.exception("Unhandled exception while processing case %s", case_id)
        row = {"PanTS ID": case_id}
        for cat in categories:
            row[cat] = ""
        row["mismatch"] = ";".join(categories)
        return case_id, row


def read_existing_csv(path: str) -> Dict[str, Dict[str, object]]:
    rows: Dict[str, Dict[str, object]] = {}
    try:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                cid = r.get("PanTS ID")
                if not cid:
                    continue
                # Normalize whitespace in values
                norm = {k: (v.strip() if isinstance(v, str) else v) for k, v in r.items()}
                rows[cid] = norm
    except FileNotFoundError:
        pass
    except Exception:
        logging.exception("Failed to read existing CSV: %s", path)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Compute per-category Dice between src and ref PanTS masks.")
    parser.add_argument("--src-dir", required=True, help="Path to source root dir containing case subfolders.")
    parser.add_argument("--ref-dir", required=True, help="Path to reference root dir containing case subfolders.")
    parser.add_argument("--out-csv", required=True, help="Output CSV path.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Dice threshold for mismatch flagging.")
    parser.add_argument("--workers", type=int, default=(os.cpu_count() or 1), help="Number of worker processes.")
    parser.add_argument("--ref-model", choices=["SuPreM", "OrganSubSegmenter"], required=True,
                        help="Reference model to check the source masks with.")
    args = parser.parse_args()

    src_dir = args.src_dir
    ref_dir = args.ref_dir
    out_csv = args.out_csv
    threshold = args.threshold
    workers = max(1, int(args.workers or 1))

    # Build timestamped log file next to the CSV and ensure directory exists
    out_dir = os.path.dirname(out_csv) or "."
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base, _ = os.path.splitext(out_csv)
    log_file = f"{base}_{ts}.log"

    # Configure logging early
    configure_logging(log_file)

    # Select mapping and ref segmentation subdirectory
    if args.ref_model == "SuPreM":
        selected_mapping = PanTS_SuPreM_Map
        ref_seg_subdir = "segmentations"
    else:
        selected_mapping = PanTS_OrganSubSegmenter_Map
        ref_seg_subdir = "predictions"

    logging.info("Using reference model '%s'", args.ref_model)

    # Categories to evaluate: only those with a non-None mapping
    cat_map = {k[0]: v[0] for k, v in selected_mapping.items() if v is not None}
    categories = list(cat_map.keys())

    # Discover common case IDs
    src_cases = {d for d in os.listdir(src_dir) if os.path.isdir(os.path.join(src_dir, d))}
    ref_cases = {d for d in os.listdir(ref_dir) if os.path.isdir(os.path.join(ref_dir, d))}
    common_cases = sorted(src_cases & ref_cases)

    # Resume from existing CSV if present
    existing_rows = read_existing_csv(out_csv) if os.path.isfile(out_csv) else {}
    if existing_rows:
        logging.info("Loaded existing CSV with %d rows from %s", len(existing_rows), out_csv)

    # Determine which cases need any computation (any empty cell among our categories)
    to_process: List[str] = []
    for cid in common_cases:
        row = existing_rows.get(cid)
        if row is None:
            to_process.append(cid)
            continue
        if any(str(row.get(cat, "")).strip() == "" for cat in categories):
            to_process.append(cid)

    # Prepare CSV header
    fieldnames = ["PanTS ID"] + categories + ["mismatch"]
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)

    # Parallel processing with progress bar
    results: Dict[str, Dict[str, object]] = {}

    if to_process:
        try:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=configure_logging,
                initargs=(log_file,)
            ) as ex:
                futures = {
                    ex.submit(
                        process_case,
                        case_id,
                        src_dir,
                        ref_dir,
                        ref_seg_subdir,
                        categories,
                        cat_map,
                        threshold,
                        existing_rows.get(case_id)
                    ): case_id
                    for case_id in to_process
                }
                for fut in tqdm(as_completed(futures), total=len(futures), desc="Computing missing Dice"):
                    cid = futures[fut]
                    try:
                        case_id, row = fut.result()
                    except Exception:
                        logging.exception("Worker future raised for case %s", cid)
                        row = {"PanTS ID": cid, **{c: "" for c in categories}, "mismatch": ";".join(categories)}
                        case_id = cid
                    results[case_id] = row
        except Exception:
            logging.exception("Failed during parallel execution")
            # Mark all to_process cases as failed
            for cid in to_process:
                results[cid] = {"PanTS ID": cid, **{c: "" for c in categories}, "mismatch": ";".join(categories)}
    else:
        logging.info("No missing Dice scores detected; nothing to compute.")

    # Merge: use updated rows for processed cases; keep existing for others
    final_rows: Dict[str, Dict[str, object]] = dict(existing_rows)
    final_rows.update(results)

    # Ensure all common cases are present
    for cid in common_cases:
        if cid not in final_rows:
            final_rows[cid] = {"PanTS ID": cid, **{c: "" for c in categories}, "mismatch": ";".join(categories)}

    # Write CSV deterministically by case_id
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for case_id in common_cases:
            writer.writerow(final_rows.get(
                case_id,
                {"PanTS ID": case_id, **{c: "" for c in categories}, "mismatch": ";".join(categories)}
            ))

    print(f"Saved CSV to: {out_csv}\nLog file: {log_file}")


if __name__ == "__main__":
    main()
