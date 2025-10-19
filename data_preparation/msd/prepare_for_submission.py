import argparse
import re
from pathlib import Path
from typing import Optional, List

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
import logging
from tqdm import tqdm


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


def parse_args():
    p = argparse.ArgumentParser(description="Merge pancreas and cancer prob maps into multi-class masks.")
    p.add_argument("--input-dir", type=Path, required=True, help="Directory with pancreas_###_prob_{pancreas,cancer}.nii.gz")
    p.add_argument("--output-dir", type=Path, required=True, help="Directory to write pancreas_###.nii.gz")
    p.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for binarization (0-1).")
    p.add_argument("--crop-roi-margin", type=int, default=20, help="Padding (in voxels) around pancreas ROI.")
    p.add_argument("--min-cancer-size", type=int, default=20, help="Min cancer component size (voxels) to keep.")
    return p.parse_args()


def find_cases(input_dir: Path):
    # Match pancreas_###_prob_pancreas.nii.gz where ### is exactly 3 digits
    rx = re.compile(r"^pancreas_(\d{3})_prob_pancreas\.nii\.gz$")
    cases = []
    for f in input_dir.iterdir():
        m = rx.match(f.name)
        if m:
            cases.append(m.group(1))
    return sorted(set(cases))


def get_bbox_from_mask(mask: np.ndarray):
    # Returns (zmin,zmax, ymin,ymax, xmin,xmax) exclusive max
    if mask.ndim != 3:
        raise ValueError("Expected 3D mask")
    coords = np.where(mask)
    if coords[0].size == 0:
        return None
    zmin, ymin, xmin = [int(np.min(c)) for c in coords]
    zmax, ymax, xmax = [int(np.max(c)) + 1 for c in coords]
    return (zmin, zmax, ymin, ymax, xmin, xmax)


def pad_bbox(bbox, shape, margin):
    if bbox is None:
        # No bbox -> full image
        return (0, shape[0], 0, shape[1], 0, shape[2])
    zmin, zmax, ymin, ymax, xmin, xmax = bbox
    zmin = max(0, zmin - margin)
    ymin = max(0, ymin - margin)
    xmin = max(0, xmin - margin)
    zmax = min(shape[0], zmax + margin)
    ymax = min(shape[1], ymax + margin)
    xmax = min(shape[2], xmax + margin)
    return (zmin, zmax, ymin, ymax, xmin, xmax)


def largest_cc(mask: np.ndarray):
    if not mask.any():
        return mask
    labeled, n = ndi.label(mask, structure=ndi.generate_binary_structure(3, 1))
    if n <= 1:
        return mask
    sizes = ndi.sum(mask, labeled, index=np.arange(1, n + 1))
    keep_label = int(1 + np.argmax(sizes))
    return labeled == keep_label


def remove_small_cc(mask: np.ndarray, min_size: int):
    if not mask.any():
        return mask
    labeled, n = ndi.label(mask, structure=ndi.generate_binary_structure(3, 1))
    if n == 0:
        return mask
    counts = np.bincount(labeled.ravel())
    # labels with size >= min_size
    keep = np.where(counts >= min_size)[0]
    keep = keep[keep != 0]
    if keep.size == 0:
        return np.zeros_like(mask, dtype=bool)
    return np.isin(labeled, keep)


def roi_from_pancreas_prob(pan_prob: np.ndarray, thr: float, margin: int):
    # Primary: thresholded pancreas
    pan_seed = pan_prob >= thr
    if not pan_seed.any():
        # Fallback: top 0.5 percentile voxels
        hi = np.percentile(pan_prob, 99.5)
        if hi <= 0:
            return (0, pan_prob.shape[0], 0, pan_prob.shape[1], 0, pan_prob.shape[2])
        pan_seed = pan_prob >= hi
    pan_seed = largest_cc(pan_seed)
    bbox = get_bbox_from_mask(pan_seed)
    return pad_bbox(bbox, pan_prob.shape, margin)


def apply_roi_zero_out(prob: np.ndarray, bbox):
    zmin, zmax, ymin, ymax, xmin, xmax = bbox
    out = np.zeros_like(prob, dtype=prob.dtype)
    out[zmin:zmax, ymin:ymax, xmin:xmax] = prob[zmin:zmax, ymin:ymax, xmin:xmax]
    return out


def postprocess_pancreas(pan_prob: np.ndarray, thr: float):
    pan_mask = pan_prob >= thr
    if not pan_mask.any():
        # Fallback to high percentile
        hp = np.percentile(pan_prob, 99.0)
        pan_mask = pan_prob >= hp
    pan_mask = largest_cc(pan_mask)
    # Smooth morphology: close small gaps, fill holes
    st = ndi.generate_binary_structure(3, 1)
    pan_mask = ndi.binary_closing(pan_mask, structure=st, iterations=1)
    pan_mask = ndi.binary_fill_holes(pan_mask)
    return pan_mask.astype(bool)


def postprocess_cancer(can_prob: np.ndarray, thr: float, pan_mask: np.ndarray, min_size: int):
    can_mask = can_prob >= thr
    # Constrain to pancreas
    can_mask = np.logical_and(can_mask, pan_mask)
    if not can_mask.any():
        return can_mask
    st = ndi.generate_binary_structure(3, 1)
    # Light opening to remove speckles
    can_mask = ndi.binary_opening(can_mask, structure=st, iterations=1)
    can_mask = remove_small_cc(can_mask, min_size=min_size)
    return can_mask.astype(bool)


def process_case(case_id: str, inp_dir: Path, out_dir: Path, thr: float, margin: int, min_cancer_size: int):
    pan_path = inp_dir / f"pancreas_{case_id}_prob_pancreas.nii.gz"
    can_path = inp_dir / f"pancreas_{case_id}_prob_cancer.nii.gz"
    if not pan_path.exists():
        raise FileNotFoundError(f"Missing pancreas prob map: {pan_path}")

    pan_nii = nib.load(str(pan_path))
    pan_prob = np.asarray(pan_nii.get_fdata(), dtype=np.float32)

    if can_path.exists():
        can_nii = nib.load(str(can_path))
        can_prob = np.asarray(can_nii.get_fdata(), dtype=np.float32)
        # Validate alignment
        if can_prob.shape != pan_prob.shape or not np.allclose(can_nii.affine, pan_nii.affine):
            raise ValueError(f"Shape/affine mismatch between pancreas and cancer for case {case_id}")
    else:
        can_prob = np.zeros_like(pan_prob, dtype=np.float32)

    # ROI cropping based on pancreas
    bbox = roi_from_pancreas_prob(pan_prob, thr=thr, margin=margin)
    pan_prob = apply_roi_zero_out(pan_prob, bbox)
    can_prob = apply_roi_zero_out(can_prob, bbox)

    # Post-process and binarize
    pan_mask = postprocess_pancreas(pan_prob, thr=thr)
    can_mask = postprocess_cancer(can_prob, thr=thr, pan_mask=pan_mask, min_size=min_cancer_size)

    # Compose labels: cancer overrides pancreas
    pred = np.zeros_like(pan_prob, dtype=np.uint8)
    pred[pan_mask] = 1
    pred[can_mask] = 2

    # Save
    out_dir.mkdir(parents=True, exist_ok=True)
    hdr = pan_nii.header.copy()
    hdr.set_data_dtype(np.uint8)
    out_path = out_dir / f"pancreas_{case_id}.nii.gz"
    nib.save(nib.Nifti1Image(pred, affine=pan_nii.affine, header=hdr), str(out_path))
    return out_path


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "errors.log"
    configure_logging(log_path)

    cases = find_cases(args.input_dir)
    if not cases:
        print(f"No cases found in {args.input_dir}")
        return

    for cid in tqdm(cases, total=len(cases), desc="Processing"):
        try:
            out = process_case(
                case_id=cid,
                inp_dir=args.input_dir,
                out_dir=args.output_dir,
                thr=args.threshold,
                margin=args.crop_roi_margin,
                min_cancer_size=args.min_cancer_size,
            )
        except Exception as e:
            logging.error(f"Case {cid} failed: {e}", exc_info=True)
            continue


if __name__ == "__main__":
    main()
