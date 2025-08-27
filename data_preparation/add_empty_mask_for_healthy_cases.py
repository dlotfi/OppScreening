#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
import nibabel as nib
import numpy as np

def parse_args():
    p = argparse.ArgumentParser(
        description="Create empty NIfTI masks in immediate subfolders if target mask missing."
    )
    p.add_argument("root", type=Path, help="Root folder whose immediate subfolders are scanned.")
    p.add_argument("--orig-name", required=True, help="Existing NIfTI filename to copy shape/affine from (e.g. pancreas_tumor_orig.nii.gz).")
    p.add_argument("--mask-name", required=True, help="Mask filename to create if absent (e.g. pancreas_tumor.nii.gz).")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing mask file if it already exists.")
    return p.parse_args()

def immediate_subdirs(root: Path):
    for entry in root.iterdir():
        if entry.is_dir():
            yield entry

def create_empty_mask(src_path: Path, dst_path: Path, overwrite=False):
    if not src_path.exists():
        print(f"[WARN] Source file missing: {src_path}", file=sys.stderr)
        return False, "missing_source"
    if dst_path.exists() and not overwrite:
        print(f"[SKIP] Target exists: {dst_path}")
        return False, "exists"
    try:
        img = nib.load(str(src_path))
    except Exception as e:
        print(f"[ERROR] Failed loading {src_path}: {e}", file=sys.stderr)
        return False, "load_error"
    data_shape = img.shape
    zeros = np.zeros(data_shape, dtype=np.uint8)
    new_img = nib.Nifti1Image(zeros, affine=img.affine, header=img.header)
    new_img.set_data_dtype(np.uint8)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(new_img, str(dst_path))
    print(f"[OK] Wrote empty mask: {dst_path} shape={data_shape}")
    return True, "written"

def main():
    args = parse_args()
    root = args.root
    if not root.is_dir():
        print(f"Root path is not a directory: {root}", file=sys.stderr)
        sys.exit(1)
    processed = 0
    written = 0
    for sub in immediate_subdirs(root):
        src = sub / args.orig_name
        dst = sub / args.mask_name
        processed += 1
        success, status = create_empty_mask(src, dst, overwrite=args.overwrite)
        if status == "written":
            written += 1
    print(f"Summary: subfolders inspected={processed}, masks created={written}")

if __name__ == "__main__":
    main()
