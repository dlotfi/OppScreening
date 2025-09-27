import os
import csv
import argparse
import logging
from datetime import datetime
from typing import Dict, List, Set, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import nibabel as nib
from tqdm.auto import tqdm
import re

CASE_DIR_PATTERN = re.compile(r"^PanTS_\d{8}$")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# CSV mismatch parsing (reuses format from find_mismatch_cases.py)
# ---------------------------------------------------------------------------

def parse_mismatch_details(details: str) -> Dict[str, Set[str]]:
    result: Dict[str, Set[str]] = {}
    details = details.strip()
    if not details:
        return result
    parts = details.split(';')
    for p in parts:
        if not p:
            continue
        if ':[' not in p or not p.endswith(']'):
            continue
        name, issues_part = p.split(':[' ,1)
        issues_part = issues_part[:-1]
        issues = [i.strip() for i in issues_part.split(',') if i.strip()]
        result[name] = set(issues)
    return result

# ---------------------------------------------------------------------------
# Comparison helper
# ---------------------------------------------------------------------------

def compare(seg_img: nib.Nifti1Image, ref_img: nib.Nifti1Image) -> List[str]:
    issues: List[str] = []
    ref_data = np.asanyarray(ref_img.dataobj)
    seg_data = np.asanyarray(seg_img.dataobj)
    if seg_data.shape != ref_data.shape:
        issues.append('shape')
    ref_spacing = ref_img.header.get_zooms()[: ref_data.ndim]
    seg_spacing = seg_img.header.get_zooms()[: seg_data.ndim]
    comp_len = min(len(ref_spacing), len(seg_spacing))
    if not np.allclose(ref_spacing[:comp_len], seg_spacing[:comp_len]):
        issues.append('spacing')
    if not np.allclose(ref_img.affine, seg_img.affine):
        issues.append('affine')
    return issues

# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def process_case(case_id: str, image_src_dir: str, label_src_dir: str, fixed_label_dst: str, segs_with_affine: Dict[str, Set[str]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    image_path = os.path.join(image_src_dir, case_id, 'ct.nii.gz')
    seg_dir = os.path.join(label_src_dir, case_id, 'segmentations')

    try:
        ref_img = nib.load(image_path)
    except Exception:
        logging.exception('Failed loading image for case %s', case_id)
        for seg_name, issues in segs_with_affine.items():
            rows.append({
                'PanTS ID': case_id,
                'segmentation file': seg_name,
                'original issues': ','.join(sorted(issues)),
                'copied_affine': False,
                'remaining issues': 'image load failed',
                'solved': False,
                'note': 'image load failed'
            })
        return rows

    for seg_name, issues in segs_with_affine.items():
        seg_path = os.path.join(seg_dir, seg_name)
        if not os.path.isfile(seg_path):
            rows.append({
                'PanTS ID': case_id,
                'segmentation file': seg_name,
                'original issues': ','.join(sorted(issues)),
                'copied_affine': False,
                'remaining issues': 'missing file',
                'solved': False,
                'note': 'segmentation file missing'
            })
            continue
        try:
            seg_img = nib.load(seg_path)
        except Exception:
            logging.exception('Failed loading segmentation %s for case %s', seg_name, case_id)
            rows.append({
                'PanTS ID': case_id,
                'segmentation file': seg_name,
                'original issues': ','.join(sorted(issues)),
                'copied_affine': False,
                'remaining issues': 'load failed',
                'solved': False,
                'note': 'segmentation load failed'
            })
            continue

        # Create new image with reference affine copied over (no data reorientation)
        new_img = nib.Nifti1Image(np.asanyarray(seg_img.dataobj), ref_img.affine, header=seg_img.header.copy())
        # Set qform/sform codes to match reference header if present
        try:
            ref_hdr = ref_img.header
            new_hdr = new_img.header
            # Copy pixdim untouched; only affine mats
            sform, scode = ref_hdr.get_sform(coded=True)
            qform, qcode = ref_hdr.get_qform(coded=True)
            if sform is not None:
                new_hdr.set_sform(sform, int(scode) if scode is not None else 1)
            if qform is not None:
                new_hdr.set_qform(qform, int(qcode) if qcode is not None else 1)
        except Exception:
            logging.debug('Failed to copy sform/qform for %s %s', case_id, seg_name)

        remaining = compare(new_img, ref_img)
        solved = len(remaining) == 0

        # Write output file
        out_seg_dir = os.path.join(fixed_label_dst, case_id, 'segmentations')
        os.makedirs(out_seg_dir, exist_ok=True)
        out_path = os.path.join(out_seg_dir, seg_name)
        try:
            nib.save(new_img, out_path)
            copied = True
            note = 'affine copied from image'
        except Exception:
            logging.exception('Failed saving fixed segmentation %s for case %s', seg_name, case_id)
            copied = False
            note = 'failed to save copied affine'

        rows.append({
            'PanTS ID': case_id,
            'segmentation file': seg_name,
            'original issues': ','.join(sorted(issues)),
            'copied_affine': copied,
            'remaining issues': '' if solved else ','.join(sorted(remaining)),
            'solved': solved,
            'note': note,
            'output path': out_path if copied else ''
        })

    return rows

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Copy image affine into segmentation files for affine mismatches.')
    parser.add_argument('--mismatch-csv', required=True, help='CSV produced by find_mismatch_cases.py')
    parser.add_argument('--image-src-dir', required=True, help='Directory containing PanTS_* case folders with ct.nii.gz')
    parser.add_argument('--label-src-dir', required=True, help='Directory containing PanTS_* case folders with segmentations subfolder (original labels)')
    parser.add_argument('--fixed-label-dst', required=True, help='Destination root to store fixed segmentation hierarchy')
    parser.add_argument('--workers', type=int, default=(os.cpu_count() or 1), help='Worker processes')
    args = parser.parse_args()

    workers = max(1, int(args.workers or 1))

    os.makedirs(args.fixed_label_dst, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(args.fixed_label_dst, f'affine_copy_{ts}.log')
    configure_logging(log_file)

    # Read mismatch CSV
    cases_affine: Dict[str, Dict[str, Set[str]]] = {}
    with open(args.mismatch_csv, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                mismatch_flag = str(row.get('mismatch','False')).strip().lower() == 'true'
                details = row.get('mismatch details','')
                case_id = row.get('PanTS ID') or ''
            except Exception:
                continue
            if not mismatch_flag or not details:
                continue
            parsed = parse_mismatch_details(details)
            affine_only = {k: v for k, v in parsed.items() if 'affine' in v}
            if affine_only:
                cases_affine[case_id] = affine_only

    if not cases_affine:
        logging.info('No affine mismatches found. Nothing to do.')
        print(f'No affine mismatches found. Log file: {log_file}')
        return

    image_cases = set(list_case_dirs(args.image_src_dir))
    label_cases = set(list_case_dirs(args.label_src_dir))
    valid_cases = sorted([c for c in cases_affine.keys() if c in image_cases and c in label_cases])

    if not valid_cases:
        logging.warning('No valid overlapping cases between image and label roots.')
        print(f'No overlapping cases. Log file: {log_file}')
        return

    results_rows: List[Dict[str, object]] = []

    try:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=configure_logging,
            initargs=(log_file,)
        ) as ex:
            futures = {
                ex.submit(process_case, cid, args.image_src_dir, args.label_src_dir, args.fixed_label_dst, cases_affine[cid]): cid
                for cid in valid_cases
            }
            for fut in tqdm(as_completed(futures), total=len(futures), desc='Copying affines'):
                cid = futures[fut]
                try:
                    rows = fut.result()
                except Exception:
                    logging.exception('Worker failed for case %s', cid)
                    rows = []
                results_rows.extend(rows)
    except Exception:
        logging.exception('Parallel execution failure')

    # Summaries
    total_cases = len(valid_cases)
    total_segments = len(results_rows)
    copied_ok = sum(1 for r in results_rows if r['copied_affine'])
    solved = sum(1 for r in results_rows if r['solved'])
    still_issues = total_segments - solved

    print('\n==== Affine Copy Summary ====')
    print(f'Total cases processed      : {total_cases}')
    print(f'Total segmentations handled: {total_segments}')
    print(f'Affine copied successfully : {copied_ok}')
    print(f'Solved (no remaining issues): {solved}')
    print(f'Remaining issues           : {still_issues}')
    print(f'Fixed labels root          : {args.fixed_label_dst}')
    print(f'Log file                   : {log_file}')

if __name__ == '__main__':
    main()
