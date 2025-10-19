import argparse
import json
import logging
import os
from pathlib import Path
from typing import List, Tuple, Set, Optional

import nibabel as nib
import numpy as np
from tqdm import tqdm


IGNORE_LIST = [
    "Task03_Liver/liver_141.nii.gz",
    "Task03_Liver/liver_156.nii.gz",
    "Task03_Liver/liver_160.nii.gz",
    "Task03_Liver/liver_161.nii.gz",
    "Task03_Liver/liver_162.nii.gz",
    "Task03_Liver/liver_164.nii.gz",
    "Task03_Liver/liver_167.nii.gz",
    "Task03_Liver/liver_182.nii.gz",
    "Task03_Liver/liver_189.nii.gz",
    "Task03_Liver/liver_190.nii.gz",
    "Task08_HepaticVessel/hepaticvessel_247.nii.gz",
]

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


def find_dataset_json_dirs(root: Path) -> List[Path]:
    # Recursively find directories containing a dataset.json
    results: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        if "dataset.json" in filenames:
            results.append(Path(dirpath))
    return results


def load_test_list(dataset_json_path: Path) -> List[str]:
    try:
        with open(dataset_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        test_list = data.get("test", [])
        if not isinstance(test_list, list):
            logging.error(f"'test' key in {dataset_json_path} is not a list. Skipping.")
            return []
        # Filter to strings only
        test_list = [p for p in test_list if isinstance(p, str)]
        return test_list
    except Exception as e:
        logging.exception(f"Failed to read {dataset_json_path}: {e}")
        return []


def build_tasks(input_dir: Path, output_dir: Path) -> List[Tuple[Path, Path]]:
    dataset_dirs = find_dataset_json_dirs(input_dir)
    tasks: List[Tuple[Path, Path]] = []

    for ds_dir in dataset_dirs:
        dataset_json_path = ds_dir / "dataset.json"
        test_list = load_test_list(dataset_json_path)
        if not test_list:
            continue

        ds_name = ds_dir.name
        base_out_dir = output_dir / ds_name
        used_basenames: Set[str] = set()

        for rel_path in test_list:
            rel_p = Path(rel_path)
            in_path = rel_p if rel_p.is_absolute() else (ds_dir / rel_p)
            out_name = rel_p.name  # keep only the filename

            # Skip files in the ignore list (matching "<dataset>/<filename>")
            if f"{ds_name}/{out_name}" in IGNORE_LIST:
                continue

            if out_name in used_basenames:
                logging.error(
                    f"Duplicate output filename '{out_name}' in dataset '{ds_name}'. "
                    f"Skipping input: {in_path}"
                )
                continue
            used_basenames.add(out_name)

            out_path = (base_out_dir / out_name)
            tasks.append((in_path.resolve(), out_path.resolve()))
    return tasks


def create_empty_nifti_like(input_path: Path, output_path: Path) -> None:
    try:
        img = nib.load(str(input_path))
        shape = img.shape
        affine = img.affine
        header = img.header.copy()
        header.set_data_dtype(np.uint8)

        # If input is 4D (or higher), drop the 4th+ dimensions; produce a 3D single-channel output
        if len(shape) >= 4:
            logging.warning(f"Dropping 4th+ dimension for {input_path.name}: {shape} -> {shape[:3]}")
            shape = shape[:3]

        data = np.zeros(shape, dtype=np.uint8)
        empty_img = nib.Nifti1Image(data, affine=affine, header=header)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(empty_img, str(output_path))
    except Exception as e:
        logging.exception(f"Error processing {input_path}: {e}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create empty uint8 NIfTI files for all 'test' entries in dataset.json files under --input-dir."
    )
    parser.add_argument("--input-dir", required=True, type=Path, help="Root directory to search for dataset.json files.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Root directory to write empty NIfTI files.")
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir: Path = args.input_dir.expanduser().resolve()
    output_dir: Path = args.output_dir.expanduser().resolve()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "errors.log"
    configure_logging(log_path)

    if not input_dir.exists():
        logging.error(f"Input directory does not exist: {input_dir}")
        return

    tasks = build_tasks(input_dir, output_dir)
    if not tasks:
        print("No tasks found. Ensure dataset.json files with a 'test' list exist under the input directory.")
        return

    print(f"Found {len(tasks)} NIfTI files to process.")
    for in_path, out_path in tqdm(tasks, desc="Creating empty masks", unit="file"):
        if not in_path.exists():
            logging.error(f"Input file not found: {in_path}")
            continue
        create_empty_nifti_like(in_path, out_path)

    print("Done.")


if __name__ == "__main__":
    main()
