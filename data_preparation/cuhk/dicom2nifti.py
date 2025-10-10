import argparse
import os
import re
import csv
import SimpleITK as sitk
from concurrent.futures import ProcessPoolExecutor


def sanitize_filename(filename):
    """
    Sanitize the filename by replacing or removing invalid characters.
    This helps avoid any issues with special characters in the file name.
    """
    return "".join(c if c.isalnum() or c in ('_', '-') else '_' for c in filename).strip()


def convert_series_dir(series_dir, patient_output_dir):
    """
    Convert all DICOM series IDs found inside a {series_name} directory.
    The first series becomes {series_name}.nii.gz, subsequent ones get _2, _3 ...
    """
    series_name = os.path.basename(series_dir.rstrip("/"))
    safe_series_name = sanitize_filename(series_name)
    if not os.path.exists(patient_output_dir):
        os.makedirs(patient_output_dir, exist_ok=True)

    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(series_dir)
    if not series_ids:
        print(f"WARNING: No DICOM series found in {series_dir}")
        return []

    rows = []
    for idx, series_id in enumerate(series_ids, start=1):
        file_names = reader.GetGDCMSeriesFileNames(series_dir, series_id)
        if not file_names:
            continue
        reader.SetFileNames(file_names)
        try:
            image = reader.Execute()
        except Exception:
            continue

        if idx == 1:
            out_name = f"{safe_series_name}.nii.gz"
        else:
            out_name = f"{safe_series_name}_{idx}.nii.gz"
        out_path = os.path.join(patient_output_dir, out_name)
        try:
            sitk.WriteImage(image, out_path)
        except Exception:
            continue

        # Metadata extraction from first slice
        first_file = file_names[0]
        ifr = sitk.ImageFileReader()
        ifr.SetFileName(first_file)
        ifr.LoadPrivateTagsOn()
        try:
            ifr.ReadImageInformation()
        except Exception:
            pass

        def tag(tag_id):
            return ifr.GetMetaData(tag_id) if ifr.HasMetaDataKey(tag_id) else ""

        series_instance_uid = tag("0020|000e")
        series_description = tag("0008|103e")
        body_part_examined = tag("0018|0015")
        protocol_name = tag("0018|1030")
        requested_procedure_description = tag("0032|1060")
        image_comments = tag("0020|4000")
        manufacturer = tag("0008|0070")
        manufacturers_model_name = tag("0008|1090")

        size = ",".join(map(str, image.GetSize()))
        spacing = ",".join(f"{s:g}" for s in image.GetSpacing())
        orientation = ",".join(f"{d:g}" for d in image.GetDirection())

        patient_id = os.path.basename(os.path.dirname(os.path.dirname(series_dir)))  # PC###
        rows.append({
            "patient_id": patient_id,
            "series_dir_name": series_name,
            "series_index": idx,
            "output_nifti_path": out_path,
            "series_instance_uid": series_instance_uid,
            "series_description": series_description,
            "size": size,
            "spacing": spacing,
            "orientation": orientation,
            "body_part_examined": body_part_examined,
            "protocol_name": protocol_name,
            "requested_procedure_description": requested_procedure_description,
            "image_comments": image_comments,
            "manufacturer": manufacturer,
            "manufacturers_model_name": manufacturers_model_name
        })
    return rows


def traverse_and_convert(in_dir, out_dir, max_workers):
    """
    Expect structure: in_dir/PC###/study/{series_name}
    Each {series_name} directory is processed independently.
    """
    all_rows = []
    pattern = re.compile(r"^PC\d{3}$")
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for entry in os.listdir(in_dir):
            if not pattern.match(entry):
                continue
            patient_dir = os.path.join(in_dir, entry)
            study_dir = os.path.join(patient_dir, "study")
            if not os.path.isdir(study_dir):
                continue
            patient_out = os.path.join(out_dir, entry)
            for series_name in os.listdir(study_dir):
                series_dir = os.path.join(study_dir, series_name)
                if not os.path.isdir(series_dir):
                    continue
                futures.append(executor.submit(convert_series_dir, series_dir, patient_out))
        for f in futures:
            res = f.result()
            if res:
                all_rows.extend(res)
    return all_rows


def write_csv(rows, csv_path):
    if not rows:
        print("No rows to write.")
        return
    # Sort primarily by patient_id
    rows = sorted(rows, key=lambda r: (r["patient_id"], r["series_dir_name"], r["series_index"]))
    fieldnames = [
        "patient_id",
        "series_dir_name",
        "series_index",
        "output_nifti_path",
        "series_instance_uid",
        "series_description",
        "size",
        "spacing",
        "orientation",
        "body_part_examined",
        "protocol_name",
        "requested_procedure_description",
        "image_comments",
        "manufacturer",
        "manufacturers_model_name"
    ]
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV written: {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert DICOM to NIfTI (in_dir/PC###/study/{series_name}) and index outputs in a CSV."
    )
    parser.add_argument("--in_dir", type=str, required=True, help="Input root directory (contains PC### folders).")
    parser.add_argument("--out_dir", type=str, required=True, help="Output root directory.")
    parser.add_argument("--workers", type=int, default=(os.cpu_count() or 1), help="Worker processes.")
    args = parser.parse_args()

    rows = traverse_and_convert(args.in_dir, args.out_dir, args.workers)
    csv_path = os.path.join(args.out_dir, "nifti_index.csv")
    write_csv(rows, csv_path)
