import nibabel as nib
import numpy as np


def fix_lpi_to_lps(file_paths):
    for file_path in file_paths:
        img = nib.load(file_path)
        original_dtype = img.header.get_data_dtype()
        data = np.asanyarray(img.dataobj).astype(original_dtype)
        new_affine = img.affine.copy()

        # Flip only the vector part (columns 0..2) in the third row
        new_affine[2, 0:3] *= -1

        corrected_img = nib.Nifti1Image(data, new_affine, img.header, dtype=original_dtype)
        out_path = file_path.replace('.nii.gz', '_fixed.nii.gz')
        nib.save(corrected_img, out_path)
        print(f"Affine fixed for '{file_path}'. Output: '{out_path}'")


if __name__ == '__main__':
    list_of_files = [
        '/mnt/SSD/Data/Datasets/Abdominal_CT_Shenzhen_Hospital/CT1-90_nii/41-50/2081283.nii.gz',
        '/mnt/SSD/Data/Datasets/Abdominal_CT_Shenzhen_Hospital/CT1-90_nii/41-50/2081283A.nii.gz',
        '/mnt/SSD/Data/Datasets/Abdominal_CT_Shenzhen_Hospital/CT1-90_nii/41-50/2081283P.nii.gz',
        '/mnt/SSD/Data/Datasets/Abdominal_CT_Shenzhen_Hospital/CT1-90_nii/41-50/2081283D.nii.gz',
    ]
    fix_lpi_to_lps(list_of_files)
