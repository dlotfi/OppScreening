import os
import numpy as np
import SimpleITK as sitk
import nibabel as nib

# -------- Examination & ROI discovery --------
def enumerate_examinations(cts_dir):
    examinations = {}
    for f in os.listdir(cts_dir):
        if not f.endswith('.nii.gz'):
            continue
        base_name = f[:-7]
        if base_name.endswith(('A', 'P', 'D')):
            exam_no = base_name[:-1]
            phase_postfix = base_name[-1]
        else:
            exam_no = base_name
            phase_postfix = ''
        examinations.setdefault(exam_no, {})[phase_postfix] = f
    return examinations

def get_roi_items(rois_dir, exam_no, phase_postfix):
    name = f'{exam_no}{phase_postfix}'
    folder_path = os.path.join(rois_dir, name)
    file_path = folder_path + '.nii.gz'
    if os.path.isdir(folder_path):
        roi_files = sorted([f for f in os.listdir(folder_path) if f.endswith('.nii.gz')])
        return True, [(os.path.join(folder_path, f), f) for f in roi_files]
    if os.path.exists(file_path):
        return False, [(file_path, os.path.basename(file_path))]
    return False, []

# -------- SimpleITK (Elastix) utilities --------
def get_physical_bounding_box_sitk(image):
    size = image.GetSize()
    corners = [
        (0,0,0),
        (size[0]-1,0,0),
        (0,size[1]-1,0),
        (0,0,size[2]-1),
        (size[0]-1,size[1]-1,0),
        (size[0]-1,0,size[2]-1),
        (0,size[1]-1,size[2]-1),
        (size[0]-1,size[1]-1,size[2]-1),
    ]
    pts = np.array([image.TransformIndexToPhysicalPoint(c) for c in corners])
    return pts.min(axis=0), pts.max(axis=0)

def crop_image_to_physical_space_sitk(image, common_min, common_max):
    start_idx = image.TransformPhysicalPointToIndex(common_min)
    end_idx = image.TransformPhysicalPointToIndex(common_max)
    start_idx = [int(round(i)) for i in start_idx]
    end_idx = [int(round(i)) for i in end_idx]
    start_idx = [min(s,e) for s,e in zip(start_idx,end_idx)]
    end_idx = [max(s,e) for s,e in zip(start_idx,end_idx)]
    size = [e - s + 1 for s,e in zip(start_idx,end_idx)]
    im_size = image.GetSize()
    start_idx = [max(0,s) for s in start_idx]
    size = [min(sz, ims - st) for sz, ims, st in zip(size, im_size, start_idx)]
    return sitk.RegionOfInterest(image, size, start_idx)

# -------- Nibabel (DINO) utilities (LPS-aligned) --------
def _ras_to_lps(x):
    x = np.asarray(x).copy()
    x[...,0] *= -1
    x[...,1] *= -1
    return x

def _lps_box_to_ras_minmax(lps_min, lps_max):
    ras_min = np.array([-lps_max[0], -lps_max[1], lps_min[2]])
    ras_max = np.array([-lps_min[0], -lps_min[1], lps_max[2]])
    return ras_min, ras_max

def get_physical_bounding_box_nib(img):
    shape = img.shape
    aff = img.affine
    corners = np.array([
        [0,0,0,1],
        [shape[0]-1,0,0,1],
        [0,shape[1]-1,0,1],
        [0,0,shape[2]-1,1],
        [shape[0]-1,shape[1]-1,0,1],
        [shape[0]-1,0,shape[2]-1,1],
        [0,shape[1]-1,shape[2]-1,1],
        [shape[0]-1,shape[1]-1,shape[2]-1,1]
    ]).T
    ras = (aff @ corners)[:3].T
    lps = _ras_to_lps(ras)
    return lps.min(axis=0), lps.max(axis=0)

def crop_nifti_to_physical_space(img, common_min_lps, common_max_lps):
    aff = img.affine
    inv = np.linalg.inv(aff)
    ras_min, ras_max = _lps_box_to_ras_minmax(common_min_lps, common_max_lps)
    def phys_to_vox(p):
        return (inv @ np.append(p,1))[:3]
    s = np.round(phys_to_vox(ras_min)).astype(int)
    e = np.round(phys_to_vox(ras_max)).astype(int)
    start = np.minimum(s,e); end = np.maximum(s,e)
    shape = np.array(img.shape)
    start = np.clip(start,0,shape-1); end = np.clip(end,0,shape-1)
    slices = tuple(slice(a,b+1) for a,b in zip(start,end))
    data = img.get_fdata()[slices]
    origin_vox = np.append(start,1)
    new_aff = aff.copy()
    new_aff[:3,3] = (aff @ origin_vox)[:3]
    return nib.Nifti1Image(data, new_aff, img.header)

