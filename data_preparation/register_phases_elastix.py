import SimpleITK as sitk
import os
import argparse
import numpy as np

def get_physical_bounding_box(image):
    """
    Calculates the physical bounding box of an image.
    Returns a tuple of two points (min_coords, max_coords).
    """
    size = image.GetSize()
    corners_indices = [
        (0, 0, 0),
        (size[0] - 1, 0, 0),
        (0, size[1] - 1, 0),
        (0, 0, size[2] - 1),
        (size[0] - 1, size[1] - 1, 0),
        (size[0] - 1, 0, size[2] - 1),
        (0, size[1] - 1, size[2] - 1),
        (size[0] - 1, size[1] - 1, size[2] - 1),
    ]
    corners_physical = [image.TransformIndexToPhysicalPoint(idx) for idx in corners_indices]
    corners_physical = np.array(corners_physical)
    min_coords = corners_physical.min(axis=0)
    max_coords = corners_physical.max(axis=0)
    return min_coords, max_coords

def crop_image_to_physical_space(image, common_min, common_max):
    """Crops an image to a given physical space bounding box."""
    start_idx = image.TransformPhysicalPointToIndex(common_min)
    end_idx = image.TransformPhysicalPointToIndex(common_max)
    start_idx = [int(round(i)) for i in start_idx]
    end_idx = [int(round(i)) for i in end_idx]

    # Ensure indices are ordered correctly and within image bounds
    start_idx = [min(s, e) for s, e in zip(start_idx, end_idx)]
    end_idx = [max(s, e) for s, e in zip(start_idx, end_idx)]

    size = [e - s + 1 for s, e in zip(start_idx, end_idx)]

    # Clamp indices to be within the image size
    image_size = image.GetSize()
    start_idx = [max(0, s) for s in start_idx]
    size = [min(sz, im_sz - st) for sz, im_sz, st in zip(size, image_size, start_idx)]

    return sitk.RegionOfInterest(image, size, start_idx)

def deformable_registration(fixed_image, moving_image, moving_image_name, fixed_image_name, error_log_path, initial_transform=None):
    """
    Perform deformable registration using SimpleElastix.
    This function uses a combination of an affine transform followed by a b-spline transform.
    This is a common and robust approach for deformable registration.
    """
    elastixImageFilter = sitk.ElastixImageFilter()
    elastixImageFilter.SetFixedImage(fixed_image)
    elastixImageFilter.SetMovingImage(moving_image)

    # Use a sequence of transformations: first affine, then a deformable b-spline
    parameterMapVector = sitk.VectorOfParameterMap()
    # The affine transform provides a good global alignment
    parameterMapVector.append(sitk.GetDefaultParameterMap("affine"))
    # The b-spline transform performs the local, non-rigid deformation
    parameterMapVector.append(sitk.GetDefaultParameterMap("bspline"))
    elastixImageFilter.SetParameterMap(parameterMapVector)

    if initial_transform:
        elastixImageFilter.SetInitialTransform(initial_transform)

    try:
        elastixImageFilter.Execute()
    except Exception as e:
        error_message = f"Failed to register {moving_image_name} to {fixed_image_name}. Error: {e}\n"
        print(error_message)
        with open(error_log_path, 'a') as log_file:
            log_file.write(error_message)
        return None, None

    result_image = elastixImageFilter.GetResultImage()
    transform_parameter_map = elastixImageFilter.GetTransformParameterMap()

    return result_image, transform_parameter_map

def main():
    parser = argparse.ArgumentParser(description='Register multi-phase CT images to the Non-contrast phase using Elastix.')
    parser.add_argument('--cts_dir', type=str, required=True, help='Directory containing the CT scans.')
    parser.add_argument('--rois_dir', type=str, required=True, help='Directory containing the ROI annotations.')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save the registered images and ROIs.')
    args = parser.parse_args()

    output_cts_dir = os.path.join(args.output_dir, 'CTs')
    output_rois_dir = os.path.join(args.output_dir, 'ROIs')
    os.makedirs(output_cts_dir, exist_ok=True)
    os.makedirs(output_rois_dir, exist_ok=True)
    error_log_path = os.path.join(args.output_dir, 'registration_errors.log')
    cropping_log_path = os.path.join(args.output_dir, 'cropping_details.log')

    examinations = {}
    for f in os.listdir(args.cts_dir):
        if f.endswith('.nii.gz'):
            base_name = f.replace('.nii.gz', '')
            if base_name.endswith(('A', 'P', 'D')):
                exam_no = base_name[:-1]
                phase_postfix = base_name[-1]
            else:
                exam_no = base_name
                phase_postfix = ''

            if exam_no not in examinations:
                examinations[exam_no] = {}
            examinations[exam_no][phase_postfix] = f

    for exam_no, phases in examinations.items():
        if '' not in phases:
            print(f"Non-contrast phase not found for examination {exam_no}. Skipping.")
            continue

        # Load all images for the current examination
        images_in_exam = {}
        for phase_postfix, image_name in phases.items():
            image_path = os.path.join(args.cts_dir, image_name)
            images_in_exam[phase_postfix] = sitk.ReadImage(image_path, sitk.sitkFloat32)

        # Calculate and store physical bounding boxes for all images once
        image_bounding_boxes = {}
        for phase_postfix, img in images_in_exam.items():
            image_bounding_boxes[phases[phase_postfix]] = get_physical_bounding_box(img)

        # Find the common physical space for all images in the examination
        all_mins = np.array([bbox[0] for bbox in image_bounding_boxes.values()])
        all_maxs = np.array([bbox[1] for bbox in image_bounding_boxes.values()])

        common_min = all_mins.max(axis=0)
        common_max = all_maxs.min(axis=0)

        if np.any(common_min >= common_max):
            error_message = f"Skipping examination {exam_no} due to no common overlapping region among all phases.\n"
            print(error_message)
            with open(error_log_path, 'a') as log_file:
                log_file.write(error_message)
            continue

        # Determine if any image needs cropping to decide if we should log this examination.
        needs_cropping_in_exam = False
        for bbox in image_bounding_boxes.values():
            if not (np.allclose(bbox[0], common_min) and np.allclose(bbox[1], common_max)):
                needs_cropping_in_exam = True
                break

        if needs_cropping_in_exam:
            with open(cropping_log_path, 'a') as log_file:
                log_file.write(f"--- Examination: {exam_no} ---\n")
                log_file.write(f"Common physical space min: {common_min}, max: {common_max}\n")

        # Crop all images to the common space
        cropped_images = {}
        for phase_postfix, img in images_in_exam.items():
            image_name = phases[phase_postfix]
            original_bbox_min, original_bbox_max = image_bounding_boxes[image_name]
            needs_cropping = not (np.allclose(original_bbox_min, common_min) and np.allclose(original_bbox_max, common_max))

            if needs_cropping and needs_cropping_in_exam:
                with open(cropping_log_path, 'a') as log_file:
                    log_file.write(f"Image: {image_name}\n")
                    original_size = img.GetSize()
                    original_origin = img.GetOrigin()
                    log_file.write(f"  Original - Size: {original_size}, Origin: {original_origin}\n")
                    log_file.write(f"  Original - BBox: min={original_bbox_min}, max={original_bbox_max}\n")

            cropped_img = crop_image_to_physical_space(img, common_min, common_max)
            cropped_images[phase_postfix] = cropped_img

            if needs_cropping and needs_cropping_in_exam:
                with open(cropping_log_path, 'a') as log_file:
                    cropped_size = cropped_img.GetSize()
                    cropped_origin = cropped_img.GetOrigin()
                    log_file.write(f"  Cropped  - Size: {cropped_size}, Origin: {cropped_origin}\n")


        fixed_image_name = phases['']
        cropped_fixed_image = cropped_images['']

        # Save the cropped fixed image
        output_fixed_image_name = f'{exam_no}.nii.gz'
        output_fixed_image_path = os.path.join(output_cts_dir, output_fixed_image_name)
        sitk.WriteImage(cropped_fixed_image, output_fixed_image_path)

        # Crop and save the fixed ROI if it exists
        fixed_roi_name = f'{exam_no}.nii.gz'
        fixed_roi_path = os.path.join(args.rois_dir, fixed_roi_name)
        if os.path.exists(fixed_roi_path):
            fixed_roi = sitk.ReadImage(fixed_roi_path, sitk.sitkInt8)
            original_bbox_min, original_bbox_max = get_physical_bounding_box(fixed_roi)
            needs_cropping = not (np.allclose(original_bbox_min, common_min) and np.allclose(original_bbox_max, common_max))

            if needs_cropping and needs_cropping_in_exam:
                with open(cropping_log_path, 'a') as log_file:
                    log_file.write(f"Image: {fixed_roi_name} (ROI)\n")
                    original_size = fixed_roi.GetSize()
                    original_origin = fixed_roi.GetOrigin()
                    log_file.write(f"  Original - Size: {original_size}, Origin: {original_origin}\n")
                    log_file.write(f"  Original - BBox: min={original_bbox_min}, max={original_bbox_max}\n")

            cropped_fixed_roi = crop_image_to_physical_space(fixed_roi, common_min, common_max)

            if needs_cropping and needs_cropping_in_exam:
                with open(cropping_log_path, 'a') as log_file:
                    cropped_size = cropped_fixed_roi.GetSize()
                    cropped_origin = cropped_fixed_roi.GetOrigin()
                    log_file.write(f"  Cropped  - Size: {cropped_size}, Origin: {cropped_origin}\n")

            output_fixed_roi_path = os.path.join(output_rois_dir, fixed_roi_name)
            sitk.WriteImage(cropped_fixed_roi, output_fixed_roi_path)

        for phase_postfix, moving_image_name in phases.items():
            if phase_postfix == '':
                continue

            output_image_name = f'{exam_no}{phase_postfix}.nii.gz'
            output_image_path = os.path.join(output_cts_dir, output_image_name)
            if os.path.exists(output_image_path):
                print(f"Skipping already registered file: {output_image_name}")
                continue

            print(f"Registering {moving_image_name} to {phases['']}...")
            cropped_moving_image = cropped_images[phase_postfix]

            registered_image, transform_map = deformable_registration(
                cropped_fixed_image, cropped_moving_image, moving_image_name, fixed_image_name, error_log_path)

            if registered_image is None:
                continue

            sitk.WriteImage(registered_image, output_image_path)

            moving_roi_name = f'{exam_no}{phase_postfix}.nii.gz'
            moving_roi_path = os.path.join(args.rois_dir, moving_roi_name)

            if os.path.exists(moving_roi_path):
                moving_roi = sitk.ReadImage(moving_roi_path, sitk.sitkInt8)
                original_bbox_min, original_bbox_max = get_physical_bounding_box(moving_roi)
                needs_cropping = not (np.allclose(original_bbox_min, common_min) and np.allclose(original_bbox_max, common_max))

                if needs_cropping and needs_cropping_in_exam:
                    with open(cropping_log_path, 'a') as log_file:
                        log_file.write(f"Image: {moving_roi_name} (ROI)\n")
                        original_size = moving_roi.GetSize()
                        original_origin = moving_roi.GetOrigin()
                        log_file.write(f"  Original - Size: {original_size}, Origin: {original_origin}\n")
                        log_file.write(f"  Original - BBox: min={original_bbox_min}, max={original_bbox_max}\n")

                # We need to crop the ROI with the same parameters as its corresponding moving image
                cropped_moving_roi = crop_image_to_physical_space(moving_roi, common_min, common_max)

                if needs_cropping and needs_cropping_in_exam:
                    with open(cropping_log_path, 'a') as log_file:
                        cropped_size = cropped_moving_roi.GetSize()
                        cropped_origin = cropped_moving_roi.GetOrigin()
                        log_file.write(f"  Cropped  - Size: {cropped_size}, Origin: {cropped_origin}\n")

                transformixImageFilter = sitk.TransformixImageFilter()
                transformixImageFilter.SetTransformParameterMap(transform_map)
                transformixImageFilter.SetMovingImage(cropped_moving_roi)
                transformixImageFilter.Execute()

                transformed_roi = transformixImageFilter.GetResultImage()
                output_roi_name = f'{exam_no}{phase_postfix}.nii.gz'
                sitk.WriteImage(transformed_roi, os.path.join(output_rois_dir, output_roi_name))

if __name__ == '__main__':
    main()
