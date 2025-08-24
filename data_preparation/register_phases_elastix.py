import SimpleITK as sitk
import os
import argparse
import numpy as np
import json
from registration_utils import (
    enumerate_examinations,
    get_physical_bounding_box_sitk,
    crop_image_to_physical_space_sitk,
)

def deformable_registration(fixed_image, moving_image, moving_image_name,
                            fixed_image_name, error_log_path, initial_transform=None):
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
    parser.add_argument('--cts_dir', type=str, required=True,
                        help='Directory containing the CT scans.')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save the registered images and data.')
    args = parser.parse_args()

    output_cts_dir = os.path.join(args.output_dir, 'CTs')
    os.makedirs(output_cts_dir, exist_ok=True)
    regdata_root = os.path.join(args.output_dir, 'RegistrationData')
    os.makedirs(regdata_root, exist_ok=True)

    error_log_path = os.path.join(args.output_dir, 'registration_errors.log')
    cropping_log_path = os.path.join(args.output_dir, 'cropping_details.log')

    examinations = enumerate_examinations(args.cts_dir)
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
            image_bounding_boxes[phases[phase_postfix]] = get_physical_bounding_box_sitk(img)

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

        # create exam registration data dir & save common box
        exam_reg_dir = os.path.join(regdata_root, exam_no)
        os.makedirs(exam_reg_dir, exist_ok=True)
        reg_json_path = os.path.join(exam_reg_dir, 'registration.json')
        with open(reg_json_path, 'w') as f:
            json.dump({'exam_no': exam_no,
                       'common_min': common_min.tolist(),
                       'common_max': common_max.tolist()}, f, indent=2)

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
            needs_cropping = not (np.allclose(original_bbox_min, common_min) and
                                  np.allclose(original_bbox_max, common_max))

            if needs_cropping and needs_cropping_in_exam:
                with open(cropping_log_path, 'a') as log_file:
                    log_file.write(f"Image: {image_name}\n")
                    original_size = img.GetSize()
                    original_origin = img.GetOrigin()
                    log_file.write(f"  Original - Size: {original_size}, Origin: {original_origin}\n")
                    log_file.write(f"  Original - BBox: min={original_bbox_min}, max={original_bbox_max}\n")

            cropped_img = crop_image_to_physical_space_sitk(img, common_min, common_max)
            cropped_images[phase_postfix] = cropped_img

            if needs_cropping and needs_cropping_in_exam:
                with open(cropping_log_path, 'a') as log_file:
                    cropped_size = cropped_img.GetSize()
                    cropped_origin = cropped_img.GetOrigin()
                    log_file.write(f"  Cropped  - Size: {cropped_size}, Origin: {cropped_origin}\n")


        fixed_image_name = phases['']
        cropped_fixed_image = cropped_images['']
        output_fixed_image_name = f'{exam_no}.nii.gz'
        sitk.WriteImage(cropped_fixed_image, os.path.join(output_cts_dir, output_fixed_image_name))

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

            # persist elastix parameter maps for later ROI warping
            if transform_map:
                for i, pm in enumerate(transform_map):
                    pm_path = os.path.join(exam_reg_dir, f'{exam_no}{phase_postfix}_Transform_{i}.txt')
                    sitk.WriteParameterFile(pm, pm_path)
if __name__ == '__main__':
    main()
