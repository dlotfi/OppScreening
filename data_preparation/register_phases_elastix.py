import SimpleITK as sitk
import os
import argparse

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

        fixed_image_name = phases['']
        fixed_image_path = os.path.join(args.cts_dir, fixed_image_name)
        fixed_image = sitk.ReadImage(fixed_image_path, sitk.sitkFloat32)

        for phase_postfix, moving_image_name in phases.items():
            if phase_postfix == '':
                continue

            output_image_name = f'{exam_no}{phase_postfix}.nii.gz'
            output_image_path = os.path.join(output_cts_dir, output_image_name)
            if os.path.exists(output_image_path):
                print(f"Skipping already registered file: {output_image_name}")
                continue

            print(f"Registering {moving_image_name} to {phases['']}...")
            moving_image_path = os.path.join(args.cts_dir, moving_image_name)
            moving_image = sitk.ReadImage(moving_image_path, sitk.sitkFloat32)

            registered_image, transform_map = deformable_registration(
                fixed_image, moving_image, moving_image_name, fixed_image_name, error_log_path)

            if registered_image is None:
                continue

            sitk.WriteImage(registered_image, output_image_path)

            moving_roi_name = f'{exam_no}{phase_postfix}.nii.gz'
            moving_roi_path = os.path.join(args.rois_dir, moving_roi_name)

            if os.path.exists(moving_roi_path):
                moving_roi = sitk.ReadImage(moving_roi_path, sitk.sitkInt8)

                transformixImageFilter = sitk.TransformixImageFilter()
                transformixImageFilter.SetTransformParameterMap(transform_map)
                transformixImageFilter.SetMovingImage(moving_roi)
                transformixImageFilter.Execute()

                transformed_roi = transformixImageFilter.GetResultImage()
                output_roi_name = f'{exam_no}{phase_postfix}.nii.gz'
                sitk.WriteImage(transformed_roi, os.path.join(output_rois_dir, output_roi_name))

if __name__ == '__main__':
    main()
