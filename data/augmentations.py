import monai.transforms as mt
from monai.config import KeysCollection
from monai.utils import ensure_tuple, GridSampleMode


class Augmentationsd(mt.Compose):
    """
    Compose of augmentations.

    Args:
        keys: KeysCollection for spatial transforms (image + label keys).
        image_keys: KeysCollection for intensity transforms (image keys only).
    """

    def __init__(
            self,
            keys: KeysCollection,
            image_keys: KeysCollection = 'image'
    ):
        # Set interpolation mode for all keys in image_keys to "bilinear" and for all other keys to "nearest"
        image_keys = ensure_tuple(image_keys)
        keys = ensure_tuple(keys)
        interpolation_mode = [
            GridSampleMode.BILINEAR if key in image_keys else GridSampleMode.NEAREST
            for key in keys
        ]
        transforms = [
            # Spatial Augmentations
            mt.RandAffined(
                keys=keys,
                rotate_range=(0.1, 0.1, 0.1),  # rotate each axis ±0.1 radians
                scale_range=(0.1, 0.1, 0.1),  # scale factor in [0.9, 1.1]
                shear_range=(0.1, 0.1, 0.1),  # shear each axis ±0.1 radians
                mode=interpolation_mode,
                padding_mode="border",
                prob=0.5,  # single probability for all affine transformations
            ),
            # mt.RandGridDistortiond(keys=keys, mode=interpolation_mode, distort_limit=0.02, prob=0.5),
            mt.RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
            mt.RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
            mt.RandFlipd(keys=keys, prob=0.5, spatial_axis=2),
            # Intensity Augmentations
            mt.RandAdjustContrastd(keys=image_keys, gamma=(0.7, 1.5), prob=0.5),
            mt.RandShiftIntensityd(keys=image_keys, offsets=0.05, prob=0.5),
            # mt.RandHistogramShiftd(keys=image_keys, num_control_points=(3, 5), prob=0.5),
            mt.RandGaussianNoised(keys=image_keys, mean=0, std=0.01, prob=0.5),
            mt.RandGaussianSmoothd(keys=image_keys, sigma_x=(0, 0.5), sigma_y=(0, 0.5), sigma_z=(0, 0.5), prob=0.2),
        ]
        super().__init__(transforms)
