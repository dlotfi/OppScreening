from typing import Union, Sequence

import torch
import monai.transforms as mt
from monai.config import KeysCollection, SequenceStr
from monai.utils import ensure_tuple, GridSampleMode

from utils import get_filename_from_meta


class MultiLabelToBinaryMaskd(mt.Ensembled):
    def __init__(
            self,
            keys: KeysCollection,
            name: str,
            valid_labels_key: str,
            ensemble_method: str
    ):
        """
        A MONAI transform to ensemble multiple binary masks into a single binary mask.

        Args:
            keys: the keys to be ensembled.
            name: the key to store the ensembled mask.
            valid_labels_key: the key containing the valid labels.
            ensemble_method: how to ensemble the masks. One of "majority-voting", "union", "intersection", "average".
        """
        ensemble_keys = (valid_labels_key,) + ensure_tuple(keys)
        super().__init__(ensemble_keys, output_key=name, ensemble=self._ensemble)
        self.valid_labels_key = valid_labels_key
        if ensemble_method not in ["majority-voting", "union", "intersection", "average"]:
            raise ValueError(f"Invalid ensemble_method: {ensemble_method}")
        self.ensemble_method = ensemble_method

    def _ensemble(self, data):
        valid_labels = data[0]
        masks = data[1:]
        if not any(valid_labels):
            return torch.zeros_like(masks[0])  # Shape: (1, H, W, D)
        valid_masks = [t for t, v in zip(masks, valid_labels) if v]
        valid_masks = torch.cat(valid_masks, dim=0)
        sum_mask = valid_masks.sum(dim=0, keepdim=True)
        num_valid_labels = sum(valid_labels)
        if self.ensemble_method == "average":
            # Create a soft mask, the values can be roughly interpreted as the probability of the pixel being foreground
            ensembled_mask = sum_mask / num_valid_labels
        elif self.ensemble_method == "majority-voting":
            ensembled_mask = (sum_mask > num_valid_labels / 2).to(torch.uint8)
        elif self.ensemble_method == "union":
            ensembled_mask = (sum_mask > 0).to(torch.uint8)
        elif self.ensemble_method == "intersection":
            ensembled_mask = (sum_mask == num_valid_labels).to(torch.uint8)
        return ensembled_mask  # Shape: (1, H, W, D)


class MultiplyMaskByCatd(mt.MapTransform):
    """
    Multiplies the mask by the category.
    It is a MapTransform that modifies `mask_key` based on `category_key`.
    """

    def __init__(self, mask_key: str, category_key: str):
        """
        Args:
            mask_key: The key for the mask in the data dictionary.
            category_key: The key for the category in the data dictionary.
        """
        super().__init__([mask_key])
        self.mask_key = mask_key
        self.category_key = category_key

    def __call__(self, data):
        d = dict(data)
        d[self.mask_key] = d[self.mask_key] * d[self.category_key]
        return d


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


class LogImageShaped(mt.DataStatsd):
    """
    A customized DataStatsd transform to simplify logging image shape for debugging.

    Args:
        name: Logger name to use.
        keys: KeysCollection of the data to be logged.
        include_filename: Whether to include the filename in the log.
        prefix: A prefix string to be printed with the statistics.
        enabled: If False, this transform is a no-op.
    """
    def __init__(
        self,
        name: str,
        keys: KeysCollection = 'image',
        include_filename: bool = False,
        prefix: Union[Sequence[str], str] = "Data",
        enabled: bool = True,
    ):
        self.enabled = enabled
        if not self.enabled:
            return
        super().__init__(
            keys=keys,
            name=name,
            prefix=prefix,
            data_type=False,
            data_shape=True,
            value_range=False,
            data_value=False,
            additional_info=self._get_filename_from_data if include_filename else None,
        )

    @staticmethod
    def _get_filename_from_data(data_item):
        if hasattr(data_item, 'meta') and data_item.meta:
            return get_filename_from_meta(data_item.meta)
        return "Unknown Filename"

    def __call__(self, data):
        if not self.enabled:
            return data
        return super().__call__(data)
