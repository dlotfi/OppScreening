import os
from typing import Sequence, Optional, Callable

import monai.transforms as mt
from monai.config import KeysCollection
from monai.utils import ensure_tuple

from utils import is_main_process


class DefaultInitTransformd(mt.Compose):
    def __init__(
            self,
            keys: KeysCollection,
            label_keys: KeysCollection | None = None,
            spacing: Sequence[float] | float | None = None,
            orientation: str | None = None,
            missing_keys_handler: Optional[Callable] = None,
            image_only: bool = True,
            resample_labels_to_match_images: bool = False,
            lazy: bool = False
    ):
        self.keys = ensure_tuple(keys)
        self.label_keys = ensure_tuple(label_keys)
        self.spacing = spacing
        self.orientation = orientation
        self.missing_keys_handler = missing_keys_handler
        self.image_only = image_only
        self.resample_labels_to_match_images = resample_labels_to_match_images
        self.lazy = lazy
        self.image_keys = [k for k in self.keys if k not in self.label_keys]
        if self.resample_labels_to_match_images and len(self.image_keys) > 1:
            print("Warning: resample_labels_to_match_images is set to True, but there are multiple image keys. "
                  "The first image key will be used as the reference for resampling labels.")
        super().__init__(self.get_transforms())

    def get_transforms(self):
        interpolation_mode = 'bilinear' if self.resample_labels_to_match_images else \
            [('bilinear', 'nearest')[k in self.label_keys] for k in self.keys]
        # If resample_labels_to_match_images is True, skip adjusting the orientation and spacing of labels
        # and resample labels directly to match the first image (after adjusting images orientation and spacing).
        # The final result is not exactly the same, but it's a reasonably close.
        # Note that ResampleToMatch applies an affine transformation that matches origin of the labels to
        # the image as well as their orientation and spacing.
        return [
            SafeLoadImaged(
                keys=self.keys, missing_keys_handler=self.missing_keys_handler, image_only=self.image_only),
            mt.EnsureChannelFirstd(keys=self.keys),
            mt.Orientationd(
                keys=self.image_keys if self.resample_labels_to_match_images else self.keys,
                axcodes=self.orientation, lazy=self.lazy
            ) if self.orientation is not None else None,
            mt.Spacingd(
                keys=self.image_keys if self.resample_labels_to_match_images else self.keys,
                pixdim=self.spacing, mode=interpolation_mode, lazy=self.lazy
            ) if self.spacing is not None else None,
            mt.ResampleToMatchd(
                keys=self.label_keys,
                key_dst=self.image_keys[0],
                mode='nearest',
                lazy=self.lazy
            ) if self.resample_labels_to_match_images else mt.Identityd(keys=self.keys),
            mt.ScaleIntensityd(keys=self.image_keys),
        ]


class DefaultFinalTransformd(mt.Compose):
    def __init__(self, keys: KeysCollection):
        self.keys = ensure_tuple(keys)
        super().__init__(self.get_transforms())

    def get_transforms(self):
        return [
            mt.EnsureTyped(keys=self.keys),
            mt.ToTensord(keys=self.keys),
        ]


class RandomPatchTransformd(mt.Compose):
    def __init__(self,
                 keys: KeysCollection,
                 patch_size: Sequence[int] | int,
                 image_key: str = None,
                 mask_key: str = None,
                 fg_indices_key: str = None,
                 bg_indices_key: str = None,
                 pos_ratio: float = 0.5,
                 patch_per_sample: int = 1):
        if mask_key is None:
            assert fg_indices_key is not None and bg_indices_key is not None, \
                "fg_indices_key and bg_indices_key must be provided when mask_key is None"
        self.keys = ensure_tuple(keys)
        self.image_key = image_key
        self.mask_key = mask_key
        self.fg_indices_key = fg_indices_key
        self.bg_indices_key = bg_indices_key
        self.patch_size = patch_size
        self.patch_per_sample = patch_per_sample
        assert 0 <= pos_ratio <= 1, "pos_ratio must be in [0, 1]"
        self.pos_ratio = pos_ratio
        self.neg_ratio = 1 - pos_ratio
        super().__init__(self.get_transforms())

    def get_transforms(self):
        return [
            mt.RandCropByPosNegLabeld(
                keys=self.keys,
                label_key=self.mask_key,
                spatial_size=self.patch_size,
                fg_indices_key=self.fg_indices_key,
                bg_indices_key=self.bg_indices_key,
                pos=self.pos_ratio,
                neg=self.neg_ratio,
                num_samples=self.patch_per_sample,
                allow_smaller=False,
                image_key=self.image_key
            ),
        ]


class SaveTransformd(mt.Compose):
    def __init__(self,
                 keys: KeysCollection,
                 output_dir: str):
        self.keys = ensure_tuple(keys)
        self.output_dir = output_dir
        if is_main_process():
            os.makedirs(self.output_dir, exist_ok=True)
        super().__init__(self.get_transforms())

    def get_transforms(self):
        return [
            mt.SaveImaged(keys=self.keys,
                          output_dir=self.output_dir,
                          output_ext=".nii.gz",
                          allow_missing_keys=True),
        ]


class SafeLoadImaged(mt.LoadImaged):
    """
    A safer version of MONAI's LoadImaged transform that:
    - Identifies keys in the input dictionary that have `None` values.
    - Removes missing keys before calling the parent `LoadImaged` to prevent errors.
    - Optionally calls a handler to process missing keys.
    """

    def __init__(
        self,
        keys: KeysCollection,
        missing_keys_handler: Optional[Callable] = None,
        **kwargs
    ):
        """
        Args:
            keys: Keys to load from the input dictionary.
            handle_missing_keys: A callable that processes missing keys.
                                 It receives (loaded_dict, missing_keys).
            kwargs: Additional arguments passed to LoadImaged.
        """
        if "allow_missing_keys" in kwargs:
            kwargs.pop("allow_missing_keys")
        super().__init__(keys, allow_missing_keys=True, **kwargs)
        self.missing_keys_handler = missing_keys_handler

    def __call__(self, data, *args, **kwargs):
        """
        Load images safely, handling missing keys before calling `LoadImaged`.
        """
        d = dict(data)

        # Identify missing keys (those explicitly set to None)
        missing_keys = [key for key in self.keys if key in d and d[key] is None]

        # Remove missing keys to prevent `LoadImaged` from raising an error
        filtered_data = {k: v for k, v in d.items() if v is not None}

        # Call the parent `LoadImaged` with filtered data
        loaded_dict = super().__call__(filtered_data, *args, **kwargs)

        # Add missing keys back to the loaded dictionary
        for key in missing_keys:
            loaded_dict[key] = None

        # Call the handler if provided
        if self.missing_keys_handler and missing_keys:
            self.missing_keys_handler(loaded_dict, missing_keys)

        return loaded_dict
