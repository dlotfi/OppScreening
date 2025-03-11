import os
import warnings
from abc import abstractmethod
from typing import Sequence, Optional, Callable

import monai.transforms as mt
from monai.config import KeysCollection
from monai.transforms.compose import execute_compose
from monai.utils import ensure_tuple

from utils import is_main_process


class TransformsBundle(mt.MapTransform):
    def __init__(self, keys: KeysCollection, log_stats: bool | str = False):
        super().__init__(keys)
        self._transforms = None
        self.log_stats = log_stats

    @property
    def transforms(self):
        if self._transforms is None:
            self._transforms = [t for t in self.get_transforms() if t is not None]
        return self._transforms

    def __call__(self, data, threading=False):
        result = execute_compose(
            data=data,
            transforms=self.transforms,
            threading=threading,
            log_stats=self.log_stats
        )
        return result

    @abstractmethod
    def get_transforms(self):
        raise NotImplementedError


class LazyTransformsBundle(TransformsBundle, mt.LazyTransform):
    def __init__(self, keys: KeysCollection, log_stats: bool | str = False, lazy: bool | None = False):
        TransformsBundle.__init__(self, keys, log_stats)
        mt.LazyTransform.__init__(self, lazy)

    def __call__(self, data, threading=False, lazy: bool | None = None):
        lazy_ = self.lazy if lazy is None else lazy
        result = execute_compose(
            data=data,
            transforms=self.transforms,
            threading=threading,
            log_stats=self.log_stats,
            lazy=lazy_
        )
        return result

    @abstractmethod
    def get_transforms(self):
        raise NotImplementedError


class DefaultInitTransformsd(LazyTransformsBundle):
    def __init__(
            self,
            keys: KeysCollection,
            label_keys: KeysCollection | None = None,
            spacing: Sequence[float] | float | None = None,
            orientation: str | None = None,
            missing_keys_handler: Optional[Callable] = None,
            image_only: bool = True,
            resample_labels_to_match_images: bool = False,
            lazy: bool = True,
            log_stats: bool | str = False,
    ):
        super().__init__(keys, log_stats, lazy)
        self.label_keys = ensure_tuple(label_keys)
        self.spacing = spacing
        self.orientation = orientation
        self.missing_keys_handler = missing_keys_handler
        self.image_only = image_only
        self.resample_labels_to_match_images = resample_labels_to_match_images
        self.image_keys = [k for k in self.keys if k not in self.label_keys]
        if self.resample_labels_to_match_images and len(self.image_keys) > 1:
            warnings.warn(
                "resample_labels_to_match_images is set to True, but there are multiple image keys. "
                "The first image key will be used as the reference for resampling labels.")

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
                axcodes=self.orientation
            ) if self.orientation is not None else None,
            mt.Spacingd(
                keys=self.image_keys if self.resample_labels_to_match_images else self.keys,
                pixdim=self.spacing, mode=interpolation_mode
            ) if self.spacing is not None else None,
            mt.ResampleToMatchd(
                keys=self.label_keys, key_dst=self.image_keys[0], mode='nearest'
            ) if self.resample_labels_to_match_images else None,
            mt.ScaleIntensityd(keys=self.image_keys),
        ]


class DefaultFinalTransformsd(TransformsBundle):
    def __init__(self, keys: KeysCollection, cleanup_keys: bool = False):
        super().__init__(keys)
        self.cleanup_keys = cleanup_keys

    def get_transforms(self):
        return [
            mt.SelectItemsd(keys=self.keys) if self.cleanup_keys else None,
            mt.EnsureTyped(keys=self.keys) if self.cleanup_keys else EnsureTypeAll(),
            mt.ToTensord(keys=self.keys),
        ]


class RandomPatchd(mt.RandCropByPosNegLabeld):
    def __init__(self,
                 keys: KeysCollection,
                 patch_size: Sequence[int] | int,
                 patch_per_sample: int,
                 patch_fg_num: int,
                 image_key: str = None,
                 mask_key: str = None,
                 fg_indices_key: str = None,
                 bg_indices_key: str = None):
        if mask_key is None:
            assert fg_indices_key is not None and bg_indices_key is not None, \
                "fg_indices_key and bg_indices_key must be provided when mask_key is None"
        assert 0 <= patch_fg_num <= patch_per_sample, "patch_fg_num must be in [0, patch_per_sample]"
        super().__init__(
            keys=keys,
            label_key=mask_key,
            spatial_size=patch_size,
            fg_indices_key=fg_indices_key,
            bg_indices_key=bg_indices_key,
            pos=patch_fg_num,
            neg=patch_per_sample - patch_fg_num,
            num_samples=patch_per_sample,
            allow_smaller=False,
            image_key=image_key
        )


class SafeSaveImaged(mt.SaveImaged):
    def __init__(self,
                 keys: KeysCollection,
                 output_dir: str):
        if is_main_process():
            os.makedirs(output_dir, exist_ok=True)
        super().__init__(
            keys=keys,
            output_dir=output_dir,
            output_ext=".nii.gz",
            allow_missing_keys=True
        )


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


class EnsureTypeAll(mt.Transform):
    backend = mt.EnsureType.backend

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.converter = mt.EnsureType(*args, **kwargs)

    def __call__(self, data):
        d = dict(data)
        for key in d.keys():
            d[key] = self.converter(d[key])
        return d
