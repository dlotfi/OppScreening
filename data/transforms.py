import os
import warnings
from abc import abstractmethod
from typing import Sequence, Optional, Callable

import monai.transforms as mt
from monai.config import KeysCollection
from monai.data import MetaTensor
from monai.transforms.compose import execute_compose
from monai.utils import ensure_tuple, ImageMetaKey, ensure_tuple_rep, PostFix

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


class DefaultInitTransformsd(TransformsBundle):
    def __init__(
            self,
            keys: KeysCollection,
            label_keys: KeysCollection,
            spacing: Sequence[float] | float | None = None,
            orientation: str | None = None,
            missing_keys_handler: Optional[Callable] = None,
            image_only: bool = True,
            resample_labels_to_match_images: bool = False,
            intensity_range: Sequence[float] | None = None,
            zscore_normalize: bool = False,
            log_stats: bool | str = False,
    ):
        super().__init__(keys, log_stats)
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
        assert intensity_range is None or len(intensity_range) == 2, \
            "intensity_range must be a sequence of two elements"
        self.intensity_range = intensity_range
        self.zscore_normalize = zscore_normalize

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
            mt.ScaleIntensityRanged(
                keys=self.image_keys, a_min=self.intensity_range[0], a_max=self.intensity_range[1],
                b_min=0.0, b_max=1.0, clip=True
            ) if self.intensity_range is not None else mt.ScaleIntensityd(keys=self.image_keys),
            mt.NormalizeIntensityd(
                keys=self.image_keys, nonzero=True, channel_wise=True
            ) if self.zscore_normalize else None,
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


class SafeSaveImaged(TransformsBundle):
    """
    A MONAI transform to save images to disk.

    Args:
        keys: Keys to save from the input dictionary.
        output_dir: Directory to save the images.
        suffix: Optional callable function to add a suffix to the filename.
    """
    def __init__(self, keys: KeysCollection, output_dir: str, suffix: Optional[Callable] = None):
        super().__init__(keys)
        self.output_dir = output_dir
        self.suffix = suffix
        if is_main_process():
            os.makedirs(self.output_dir, exist_ok=True)

    def get_transforms(self):
        return [
            AddSuffixToFileName(keys=self.keys, suffix=self.suffix) if self.suffix else None,
            mt.SaveImaged(
                keys=self.keys,
                output_dir=self.output_dir,
                output_ext=".nii.gz",
                allow_missing_keys=True
            )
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


class RenameItemsd(mt.MapTransform):
    def __init__(self, mappings, allow_missing_keys=True):
        """
        A MONAI transform to rename dictionary keys.

        Args:
            mappings (dict): Mapping of old keys to new keys.
            allow_missing_keys (bool): Whether to ignore keys that are not found.
        """
        super().__init__(keys=mappings.keys(), allow_missing_keys=allow_missing_keys)
        self.mappings = mappings

    def __call__(self, data):
        new_data = {}
        for key, value in data.items():
            new_key = self.mappings.get(key, key)  # Rename if in dictionary
            new_data[new_key] = value
        return new_data


class AddSuffixToFileName(mt.MapTransform):
    """
    Add suffix to the filename in the metadata.
    """
    def __init__(
            self,
            keys: KeysCollection,
            meta_keys: KeysCollection | None = None,
            meta_key_postfix: str = PostFix.meta(),
            suffix: Optional[Callable] = None
    ):
        super().__init__(keys)
        self.meta_keys = ensure_tuple_rep(meta_keys, len(self.keys))
        self.meta_key_postfix = ensure_tuple_rep(meta_key_postfix, len(self.keys))
        self.suffix = suffix

    @staticmethod
    def _add_suffix_to_file_name(filepath, suffix):
        if not suffix:
            return filepath
        dirpath = os.path.dirname(filepath)
        basename = os.path.basename(filepath)
        ext_idx = basename.find(".")
        return os.path.join(
            dirpath, f"{basename[:ext_idx]}{suffix}{basename[ext_idx:]}" if ext_idx != -1 else f"{basename}{suffix}")

    def __call__(self, data):
        d = dict(data)  # Make a copy of the input data dictionary.
        for key, meta_key, meta_key_postfix in self.key_iterator(d, self.meta_keys, self.meta_key_postfix):
            suffix = self.suffix(data, key) if self.suffix is not None else None
            if isinstance(d[key], MetaTensor):
                d[key].meta[ImageMetaKey.FILENAME_OR_OBJ] = self._add_suffix_to_file_name(
                    d[key].meta[ImageMetaKey.FILENAME_OR_OBJ], suffix)
            if meta_key is None and meta_key_postfix is not None:
                meta_key = f"{key}_{meta_key_postfix}"
            meta_data = d.get(meta_key) if meta_key is not None else None
            if meta_data is not None:
                meta_data[ImageMetaKey.FILENAME_OR_OBJ] = self._add_suffix_to_file_name(
                    meta_data[ImageMetaKey.FILENAME_OR_OBJ], suffix)
        return d
