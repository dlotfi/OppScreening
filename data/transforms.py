import os
import warnings
from typing import Sequence, Optional, Callable, Mapping, Hashable

import monai.transforms as mt
import torch
from monai.config import KeysCollection
from monai.data import MetaTensor
from monai.transforms.compose import execute_compose
from monai.utils import ensure_tuple, ImageMetaKey, ensure_tuple_rep, PostFix
import numpy as np
from monai.transforms.utils import compute_divisible_spatial_size

from utils import is_main_process, get_filename_from_meta


class StaticCompose(mt.InvertibleTransform):
    """
    A lightweight, non-randomizable compose of transforms.
    Executes contained transforms in order using MONAI's execute_compose helper.
    Unlike monai.transforms.Compose, it does NOT inherit Randomizable and
    rejects any Randomizable transforms to keep deterministic graph.

    Args:
        transforms: single transform or sequence; None entries are ignored.
        log_stats: passed through to execute_compose for optional per-transform timing.
    """

    def __init__(self, transforms, log_stats: bool | str = False):
        self.log_stats = log_stats
        self.transforms = []
        for t in ensure_tuple(transforms):
            if t is not None:
                self._add_checked(t)

    def _add_checked(self, transform):
        if transform is None:
            return
        if isinstance(transform, mt.Randomizable):
            raise TypeError(
                f"StaticCompose cannot contain Randomizable transform: {transform.__class__.__name__}"
            )
        self.transforms.append(transform)

    def __len__(self):
        return len(self.transforms)

    def __iter__(self):
        return iter(self.transforms)

    def append(self, transform):
        if transform is not None:
            self._add_checked(transform)

    def __call__(self, data, threading: bool = False):
        return execute_compose(
            data=data,
            transforms=self.transforms,
            threading=threading,
            log_stats=self.log_stats,
        )

    def flatten(self):
        """Return a Composition with a simple list of transforms, as opposed to any nested Compositions.

        e.g., `t1 = StaticCompose([x, x, x, x, StaticCompose([StaticCompose([x, x]), x, x])]).flatten()`
        will result in the equivalent of `t1 = StaticCompose([x, x, x, x, x, x, x, x])`.

        """
        new_transforms = []
        for t in self.transforms:
            if type(t) is StaticCompose:  # nopep8
                new_transforms += t.flatten().transforms
            else:
                new_transforms.append(t)
        return StaticCompose(new_transforms)

    def inverse(self, data):
        self._raise_if_not_invertible(data)
        invertible_transforms = [t for t in self.flatten().transforms if isinstance(t, mt.InvertibleTransform)]
        # loop backwards over transforms
        for t in reversed(invertible_transforms):
            data = mt.apply_transform(
                t.inverse, data, lazy=False, log_stats=self.log_stats
            )
        return data

    @staticmethod
    def _raise_if_not_invertible(data):
        from monai.transforms.utils import TraceStatusKeys, has_status_keys

        invertible, reasons = has_status_keys(
            data, TraceStatusKeys.PENDING_DURING_APPLY, "Pending operations while applying an operation"
        )

        if invertible is False:
            if reasons is not None:
                reason_text = "\n".join(reasons)
                raise RuntimeError(f"Unable to run inverse on 'data' for the following reasons:\n{reason_text}")
            else:
                raise RuntimeError("Unable to run inverse on 'data'; no reason logged in trace data")


class DefaultInitTransformsd(StaticCompose):
    def __init__(
            self,
            keys: KeysCollection,
            label_keys: KeysCollection,
            spacing: Sequence[float] | float | None = None,
            orientation: str | None = None,
            missing_keys_handler: Optional[Callable] = None,
            image_only: bool = True,
            resample_labels_to_match_images: bool = False,
            labels_resampling_mode: str = "nearest",
            labels_dtype: torch.dtype = torch.uint8,
            intensity_range: Sequence[float] | None = None,
            zscore_normalize: bool = False,
            log_stats: bool | str = False,
    ):
        keys = ensure_tuple(keys)
        label_keys = ensure_tuple(label_keys)
        image_keys = [k for k in keys if k not in label_keys]
        if resample_labels_to_match_images and len(image_keys) > 1:
            warnings.warn(
                "resample_labels_to_match_images is set to True, but there are multiple image keys. "
                "The first image key will be used as the reference for resampling labels.")
        assert intensity_range is None or len(intensity_range) == 2, \
            "intensity_range must be a sequence of two elements"
        interpolation_mode = 'bilinear' if resample_labels_to_match_images else \
            [('bilinear', labels_resampling_mode)[k in label_keys] for k in keys]
        # If resample_labels_to_match_images is True, skip adjusting the orientation and spacing of labels
        # and resample labels directly to match the first image (after adjusting images orientation and spacing).
        # The final result is not exactly the same, but it's a reasonably close.
        # Note that ResampleToMatch applies an affine transformation that matches origin of the labels to
        # the image as well as their orientation and spacing.
        transforms = [
            SafeLoadImaged(
                keys=keys, missing_keys_handler=missing_keys_handler, image_only=image_only),
            mt.EnsureChannelFirstd(keys=keys),
            mt.Orientationd(
                keys=image_keys if resample_labels_to_match_images else keys,
                axcodes=orientation
            ) if orientation is not None else None,
            mt.Spacingd(
                keys=image_keys if resample_labels_to_match_images else keys,
                pixdim=spacing, mode=interpolation_mode
            ) if spacing is not None else None,
            mt.ResampleToMatchd(
                keys=label_keys, key_dst=image_keys[0], mode=labels_resampling_mode
            ) if resample_labels_to_match_images and label_keys else None,
            mt.ScaleIntensityRanged(
                keys=image_keys, a_min=intensity_range[0], a_max=intensity_range[1],
                b_min=0.0, b_max=1.0, clip=True
            ) if intensity_range is not None else mt.ScaleIntensityd(keys=image_keys),
            mt.NormalizeIntensityd(
                keys=image_keys, nonzero=True, channel_wise=True
            ) if zscore_normalize else None,
            mt.EnsureTyped(
                keys=label_keys, dtype=labels_dtype
            ) if label_keys else None,
        ]
        super().__init__(transforms, log_stats)


class DefaultFinalTransformsd(StaticCompose):
    def __init__(self, keys: KeysCollection, cleanup_keys: bool = False):
        keys = ensure_tuple(keys)
        transforms = [
            mt.SelectItemsd(keys=keys) if cleanup_keys else None,
            mt.EnsureTyped(keys=keys, track_meta=True) if cleanup_keys else EnsureTypeAll(track_meta=True),
        ]
        super().__init__(transforms)


class RandomPatchd(mt.RandCropByPosNegLabeld):
    def __init__(
            self,
            keys: KeysCollection,
            patch_size: Sequence[int] | int,
            patch_per_sample: int,
            patch_fg_num: int,
            image_key: str = None,
            mask_key: str = None,
            mask_key_index: int | None = None,
            fg_indices_key: str = None,
            bg_indices_key: str = None,
        ):
        if mask_key is None:
            assert fg_indices_key is not None and bg_indices_key is not None, \
                "fg_indices_key and bg_indices_key must be provided when mask_key is None"
        assert 0 <= patch_fg_num <= patch_per_sample, "patch_fg_num must be in [0, patch_per_sample]"

        self.mask_key = mask_key
        self.mask_key_index = mask_key_index
        self.temp_mask_key = "_temp_mask_for_cropping" if mask_key_index is not None else None

        super().__init__(
            keys=keys,
            label_key=self.temp_mask_key or self.mask_key,
            spatial_size=patch_size,
            fg_indices_key=fg_indices_key,
            bg_indices_key=bg_indices_key,
            pos=patch_fg_num,
            neg=patch_per_sample - patch_fg_num,
            num_samples=patch_per_sample,
            allow_smaller=False,
            image_key=image_key
        )

    def __call__(self, data: Mapping[Hashable, torch.Tensor], lazy: bool | None = None):
        if self.mask_key_index is None:
            return super().__call__(data, lazy)

        d = dict(data)
        # Create a temporary mask with the specified channel
        d[self.temp_mask_key] = d[self.mask_key][self.mask_key_index:self.mask_key_index + 1]

        # Call the parent transform
        result = super().__call__(d, lazy)

        for item in ensure_tuple(result):
            # Clean up the temporary mask key
            if self.temp_mask_key in item:
                del item[self.temp_mask_key]

        return result


class SafeCropForegroundd(mt.CropForegroundd):
    def __init__(
            self,
            keys: KeysCollection,
            source_key: str,
            margin: Sequence[int] | int = 0,
            min_size: Sequence[int] | int = 0,
            keep_original_if_no_fg: bool = False,
    ):
        super().__init__(
            keys=keys,
            source_key=source_key,
            margin=margin,
            allow_smaller=True,
        )
        self.min_size = min_size
        self.keep_original_if_no_fg = keep_original_if_no_fg

    def __call__(self, data: Mapping[Hashable, torch.Tensor], lazy: bool | None = None):
        d = dict(data)

        # if the source_key contains no selectable area, return the whole image
        if self.keep_original_if_no_fg and not self.cropper.select_fn(d[self.source_key]).any():
            return d

        # 1) Compute initial bbox using MONAI's logic (includes k_divisible adjustment).
        box_start, box_end = self.cropper.compute_bounding_box(img=d[self.source_key])
        box_start = np.asarray(box_start, dtype=np.int64)
        box_end = np.asarray(box_end, dtype=np.int64)

        # 2) Enforce min_size by symmetrically expanding the bbox if needed.
        curr_size = box_end - box_start
        ndim = len(curr_size)
        min_size_tuple = ensure_tuple_rep(self.min_size, ndim)
        min_size_arr = np.asarray([max(0, int(s)) for s in min_size_tuple], dtype=np.int64)

        # Target size must be at least min_size and divisible by k.
        target_size = np.maximum(curr_size, min_size_arr)
        target_size = np.asarray(
            compute_divisible_spatial_size(target_size.tolist(), k=self.cropper.k_divisible),
            dtype=np.int64,
        )

        if np.any(target_size > curr_size):
            delta = target_size - curr_size
            # Expand symmetrically around current box.
            start_shift = np.floor_divide(delta, 2)
            box_start = box_start - start_shift
            box_end = box_start + target_size

        # 3) Optionally record coordinates.
        if self.start_coord_key is not None:
            d[self.start_coord_key] = box_start  # type: ignore
        if self.end_coord_key is not None:
            d[self.end_coord_key] = box_end  # type: ignore

        # 4) Crop/pad all target keys with the adjusted bbox.
        lazy_ = self.lazy if lazy is None else lazy
        for key, m in self.key_iterator(d, self.mode):
            d[key] = self.cropper.crop_pad(img=d[key], box_start=box_start, box_end=box_end, mode=m, lazy=lazy_)

        return d


class SafeSaveImaged(StaticCompose):
    """
    A MONAI transform to save images to disk.

    Args:
        keys: Keys to save from the input dictionary.
        output_dir: Directory to save the images.
        key_suffix: add key suffix to the filename if True.
    """
    def __init__(self, keys: KeysCollection, output_dir: str, key_suffix: bool = True):
        keys = ensure_tuple(keys)
        suffix = self._get_key if key_suffix else None
        if is_main_process():
            os.makedirs(output_dir, exist_ok=True)
        transforms = [
            AddSuffixToFileName(keys=keys, suffix=suffix) if suffix else None,
            mt.SaveImaged(
                keys=keys,
                output_dir=output_dir,
                output_ext=".nii.gz",
                allow_missing_keys=True
            )
        ]
        super().__init__(transforms)

    @staticmethod
    def _get_key(data_item, key):
        return f"_{key}"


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


class LogShaped(mt.DataStatsd):
    """
    A customized DataStatsd transform to simplify logging image shape for debugging.
    Note that it does not work as intended in distributed training.

    Args:
        name: Logger name to use.
        keys: KeysCollection of the data to be logged.
        include_filename: Whether to include the filename in the log.
        prefix: A prefix string to be printed with the statistics.
    """
    def __init__(
        self,
        name: str,
        keys: KeysCollection,
        include_filename: bool = True,
        prefix: str | Sequence[str] = "Data"
    ):
        super().__init__(
            keys=keys,
            name=name,
            prefix=prefix,
            data_type=False,
            data_shape=True,
            value_range=False,
            data_value=False,
            additional_info=LogFileNamed.filename_from_meta if include_filename else None,
        )


class LogFileNamed(mt.DataStatsd):
    """
    A customized DataStatsd transform to simplify logging filename for debugging.
    Note that it does not work as intended in distributed training.

    Args:
        name: logger name.
        keys: KeysCollection of the data to be logged.
        use_meta:
            - False: log the raw value (string path before loading) via DataStatsd(data_value=True).
            - True: extract filename from MetaTensor metadata (after loading).
            - "Auto": if item is a string use it; else try metadata;
        prefix: A prefix string printed with the log.
    """
    def __init__(
        self,
        name: str,
        keys: KeysCollection,
        use_meta: bool | str = "Auto",
        prefix: str | Sequence[str] = "Data"
    ):
        if isinstance(use_meta, str) and use_meta.lower() == "auto":
            data_value = False
            additional_info = self.filename_auto
        elif use_meta is True:
            data_value = False
            additional_info = self.filename_from_meta
        else:
            data_value = True
            additional_info = None
        super().__init__(
            keys=keys,
            name=name,
            prefix=prefix,
            data_type=False,
            data_shape=False,
            value_range=False,
            data_value=data_value,
            additional_info=additional_info,
        )

    @staticmethod
    def filename_from_meta(data_item):
        if hasattr(data_item, 'meta') and data_item.meta:
            return get_filename_from_meta(data_item.meta)
        return "Unknown filename"

    @staticmethod
    def filename_auto(data_item):
        if isinstance(data_item, str):
            return data_item
        return LogFileNamed.filename_from_meta(data_item)


class MergeChannelsd(mt.LabelToMaskd):
    """
    Wrapper of MONAI's LabelToMaskd to merge multiple channels of a multi-channel mask into a single channel.
    If num_channels == 1, this becomes a no-op and returns the data unchanged.
    """
    def __init__(
        self,
        keys: KeysCollection,
        num_channels: int,
        allow_missing_keys: bool = False
    ):
        self._noop = num_channels == 1
        if not self._noop:
            super().__init__(
                keys=keys,
                select_labels=list(range(num_channels)),
                merge_channels=True,
                allow_missing_keys=allow_missing_keys
            )
        else:
            # Initialize minimal MapTransform state for consistency
            mt.MapTransform.__init__(self, keys=keys, allow_missing_keys=allow_missing_keys)

    def __call__(self, data):
        if self._noop:
            return data
        return super().__call__(data)
