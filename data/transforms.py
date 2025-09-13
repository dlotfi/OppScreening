import os
import warnings
from abc import abstractmethod
from typing import Sequence, Optional, Callable, Mapping, Hashable

import monai.transforms as mt
import numpy as np
import torch
from monai.config import KeysCollection, NdarrayOrTensor
from monai.data import MetaTensor
from monai.transforms.compose import execute_compose
from monai.transforms.utils_pytorch_numpy_unification import unravel_indices, any_np_pt
from monai.utils import ensure_tuple, ImageMetaKey, ensure_tuple_rep, convert_data_type, PostFix
from scipy.ndimage import uniform_filter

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
            labels_resampling_mode: str = "nearest",
            labels_dtype: torch.dtype = torch.uint8,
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
        self.labels_resampling_mode = labels_resampling_mode
        self.labels_dtype = labels_dtype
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
            [('bilinear', self.labels_resampling_mode)[k in self.label_keys] for k in self.keys]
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
                keys=self.label_keys, key_dst=self.image_keys[0], mode=self.labels_resampling_mode
            ) if self.resample_labels_to_match_images else None,
            mt.ScaleIntensityRanged(
                keys=self.image_keys, a_min=self.intensity_range[0], a_max=self.intensity_range[1],
                b_min=0.0, b_max=1.0, clip=True
            ) if self.intensity_range is not None else mt.ScaleIntensityd(keys=self.image_keys),
            mt.NormalizeIntensityd(
                keys=self.image_keys, nonzero=True, channel_wise=True
            ) if self.zscore_normalize else None,
            mt.EnsureTyped(keys=self.label_keys, dtype=self.labels_dtype),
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
                 mask_key_index: int | None = None,
                 fg_indices_key: str = None,
                 bg_indices_key: str = None):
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

        # Clean up the temporary mask key
        for item in ensure_tuple(result):
            if self.temp_mask_key in item:
                del item[self.temp_mask_key]

        return result


class SafeSaveImaged(TransformsBundle):
    """
    A MONAI transform to save images to disk.

    Args:
        keys: Keys to save from the input dictionary.
        output_dir: Directory to save the images.
        key_suffix: add key suffix to the filename if True.
    """
    def __init__(self, keys: KeysCollection, output_dir: str, key_suffix: bool = True):
        super().__init__(keys)
        self.output_dir = output_dir
        self.suffix = self._get_key if key_suffix else None
        if is_main_process():
            os.makedirs(self.output_dir, exist_ok=True)

    @staticmethod
    def _get_key(data_item, key):
        return f"_{key}"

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


class BinaryMaskToGlobalLabeld(mt.MapTransform):
    def __init__(self, keys, output_postfix, threshold, category_key=None):
        super().__init__(keys)
        self.output_postfix = output_postfix
        self.threshold = threshold
        self.category_key = category_key

    def __call__(self, data):
        d = dict(data)  # Make a copy of the input data dictionary.
        for key in self.key_iterator(d):  # Iterate over the specified keys.
            assert d[key].ndim == 4 and d[key].shape[0] == 1, "binary mask must have shape (1, H, W, D)"
            label = int(d[key].sum() / d[key].numel() > self.threshold)
            if self.category_key:
                label = d[self.category_key] * label
            d[key + self.output_postfix] = label
        return d


class FgBgThresholdToIndices(mt.FgBgToIndices):
    """
    Compute foreground and background of the input label data, return the indices.
    If no output_shape specified, output data will be 1 dim indices after flattening.
    This transform can help pre-compute foreground and background regions for other transforms.
    A typical usage is to randomly select foreground and background to crop.
    The main logic is based on :py:class:`monai.transforms.utils.map_binary_to_indices`.

    Args:
        "crop_size": the spatial size of the crop region, used to compute the fraction of
            foreground and background.
        fg_threshold: if the fraction of foreground in a crop is greater than or equal to `fg_threshold`,
            the crop is considered as foreground.
        bg_threshold: if the fraction of foreground in a crop is less than or equal to `bg_threshold`,
            the crop is considered as background.
        image_threshold: if enabled `image` at runtime, use ``image > image_threshold`` to
            determine the valid image content area and select background only in this area.
        output_shape: expected shape of output indices. if not None, unravel indices to specified shape.

    """

    def __init__(
            self,
            crop_size: Sequence[int],
            fg_threshold: float = 0.1,
            bg_threshold: float = 0.0,
            image_threshold: float = 0.0,
            output_shape: Sequence[int] | None = None
    ) -> None:
        super().__init__(image_threshold=image_threshold, output_shape=output_shape)
        self.crop_size = crop_size
        self.fg_threshold = fg_threshold
        self.bg_threshold = bg_threshold

    def map_binary_to_valid_indices(
            self, label: NdarrayOrTensor, image: NdarrayOrTensor | None = None
    ) -> tuple[NdarrayOrTensor, NdarrayOrTensor]:
        """
        Compute valid foreground and background crop centers based on the given constraints,
        return the indices after fattening.

        Args:
            label: use the label data to get the foreground/background information.
            image: if image is not None, use ``label = 0 & image > image_threshold``
                to define background. so the output items will not map to all the voxels in the label.

        Returns:
            fg_indices (1D): 1D list of valid foreground indices after flattening.
            bg_indices (1D): 1D list of valid background indices after flattening.
        """
        mt.check_non_lazy_pending_ops(label, name="map_binary_to_valid_indices")
        if isinstance(label, torch.Tensor):
            label = label.cpu().numpy()
        assert label.ndim == 4 and label.shape[0] == 1, "label must have shape (1, H, W, D)"
        label = label[0]  # remove the channel dim, as we assume label is a binary mask

        crop_size = np.array(self.crop_size)

        # Determine valid image content regions if image_key is provided
        if image is not None:
            mt.check_non_lazy_pending_ops(image, name="map_binary_to_valid_indices")
            if isinstance(image, torch.Tensor):
                image = image.cpu().numpy()
            valid_image_mask = any_np_pt(image > self.image_threshold, 0)
        else:
            valid_image_mask = np.ones_like(label, dtype=bool)  # Use the entire image if no image_key is given

        # Ensure crops are within bounds
        # If not enforce this here, the crop may be partially outside the image, which MONAI's default
        # implementation of RandCropByPosNegLabel will shift it to be inside the image, and therefore
        # the crop might not contain the desired fraction of foreground/background.
        valid_crop_mask = np.zeros_like(label, dtype=bool)
        valid_crop_mask[tuple(slice(h, -h) for h in crop_size // 2)] = True

        # We'll use uniform_filter on a binary label mask to compute the local fraction of label>0
        if not np.any(label > 0):
            valid_fg_centers = np.zeros_like(label, dtype=bool)
            valid_bg_centers = valid_image_mask & valid_crop_mask
        else:
            local_fg_fraction = uniform_filter(
                label.astype(np.float32),
                size=tuple(crop_size),  # kernel size
                mode="constant",
                cval=0.0,  # assume zero outside boundaries
                origin=0  # keep filter centered
            )
            # Build boolean masks for valid foreground and valid background centers
            valid_fg_centers = (
                (label > 0)
                & (local_fg_fraction >= self.fg_threshold)
                # & valid_image_mask  # not necessary, as we only consider foreground regions
                & valid_crop_mask
            )
            valid_bg_centers = (
                (label == 0)
                & (local_fg_fraction <= self.bg_threshold)
                & valid_image_mask
                & valid_crop_mask
            )

        # Extract the actual center indices
        fg_voxels = np.column_stack(np.nonzero(valid_fg_centers))
        bg_voxels = np.column_stack(np.nonzero(valid_bg_centers))

        # Convert voxels to flattened indices
        fg_indices_1d = np.ravel_multi_index(fg_voxels.T, label.shape)
        bg_indices_1d = np.ravel_multi_index(bg_voxels.T, label.shape)

        # Convert to CPU and compatible data type for final output
        fg_indices, *_ = convert_data_type(fg_indices_1d, device=torch.device("cpu"))
        bg_indices, *_ = convert_data_type(bg_indices_1d, device=torch.device("cpu"))

        return fg_indices, bg_indices

    def __call__(
        self, label: NdarrayOrTensor, image: NdarrayOrTensor | None = None, output_shape: Sequence[int] | None = None
    ) -> tuple[NdarrayOrTensor, NdarrayOrTensor]:
        """
        Args:
            label: input data to compute foreground and background indices.
            image: if image is not None, use ``label = 0 & image > image_threshold``
                to define background. so the output items will not map to all the voxels in the label.
            output_shape: expected shape of output indices. if None, use `self.output_shape` instead.

        """
        if output_shape is None:
            output_shape = self.output_shape
        fg_indices, bg_indices = self.map_binary_to_valid_indices(label, image)
        if output_shape is not None:
            fg_indices = unravel_indices(fg_indices, output_shape)
            bg_indices = unravel_indices(bg_indices, output_shape)
        return fg_indices, bg_indices


class FgBgThresholdToIndicesd(mt.FgBgToIndicesd):
    """
    Dictionary-based wrapper of :py:class:`FgBgThresholdToIndices`.
    """

    def __init__(
            self,
            keys: KeysCollection,
            crop_size: Sequence[int],
            fg_threshold: float = 0.1,
            bg_threshold: float = 0.0,
            fg_postfix: str = "_fg_indices",
            bg_postfix: str = "_bg_indices",
            image_key: str | None = None,
            image_threshold: float = 0.0,
            output_shape: Sequence[int] | None = None,
            allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(
            keys=keys,
            fg_postfix=fg_postfix,
            bg_postfix=bg_postfix,
            image_key=image_key,
            image_threshold=image_threshold,
            output_shape=output_shape,
            allow_missing_keys=allow_missing_keys
        )
        self.crop_size = crop_size
        self.fg_threshold = fg_threshold
        self.bg_threshold = bg_threshold
        self.converter = FgBgThresholdToIndices(
            crop_size=self.crop_size,
            fg_threshold=self.fg_threshold,
            bg_threshold=self.bg_threshold,
            image_threshold=image_threshold,
            output_shape=output_shape,
        )
