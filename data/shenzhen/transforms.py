import os
from typing import Sequence

import numpy as np
import torch
import monai.transforms as mt
from monai.config import NdarrayOrTensor, KeysCollection
from monai.data import MetaTensor
from monai.transforms.utils_pytorch_numpy_unification import unravel_indices, any_np_pt
from monai.utils import convert_data_type, ensure_tuple, ImageMetaKey
from scipy.ndimage import uniform_filter


class MultiLabelToBinaryMaskd(mt.Ensembled):
    def __init__(
            self,
            keys: KeysCollection,
            name: str,
            valid_labels_key: str,
            base_meta_key: str = None,
            soft_mask: bool = False,
    ):
        """
        A MONAI transform to ensemble multiple binary masks into a single binary mask.

        Args:
            keys: the keys to be ensembled.
            name: the key to store the ensembled mask.
            valid_labels_key: the key containing the valid labels.
            base_meta_key: the key containing the metadata with the file name.
            soft_mask: whether to generate a soft mask or a hard binary mask.
        """
        ensemble_keys = (valid_labels_key,) + (base_meta_key,) * bool(base_meta_key) + ensure_tuple(keys)
        super().__init__(ensemble_keys, output_key=name, ensemble=self._ensemble)
        self.valid_labels_key = valid_labels_key
        self.soft_mask = soft_mask
        self.base_meta_key = base_meta_key

    @staticmethod
    def _add_suffix_to_file_name(filepath, suffix):
        dirpath = os.path.dirname(filepath)
        basename = os.path.basename(filepath)
        i = basename.find(".")
        return os.path.join(
            dirpath, f"{basename[:i]}{suffix}{basename[i:]}" if i != -1 else f"{basename}{suffix}")

    def _ensemble(self, data):
        valid_labels = data[0]
        base_meta, masks = (data[1], data[2:]) if self.base_meta_key else (None, data[1:])
        base_meta = base_meta.meta if isinstance(base_meta, MetaTensor) else base_meta
        if not any(valid_labels):
            ensembled_mask = torch.zeros_like(masks[0])  # Shape: (1, H, W, D)
        else:
            valid_masks = [t for t, v in zip(masks, valid_labels) if v]
            valid_masks = torch.cat(valid_masks, dim=0)
            # Create a soft mask, the values can be roughly interpreted as the probability of the pixel being foreground
            avg_mask = valid_masks.mean(dim=0, keepdim=True)
            num_valid_labels = sum(valid_labels)
            ensembled_mask = avg_mask if self.soft_mask else (avg_mask > num_valid_labels / 2).to(torch.uint8)
        if isinstance(ensembled_mask, MetaTensor) and base_meta:
            ensembled_mask.meta[ImageMetaKey.FILENAME_OR_OBJ] = self._add_suffix_to_file_name(
                base_meta[ImageMetaKey.FILENAME_OR_OBJ], "_mask")
        return ensembled_mask  # Shape: (1, H, W, D)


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
