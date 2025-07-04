import torch
from monai.config import KeysCollection
from monai.transforms import Ensembled, MapTransform
from monai.utils import ensure_tuple


class MultiLabelToBinaryMaskd(Ensembled):
    def __init__(
            self,
            keys: KeysCollection,
            name: str,
            valid_labels_key: str,
            soft_mask: bool = False,
    ):
        """
        A MONAI transform to ensemble multiple binary masks into a single binary mask.

        Args:
            keys: the keys to be ensembled.
            name: the key to store the ensembled mask.
            valid_labels_key: the key containing the valid labels.
            soft_mask: whether to generate a soft mask or a hard binary mask.
        """
        ensemble_keys = (valid_labels_key,) + ensure_tuple(keys)
        super().__init__(ensemble_keys, output_key=name, ensemble=self._ensemble)
        self.valid_labels_key = valid_labels_key
        self.soft_mask = soft_mask

    def _ensemble(self, data):
        valid_labels = data[0]
        masks = data[1:]
        if not any(valid_labels):
            ensembled_mask = torch.zeros_like(masks[0])  # Shape: (1, H, W, D)
        else:
            valid_masks = [t for t, v in zip(masks, valid_labels) if v]
            valid_masks = torch.cat(valid_masks, dim=0)
            # Create a soft mask, the values can be roughly interpreted as the probability of the pixel being foreground
            avg_mask = valid_masks.mean(dim=0, keepdim=True)
            num_valid_labels = sum(valid_labels)
            ensembled_mask = avg_mask if self.soft_mask else (avg_mask > num_valid_labels / 2).to(torch.uint8)
        return ensembled_mask  # Shape: (1, H, W, D)


class MultiplyMaskByCatd(MapTransform):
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
