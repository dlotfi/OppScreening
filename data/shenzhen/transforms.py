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
