import torch
import monai.transforms as mt
from monai.config import KeysCollection

from monai.utils import ensure_tuple



class MultiLabelToBinaryMaskd(mt.Ensembled):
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
