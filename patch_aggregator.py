import torch


class ShenzhenPatchAggregator:
    def __init__(self, patch_agg_cfg):
        self.cfg = patch_agg_cfg or {"name": "avg"}

    def get_volume_probs(self, patch_probs: torch.Tensor) -> torch.Tensor:
        """
        Takes the probabilities across all patches and infers the volume-level probabilities.
        patch_probs: (B, P_b, N)
            where B = batch size, P_b = number of patches per sample, and N = number of classes
        returns: vol_probs: (B, N)
        """
        assert patch_probs.dim() == 3, f"Expected 3D input, got {patch_probs.dim()}"
        method_name = self.cfg.name
        if method_name == "avg":
            return self._avg_pooling(patch_probs)
        elif method_name == "max":
            return self._max_pooling(patch_probs)
        elif method_name == "top-k":
            return self._top_k_pooling(patch_probs, k=self.cfg.k)
        elif method_name == "majority":
            return self._majority_voting(patch_probs, lesion_threshold=self.cfg.lesion_threshold)
        else:
            raise ValueError(f"Invalid patch aggregation method: {method_name}")

    @staticmethod
    def _avg_pooling(patch_probs: torch.Tensor) -> torch.Tensor:
        """
        Averages the patch-level probabilities across all patches.
        """
        # Mean along P_b dimension
        vol_probs = patch_probs.mean(dim=1)
        return vol_probs

    @staticmethod
    def _max_pooling(patch_probs: torch.Tensor) -> torch.Tensor:
        """
        Takes the maximum probability across all patches for each class.
        """
        # Max along P_b dimension
        vol_scores, _ = patch_probs.max(dim=1)
        # Re-normalizes to produce a final distribution.
        vol_probs = torch.nn.functional.softmax(vol_scores, dim=-1)
        return vol_probs

    @staticmethod
    def _top_k_pooling(patch_probs: torch.Tensor, k: int) -> torch.Tensor:
        """
        Averages over the top-k patch probabilities for each class.
        """
        top_vals, _ = patch_probs.topk(k, dim=1)  # (B, k, N)
        vol_scores = top_vals.mean(dim=1)  # (B, N)
        # Re-normalizes to produce a final distribution.
        vol_probs = torch.nn.functional.softmax(vol_scores, dim=-1)
        return vol_probs

    @staticmethod
    def _majority_voting(patch_probs: torch.Tensor, lesion_threshold: float) -> torch.Tensor:
        """
        Performs an adjusted majority voting to handle the case where
        most patches are normal but there's a small lesion region.

        1) Convert patch probabilities to hard class predictions via argmax.
        2) Count class frequencies among patches.
        3) Check if the fraction of ANY lesion predictions surpasses `lesion_threshold`.
           - If yes, choose the single lesion class with the highest vote.
           - If no, choose normal.
        4) Return a volume-level "probability distribution" (one-hot style).

        Args:
          patch_probs (torch.Tensor): patch-level probabilities
          lesion_threshold (float): fraction of patches that must predict a lesion
        """
        batch_size, num_patches, num_classes = patch_probs.shape
        normal_label = 0

        # 1) Convert to hard predictions
        patch_preds = patch_probs.argmax(dim=2)  # (B, N)

        # Allocate the output
        vol_probs = torch.zeros(batch_size, num_classes, device=patch_probs.device)

        for b in range(batch_size):
            # Count how many patches predicted each class
            class_counts = torch.bincount(patch_preds[b], minlength=num_classes)  # shape = (N,)
            # Convert to fraction-of-patches (sums to 1.0 across all classes)
            fraction = class_counts.float() / num_patches

            # Sum of fractions for all lesion classes (assuming normal_label=0)
            lesion_fraction = fraction[1:].sum()  # fraction predicted for lesion classes

            # If lesion fraction is below threshold, assume volume is purely Normal
            if lesion_fraction < lesion_threshold:
                vol_probs[b, normal_label] = 1.0
            else:
                # Otherwise, keep the fraction-based distribution as-is
                vol_probs[b] = fraction

        return vol_probs

