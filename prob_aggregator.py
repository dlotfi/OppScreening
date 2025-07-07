import torch


class ProbabilityAggregator:
    def __init__(self, agg_cfg):
        self.cfg = agg_cfg or {"name": "avg"}

    def get_aggregated_probs(self, probs: torch.Tensor) -> torch.Tensor:
        """
        Takes instance-level probabilities and infers aggregated probabilities.
        probs: (B, *instance_dims, N)
            where B = batch size, *instance_dims are the dimensions to aggregate over,
            and N = number of classes.
        returns: aggregated_probs: (B, N)
        """
        assert probs.dim() >= 3, f"Expected at least 3D input (B, *D, N), got {probs.dim()}"
        method_name = self.cfg.name
        if method_name == "avg":
            return self._avg_pooling(probs)
        elif method_name == "max":
            return self._max_pooling(probs)
        elif method_name == "top-k":
            return self._top_k_pooling(probs, k=self.cfg.k)
        elif method_name == "majority":
            return self._majority_voting(probs, fraction_threshold=self.cfg.fraction_threshold)
        elif method_name == "noisy-or":
            return self._noisy_or_pooling(probs)
        else:
            raise ValueError(f"Invalid aggregation method: {method_name}")

    @staticmethod
    def _avg_pooling(probs: torch.Tensor) -> torch.Tensor:
        """
        Averages the probabilities across all instances.
        """
        # Average across all instance dimensions
        dims_to_agg = tuple(range(1, probs.dim() - 1))
        aggregated_probs = probs.mean(dim=dims_to_agg)
        return aggregated_probs

    @staticmethod
    def _max_pooling(probs: torch.Tensor) -> torch.Tensor:
        """
        Takes the maximum probability across all instances for each class.
        """
        # Flatten instance dimensions, then find max
        probs = probs.flatten(start_dim=1, end_dim=-2)  # Shape: (B, P, N) where P is product of instance_dims
        aggregated_scores, _ = probs.max(dim=1)  # Shape: (B, N)
        # Re-normalizes to produce a final distribution.
        aggregated_probs = torch.nn.functional.softmax(aggregated_scores, dim=-1)
        return aggregated_probs

    @staticmethod
    def _top_k_pooling(probs: torch.Tensor, k: int) -> torch.Tensor:
        """
        Averages over the top-k instance probabilities for each class.
        """
        # Flatten, then select top k
        probs = probs.flatten(start_dim=1, end_dim=-2)  # Shape: (B, P, N)
        top_vals, _ = probs.topk(k, dim=1)  # Shape: (B, k, N)
        aggregated_scores = top_vals.mean(dim=1)  # Shape: (B, N)
        # Re-normalizes to produce a final distribution.
        aggregated_probs = torch.nn.functional.softmax(aggregated_scores, dim=-1)
        return aggregated_probs

    @staticmethod
    def _noisy_or_pooling(probs: torch.Tensor) -> torch.Tensor:
        """
        Applies the noisy-OR aggregation strategy. Assumes class 0 is 'Normal'.

        1) The aggregated probability of being 'Normal' is the product of instance-level
           'Normal' probabilities. P(Agg=Normal) = product(P(Instance_i=Normal)).
        2) The remaining probability mass (1 - P(Agg=Normal)) is distributed among the
           lesion classes, proportional to their average probability across all instances.

        Args:
          probs (torch.Tensor): instance-level probabilities (B, *instance_dims, N)
        """
        # Flatten instance dimensions
        probs = probs.flatten(start_dim=1, end_dim=-2)  # Shape: (B, P, N)
        batch_size, _, num_classes = probs.shape
        normal_label = 0
        epsilon = 1e-8

        # 1) Calculate aggregated 'Normal' probability
        # P(Agg=Normal) = product over instances of P(Instance=Normal)
        # Use log-sum-exp for numerical stability: exp(sum(log(p)))
        normal_probs = probs[..., normal_label]  # (B, P)
        log_normal_probs = torch.log(normal_probs + epsilon)
        log_normal_agg_prob = torch.sum(log_normal_probs, dim=1)  # (B,)
        normal_agg_prob = torch.exp(log_normal_agg_prob)  # (B,)

        # 2) Distribute remaining probability mass to lesion classes
        # Total probability for lesions
        lesion_total_prob = 1.0 - normal_agg_prob  # (B,)

        # Average probability for each lesion class across instances
        avg_lesion_probs = probs[..., 1:].mean(dim=1)  # (B, N-1)

        # Normalize these average probabilities to sum to 1
        sum_avg_lesion_probs = avg_lesion_probs.sum(dim=1, keepdim=True)  # (B, 1)
        lesion_dist = avg_lesion_probs / (sum_avg_lesion_probs + epsilon)  # (B, N-1)

        # Multiply by the total lesion probability mass
        lesion_agg_probs = lesion_dist * lesion_total_prob.unsqueeze(1)  # (B, N-1)

        # Combine normal and lesion probabilities
        aggregated_probs = torch.cat(
            [normal_agg_prob.unsqueeze(1), lesion_agg_probs], dim=1
        )  # (B, N)

        return aggregated_probs

    @staticmethod
    def _majority_voting(probs: torch.Tensor, fraction_threshold: float) -> torch.Tensor:
        """
        Performs an adjusted majority voting to handle the case where
        most instances are normal but there's a small lesion region.

        1) Convert instance probabilities to hard class predictions via argmax.
        2) Count class frequencies among instances.
        3) Check if the fraction of ANY lesion predictions surpasses `lesion_threshold`.
           - If yes, choose the single lesion class with the highest vote.
           - If no, choose normal.
        4) Return an aggregated "probability distribution" (one-hot style).

        Args:
          probs (torch.Tensor): instance-level probabilities
          fraction_threshold (float): fraction of instances that must predict a lesion
        """
        # Flatten instance dimensions
        probs = probs.flatten(start_dim=1, end_dim=-2)  # Shape: (B, P, N)
        batch_size, num_instances, num_classes = probs.shape
        normal_label = 0

        # 1) Convert to hard predictions
        instance_preds = probs.argmax(dim=2)  # Shape: (B, P)

        # Allocate the output
        aggregated_probs = torch.zeros(batch_size, num_classes, device=probs.device)

        for b in range(batch_size):
            # Count how many instances predicted each class
            class_counts = torch.bincount(instance_preds[b], minlength=num_classes)  # Shape: (N,)
            # Convert to fraction-of-instances (sums to 1.0 across all classes)
            fraction = class_counts.float() / num_instances

            # Sum of fractions for all lesion classes (assuming normal_label=0)
            lesion_fraction = fraction[1:].sum()  # fraction predicted for lesion classes

            # If lesion fraction is below threshold, assume aggregate is purely Normal
            if lesion_fraction < fraction_threshold:
                aggregated_probs[b, normal_label] = 1.0
            else:
                # Otherwise, keep the fraction-based distribution as-is
                aggregated_probs[b] = fraction

        return aggregated_probs
