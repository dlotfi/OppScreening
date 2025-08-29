import torch


class ProbabilityAggregator:
    def __init__(self, agg_cfg):
        self.cfg = agg_cfg or {"name": "avg"}
        self._methods = {
            "avg": self._avg_pooling,
            "max": self._max_pooling,
            "top-k": self._top_k_pooling,
            "majority": self._majority_voting,
            "noisy-or": self._noisy_or_pooling,
            "thresholding": self._thresholding,
            "power-mean": self._power_mean_pooling,
            "log-sum-exp": self._log_sum_exp_pooling,
        }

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
        if method_name not in self._methods:
            raise ValueError(f"Invalid aggregation method: {method_name}")
        method = self._methods[method_name]
        return method(probs, **self.cfg)

    @staticmethod
    def _normalize_scores(scores: torch.Tensor) -> torch.Tensor:
        """Normalizes scores to produce a valid probability distribution."""
        if scores.sum(dim=-1).item() == 1:
            return scores  # Already normalized
        epsilon = 1e-8
        sum_scores = scores.sum(dim=-1, keepdim=True)
        return scores / (sum_scores + epsilon)

    @staticmethod
    def _apply_class_weights(
        class_weights: list[float] | torch.Tensor | None,
        probs: torch.Tensor
    ) -> torch.Tensor:
        """Applies class weights to the probabilities."""
        if class_weights is None:
            return probs
        num_classes = probs.shape[-1]
        if not isinstance(class_weights, torch.Tensor):
            class_weights = torch.tensor(class_weights, device=probs.device, dtype=probs.dtype)
        assert class_weights.shape == (num_classes,), \
            f"class_weights must have one weight per class ({num_classes}), got shape {class_weights.shape}"
        return probs * class_weights.view(1, -1)

    def _avg_pooling(
            self,
            probs: torch.Tensor,
            class_weights: list[float] | torch.Tensor | None = None,
            **kwargs
    ) -> torch.Tensor:
        """
        Averages the probabilities across all instances. The resulting scores are
        then optionally weighted and are always re-normalized to form a valid
        probability distribution.
        """
        probs = probs.flatten(start_dim=1, end_dim=-2)  # (B, H*W*D, N)
        aggregated_scores = probs.mean(dim=1)  # (B, N)

        aggregated_scores = self._apply_class_weights(class_weights, aggregated_scores)
        normalized_scores = self._normalize_scores(aggregated_scores)
        return normalized_scores

    def _max_pooling(self, probs: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Takes the maximum probability across all instances for each class and
        normalizes the result to form a probability distribution.
        """
        probs = probs.flatten(start_dim=1, end_dim=-2)
        aggregated_scores, _ = probs.max(dim=1)

        normalized_scores = self._normalize_scores(aggregated_scores)
        return normalized_scores

    def _top_k_pooling(self, probs: torch.Tensor, k: int, **kwargs) -> torch.Tensor:
        """
        Averages over the top-k instance probabilities for each class and then
        normalizes the result to form a probability distribution.
        """
        probs = probs.flatten(start_dim=1, end_dim=-2)
        k = min(k, probs.shape[1])
        top_vals, _ = probs.topk(k, dim=1)
        aggregated_scores = top_vals.mean(dim=1)

        normalized_scores = self._normalize_scores(aggregated_scores)
        return normalized_scores

    def _thresholding(
        self,
        probs: torch.Tensor,
        threshold: float | list[float] | torch.Tensor,
        class_weights: list[float] | torch.Tensor | None = None,
        **kwargs
    ) -> torch.Tensor:
        """
        For each class, calculates the fraction of instances where the probability
        for that class exceeds a given threshold. The resulting fractions are then
        weighted by class_weights and normalized.
        """
        probs = probs.flatten(start_dim=1, end_dim=-2)
        _, num_instances, num_classes = probs.shape

        if isinstance(threshold, (float, int)):
            threshold_tensor = torch.full((num_classes,), float(threshold), device=probs.device)
        else:
            if not isinstance(threshold, torch.Tensor):
                threshold = torch.tensor(threshold, device=probs.device, dtype=probs.dtype)
            assert threshold.shape == (num_classes,), \
                f"Threshold must be a float or a tensor of shape ({num_classes},), but got {threshold.shape}"
            threshold_tensor = threshold

        binary_mask = probs > threshold_tensor.view(1, 1, num_classes)
        positive_counts = binary_mask.sum(dim=1)
        aggregated_scores = positive_counts.float() / num_instances

        aggregated_scores = self._apply_class_weights(class_weights, aggregated_scores)
        normalized_scores = self._normalize_scores(aggregated_scores)
        return normalized_scores

    def _power_mean_pooling(
        self,
        probs: torch.Tensor,
        p: float,
        class_weights: list[float] | torch.Tensor | None = None,
        **kwargs
    ) -> torch.Tensor:
        """
        Performs power mean (or generalized mean) pooling.
        p > 1 gives more weight to higher values. p=1 is arithmetic mean.
        """
        probs = probs.flatten(start_dim=1, end_dim=-2)
        epsilon = 1e-8

        # (1/N * sum(x^p))^(1/p)
        powered_probs = torch.pow(probs + epsilon, p)
        mean_powered = powered_probs.mean(dim=1)
        aggregated_scores = torch.pow(mean_powered, 1/p)

        aggregated_scores = self._apply_class_weights(class_weights, aggregated_scores)
        normalized_scores = self._normalize_scores(aggregated_scores)
        return normalized_scores

    def _log_sum_exp_pooling(
        self,
        probs: torch.Tensor,
        r: float,
        class_weights: list[float] | torch.Tensor | None = None,
        **kwargs
    ) -> torch.Tensor:
        """
        Performs Log-Sum-Exp (LSE) pooling, a smooth approximation of max-pooling.
        Higher r makes it closer to max-pooling.
        """
        probs = probs.flatten(start_dim=1, end_dim=-2)

        # 1/r * log(1/N * sum(exp(r*x)))
        lse = torch.logsumexp(r * probs, dim=1)
        aggregated_scores = (1/r) * (lse - torch.log(torch.tensor(probs.shape[1], device=probs.device)))

        aggregated_scores = self._apply_class_weights(class_weights, aggregated_scores)
        normalized_scores = self._normalize_scores(aggregated_scores)
        return normalized_scores

    def _noisy_or_pooling(
            self,
            probs: torch.Tensor,
            class_weights: list[float] | torch.Tensor | None = None,
            **kwargs
    ) -> torch.Tensor:
        """
        Applies the noisy-OR aggregation strategy, with optional class weighting.
        Assumes class 0 is 'Normal'.
        """
        probs = probs.flatten(start_dim=1, end_dim=-2)
        normal_label = 0
        epsilon = 1e-8

        # Aggregated 'Normal' probability is the geometric mean of instance 'Normal' probs
        log_normal_probs = torch.log(probs[..., normal_label] + epsilon)
        normal_agg_prob = torch.exp(torch.mean(log_normal_probs, dim=1))

        # Distribute remaining probability mass to lesion classes
        lesion_total_prob = 1.0 - normal_agg_prob
        avg_lesion_probs = probs[..., 1:].mean(dim=1)

        sum_avg_lesion_probs = avg_lesion_probs.sum(dim=1, keepdim=True)
        lesion_dist = avg_lesion_probs / (sum_avg_lesion_probs + epsilon)
        lesion_agg_probs = lesion_dist * lesion_total_prob.unsqueeze(1)

        aggregated_scores = torch.cat(
            [normal_agg_prob.unsqueeze(1), lesion_agg_probs], dim=1
        )

        aggregated_scores = self._apply_class_weights(class_weights, aggregated_scores)
        normalized_scores = self._normalize_scores(aggregated_scores)
        return normalized_scores

    def _majority_voting(
        self,
        probs: torch.Tensor,
        class_weights: list[float] | torch.Tensor | None = None,
        **kwargs
    ) -> torch.Tensor:
        """
        Performs an adjusted majority voting, calibrated for class imbalance.
        """
        probs = probs.flatten(start_dim=1, end_dim=-2)
        _, num_instances, num_classes = probs.shape

        instance_preds = probs.argmax(dim=2)

        # One-hot encode predictions and count votes
        one_hot_preds = torch.nn.functional.one_hot(instance_preds, num_classes=num_classes)
        class_counts = one_hot_preds.sum(dim=1)
        aggregated_scores = class_counts.float() / num_instances

        aggregated_scores = self._apply_class_weights(class_weights, aggregated_scores)
        normalized_scores = self._normalize_scores(aggregated_scores)
        return normalized_scores


def test_prob_aggregator():
    from utils import DefaultEasyDict
    # Synthesize data
    H, W, D = 96, 96, 96
    lesion_sizes = {"large_lesion": 15, "small_lesion": 1}

    # Define aggregation strategies
    class_weights = [1, 10]  # Class 0 is 'Normal', class 1 is 'Lesion'
    agg_strategies = [
        {"name": "avg", "class_weights": class_weights},
        {"name": "max"},
        {"name": "top-k", "k": 20},
        {"name": "majority", "class_weights": class_weights},
        {"name": "thresholding", "threshold": 0.5, "class_weights": class_weights},
        {"name": "noisy-or", "class_weights": class_weights},
        {"name": "power-mean", "p": 3.0, "class_weights": class_weights},
        {"name": "log-sum-exp", "r": 5.0, "class_weights": class_weights},
    ]

    for name, lesion_size in lesion_sizes.items():
        print(f"\n--- Running test for {name} (size: {lesion_size}) ---")
        # Generate random low probabilities for the lesion class (class 1)
        # for the entire volume (indicating background). Values will be between 0.0 and 0.1.
        lesion_probs = torch.rand(1, H, W, D, 1) * 0.1

        # Create the full probability volume.
        # Class 0 (background) has high probability, class 1 (lesion) has low probability.
        # Probabilities are normalized as they sum to 1.
        probs = torch.cat([1.0 - lesion_probs, lesion_probs], dim=-1)

        # Define the lesion area
        lesion_slice = (
            slice(None),
            slice(None, lesion_size),
            slice(None, lesion_size),
            slice(None, lesion_size),
            slice(None),
        )

        # In the lesion area, swap the probabilities between class 0 and class 1
        lesion_area_probs = probs[lesion_slice].clone()
        probs[lesion_slice] = torch.flip(lesion_area_probs, dims=[-1])

        # Apply each strategy and print the results
        for agg_cfg in agg_strategies:
            aggregator = ProbabilityAggregator(DefaultEasyDict(agg_cfg))
            aggregated_probs = aggregator.get_aggregated_probs(probs)
            print(f"Strategy: {agg_cfg['name']}")
            print(f"Aggregated Probabilities: {aggregated_probs}")
            print("-" * 30)

if __name__ == "__main__":
    test_prob_aggregator()
