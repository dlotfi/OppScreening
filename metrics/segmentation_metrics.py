from typing import Sequence

from monai.metrics import DiceMetric
from monai.utils import Average, MetricReduction

from .cumulative_metrics import UnreducedCumulativeIterationMetricWrapperBase


class DiceScoreMetric(UnreducedCumulativeIterationMetricWrapperBase):
    def __init__(self, name: str, category_names: Sequence[str],
                 include_background: bool = True):
        if not include_background:
            category_names = category_names[1:]  # Exclude background if not included
        super().__init__(DiceMetric(include_background=include_background, reduction=MetricReduction.NONE),
                         name=name, category_names=category_names, require_binarized_pred=True)

    def aggregate(self):
        # Calculate micro average (average across all samples and all categories)
        micro = self.metric.aggregate(reduction=MetricReduction.MEAN).item()

        # Get per-category Dice scores
        per_category = self.metric.aggregate(reduction=MetricReduction.MEAN_BATCH)
        # Calculate macro average (average of per-category scores, ignoring NaNs)
        macro = per_category.nanmean().item()

        return {
            Average.MICRO: micro,
            Average.MACRO: macro,
            Average.NONE: per_category.tolist()
        }