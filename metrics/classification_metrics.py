from typing import Sequence

import numpy as np
from monai.metrics import ROCAUCMetric, ConfusionMatrixMetric
from monai.utils import Average, MetricReduction

from utils import NameValuePair
from .cumulative_metrics import UnreducedCumulativeIterationMetricWrapperBase


class AUROCMetric(UnreducedCumulativeIterationMetricWrapperBase):
    def __init__(self, name: str, category_names: Sequence[str]):
        super().__init__(ROCAUCMetric(), name=name, category_names=category_names,
                         require_binarized_pred=False)

    def aggregate(self):
        micro = self.metric.aggregate(average=Average.MICRO)
        per_category = self.metric.aggregate(average=Average.NONE)
        # metric.aggregate(average=Average.MACRO) does not ignore nans
        macro = np.nanmean(per_category)
        return {
            Average.MICRO: micro,
            Average.MACRO: macro,
            Average.NONE: per_category
        }


class ConfMatMetric(UnreducedCumulativeIterationMetricWrapperBase):
    def __init__(self, name: str, category_names: Sequence[str],
                 metric_name: Sequence[str] | str = "accuracy",):
        super().__init__(ConfusionMatrixMetric(metric_name=metric_name, reduction=MetricReduction.NONE),
                         name=name, category_names=category_names, require_binarized_pred=True)


    def get_name_value(self, metric_data, average: Average | str = Average.MICRO,
                       category_index: int = -1, metric_name: str = None, **kwargs) -> NameValuePair:
        if metric_name is None:
            metric_name = self.metric.metric_name[0]
        elif metric_name not in self.metric.metric_name:
            raise ValueError(f"metric_name must be one of {list(self.metric.metric_name)}.")
        main_metric = metric_data[metric_name]
        if average in [Average.MICRO, Average.MACRO]:
            name = f"{self.name}_{metric_name.capitalize()}_{average.capitalize()}_Avg"
            value = main_metric[average]
        elif average == Average.NONE and 0 <= category_index < len(self.category_names):
            name = f"{self.name}_{metric_name.capitalize()}_{self.category_names[category_index]}"
            value = main_metric[Average.NONE][category_index]
        else:
            raise ValueError(f"Average should be Average.MICRO, Average.MACRO, "
                             f"or Average.NONE with a valid category_index in "
                             f"[0, {len(self.category_names)-1}].")
        return NameValuePair(name, value)

    def aggregate(self):
        # Sums over the TP, FP, TN, FN values of all samples and all classes, and then computes the metrics.
        micro = self.metric.aggregate(reduction=MetricReduction.SUM)
        # Sums over the TP, FP, TN, FN values of all samples for each class separately, and then computes the metrics.
        per_category = self.metric.aggregate(reduction=MetricReduction.SUM_BATCH)
        # Averages over computed metrics of all categories, ignoring NaNs.
        macro = [cat_metric.nanmean() for cat_metric in per_category]
        return {
            metric_name: {
                Average.MICRO: micro[i].item(),
                Average.MACRO: macro[i].item(),
                Average.NONE: per_category[i].tolist()
            } for i, metric_name in enumerate(self.metric.metric_name)
        }

    def format_for_log(self, metric_data, postfix=""):
        metrics_str = []
        for metric_name in self.metric.metric_name:
            metrics_str.append(super().format_for_log(
                metric_data[metric_name], f"{postfix}_{metric_name.capitalize()}"))
        fmt_str = "\n".join(metrics_str)
        return fmt_str

    def get_values_to_write(self, metric_data, postfix=""):
        scalars = []
        for metric_name in self.metric.metric_name:
            scalars.extend(super().get_values_to_write(
                metric_data[metric_name], f"{postfix}_{metric_name.capitalize()}"))
        return scalars
