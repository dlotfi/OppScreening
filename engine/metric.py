from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
from monai.metrics import CumulativeIterationMetric, ROCAUCMetric, ConfusionMatrixMetric, DiceMetric
from monai.utils import Average, MetricReduction

from utils import NameValuePair


class MetricBase(ABC):
    def __init__(self, name: str, require_binarized_pred: bool):
        self.name = name
        self.require_binarized_pred = require_binarized_pred
        self.reset()

    @abstractmethod
    def reset(self):
        raise NotImplementedError

    @abstractmethod
    def aggregate(self):
        raise NotImplementedError

    @abstractmethod
    def accumulate(self, y_pred, y, **kwargs):
        raise NotImplementedError

    def get_name_value(self, metric_data, **kwargs) -> NameValuePair:
        return NameValuePair(self.name, metric_data)

    def format_for_log(self, metric_data, postfix=""):
        return f"{self.name}{postfix}: {metric_data}:.4f"

    def get_values_to_write(self, metric_data, postfix=""):
        return [(f"{self.name}{postfix}", metric_data)]


class CumulativeMetricWrapper(MetricBase):
    def __init__(self, metric: CumulativeIterationMetric, name: str,
                 require_binarized_pred: bool = True):
        self.metric = metric
        super().__init__(name, require_binarized_pred)

    def reset(self):
        self.metric.reset()

    def aggregate(self):
        return self.metric.aggregate()

    def accumulate(self, y_pred, y, **kwargs):
        return self.metric(y_pred, y, **kwargs)


class CumulativeMetricUnreducedWrapper(CumulativeMetricWrapper, ABC):
    def __init__(self, metric: CumulativeIterationMetric, name: str,
                 category_names: Sequence[str], require_binarized_pred: bool = True):
        self.category_names = category_names
        super().__init__(metric, name, require_binarized_pred)

    @abstractmethod
    def aggregate(self):
        raise NotImplementedError

    def get_name_value(self, metric_data, average: Average | str = Average.MICRO,
                       category_index: int = -1, **kwargs) -> NameValuePair:
        if average in [Average.MICRO, Average.MACRO]:
            name = f"{self.name}_{average.capitalize()}_Avg"
            value = metric_data[average]
        elif average == Average.NONE and 0 <= category_index < len(self.category_names):
            name = f"{self.name}_{self.category_names[category_index]}"
            value = metric_data[Average.NONE][category_index]
        else:
            raise ValueError(f"Average should be Average.MICRO, Average.MACRO, "
                             f"or Average.NONE with a valid category_index in "
                             f"[0, {len(self.category_names)-1}].")
        return NameValuePair(name, value)

    def format_for_log(self, metric_data, postfix=""):
        assert all(key in metric_data for key in [Average.MICRO, Average.MACRO, Average.NONE]), \
            "Metric data should contain micro_avg, macro_avg, and categories."
        fmt_str = f"{self.name}{postfix}_Micro_Avg: {metric_data[Average.MICRO]:.4f}, " \
                  f"{self.name}{postfix}_Macro_Avg: {metric_data[Average.MACRO]:.4f}"
        assert len(metric_data[Average.NONE]) == len(self.category_names), \
            "Number of categories should match the number of metric values."
        cats_str = []
        for i, category_name in enumerate(self.category_names):
            cats_str.append(f"{category_name}: {metric_data[Average.NONE][i]:.4f}")
        fmt_str += ", (" + ", ".join(cats_str) + ")"
        return fmt_str

    def get_values_to_write(self, metric_data, postfix=""):
        assert all(key in metric_data for key in [Average.MICRO, Average.MACRO, Average.NONE]), \
            "Metric data should contain micro_avg, macro_avg, and categories."
        scalars = [(f"{self.name}{postfix}_Micro_Avg", metric_data[Average.MICRO]),
                   (f"{self.name}{postfix}_Macro_Avg", metric_data[Average.MACRO])]
        assert len(metric_data[Average.NONE]) == len(self.category_names), \
            "Number of categories should match the number of metric values."
        for i, category_name in enumerate(self.category_names):
            scalars.append((f"{self.name}{postfix}_{category_name}", metric_data[Average.NONE][i]))
        return scalars


class AUROCMetric(CumulativeMetricUnreducedWrapper):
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


class ConfMatMetric(CumulativeMetricUnreducedWrapper):
    def __init__(self, name: str, category_names: Sequence[str],
                 metric_name: Sequence[str] | str = "accuracy",):
        super().__init__(ConfusionMatrixMetric(metric_name=metric_name, reduction=MetricReduction.NONE),
                         name=name, category_names=category_names, require_binarized_pred=True)


    def get_name_value(self, metric_data, average: Average | str = Average.MICRO,
                       category_index: int = -1, metric_index: int = 0, **kwargs) -> NameValuePair:
        if metric_index < 0 or metric_index >= len(self.metric.metric_name):
            raise ValueError(f"metric_index should be in [0, {len(self.metric.metric_name)-1}].")
        main_metric = metric_data[metric_index]
        main_metric_name = self.metric.metric_name[metric_index]
        if average in [Average.MICRO, Average.MACRO]:
            name = f"{self.name}_{main_metric_name.capitalize()}_{average.capitalize()}_Avg"
            value = main_metric[average]
        elif average == Average.NONE and 0 <= category_index < len(self.category_names):
            name = f"{self.name}_{main_metric_name.capitalize()}_{self.category_names[category_index]}"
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
        num_metrics = len(self.metric.metric_name)
        return [{
            Average.MICRO: micro[i].item(),
            Average.MACRO: macro[i].item(),
            Average.NONE: per_category[i].tolist()
        } for i in range(num_metrics)]

    def format_for_log(self, metric_data, postfix=""):
        metrics_str = []
        for i, metric_name in enumerate(self.metric.metric_name):
            metrics_str.append(super().format_for_log(
                metric_data[i], f"{postfix}_{metric_name.capitalize()}"))
        fmt_str = "\n".join(metrics_str)
        return fmt_str

    def get_values_to_write(self, metric_data, postfix=""):
        scalars = []
        for i, metric_name in enumerate(self.metric.metric_name):
            scalars.extend(super().get_values_to_write(
                metric_data[i], f"{postfix}_{metric_name.capitalize()}"))
        return scalars


class DiceScoreMetric(CumulativeMetricUnreducedWrapper):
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
