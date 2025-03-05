from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
import torch
from monai.metrics import CumulativeIterationMetric, ROCAUCMetric, ConfusionMatrixMetric
from monai.utils import Average, MetricReduction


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

    def get_value(self, metric_data):
        return metric_data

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


class CumulativeMetricUnreducedWrapper(CumulativeMetricWrapper):
    def __init__(self, metric: CumulativeIterationMetric, name: str,
                 category_names: Sequence[str], require_binarized_pred: bool = True):
        self.category_names = category_names
        super().__init__(metric, name, require_binarized_pred)

    @classmethod
    def average(cls, metric_data):
        # macro-average of the categories
        if isinstance(metric_data, (list, np.ndarray)):
            return np.nanmean(metric_data)
        elif isinstance(metric_data, torch.Tensor):
            return metric_data.nanmean().item()
        else:
            return metric_data

    def get_value(self, metric_data):
        return self.average(metric_data)

    def format_for_log(self, metric_data, postfix=""):
        fmt_str = f"{self.name}{postfix}_Avg: {self.average(metric_data):.4f}"
        assert len(metric_data) == len(self.category_names), \
            "Number of categories should match the number of metric values."
        cats_str = []
        for i, category_name in enumerate(self.category_names):
            cats_str.append(f"{category_name}: {metric_data[i]:.4f}")
        fmt_str += " (" + ", ".join(cats_str) + ")"
        return fmt_str

    def get_values_to_write(self, metric_data, postfix=""):
        scalars = [(f"{self.name}{postfix}_Avg", self.average(metric_data))]
        assert len(metric_data) == len(self.category_names), \
            "Number of categories should match the number of metric values."
        for i, category_name in enumerate(self.category_names):
            scalars.append((f"{self.name}{postfix}_{category_name}", metric_data[i]))
        return scalars


class AUROCMetric(CumulativeMetricUnreducedWrapper):
    def __init__(self, name: str, category_names: Sequence[str]):
        super().__init__(ROCAUCMetric(average=Average.NONE), name=name,
                         category_names=category_names, require_binarized_pred=False)


class ConfMatMetric(CumulativeMetricUnreducedWrapper):
    def __init__(self, name: str, category_names: Sequence[str],
                 metric_name: Sequence[str] | str = "accuracy"):
        super().__init__(ConfusionMatrixMetric(metric_name=metric_name, reduction=MetricReduction.MEAN_BATCH),
                         name=name, category_names=category_names, require_binarized_pred=True)

    def get_value(self, metric_data):
        return self.average(metric_data[0])  # macro-average for the first metric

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
