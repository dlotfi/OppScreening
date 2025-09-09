from abc import ABC, abstractmethod
from typing import Sequence

from monai.metrics import CumulativeIterationMetric
from monai.utils import Average

from utils import NameValuePair
from .metric_base import MetricBase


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