from abc import ABC, abstractmethod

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