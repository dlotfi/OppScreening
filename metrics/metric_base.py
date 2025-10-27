from abc import ABC, abstractmethod
from typing import overload

from utils import NameValuePair


class MetricBase(ABC):
    def __init__(self, name: str, **kwargs):
        self.name = name
        # Populate attributes with the provided kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)
        self.reset()

    @abstractmethod
    def reset(self):
        raise NotImplementedError

    @abstractmethod
    def aggregate(self):
        raise NotImplementedError

    @overload
    def accumulate(self, metric_data) -> None: ...
    @overload
    def accumulate(self, y_pred, y, **kwargs) -> None: ...

    @abstractmethod
    def accumulate(self, *args, **kwargs):
        # Subclasses implement one of the two shapes above.
        raise NotImplementedError

    def get_name_value(self, metric_data, **kwargs) -> NameValuePair:
        return NameValuePair(self.name, metric_data)

    def format_for_log(self, metric_data, postfix=""):
        return f"{self.name}{postfix}: {metric_data:.4f}"

    def get_values_to_write(self, metric_data, postfix=""):
        return [(f"{self.name}{postfix}", metric_data)]