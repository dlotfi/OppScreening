import json
import os
from copy import deepcopy

from easydict import EasyDict

from .comm import is_main_process


class Config(EasyDict):
    def __init__(self, *args, default=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._default = default

        # Convert nested dictionaries to DefaultEasyDict recursively
        for key, value in self.items():
            if isinstance(value, dict):
                self[key] = Config(value, default=default)

    def __missing__(self, key):
        return self._default

    def __getattr__(self, key):
        # Prevent recursion issues with deepcopy
        if key.startswith('__') and key.endswith('__'):
            raise AttributeError(key)
        return self.get(key, self._default)

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls(default=self._default)
        memo[id(self)] = result
        for k, v in self.items():
            result[deepcopy(k, memo)] = deepcopy(v, memo)
        return result

    def pop(self, key, *args):
        """Override pop to handle missing keys correctly."""
        if len(args) > 1:
            raise TypeError(f"pop expected at most 2 arguments, got {len(args) + 1}")
        if key in self:
            delattr(self, key)
            return dict.pop(self, key)
        elif args:
            return args[0]
        else:
            raise KeyError(key)

    def to_dict(self):
        """Return a JSON-serializable dictionary without the _default key."""

        def _convert(o):
            if isinstance(o, Config):
                return o.to_dict()
            if isinstance(o, (list, tuple)):
                return [_convert(v) for v in o]
            return o

        result = {}
        for key, value in self.items():
            if key == '_default' or callable(value):
                continue
            result[key] = _convert(value)
        return result


def _override_nested_config(config, opts):
    for opt in opts:
        if '=' in opt:
            path_str, value_str = opt.split('=', 1)
            keys = path_str.split('.')
            d = config
            for k in keys[:-1]:
                if k not in d or not isinstance(d[k], dict):
                    d[k] = {}
                d = d[k]
            try:
                d[keys[-1]] = json.loads(value_str)
            except json.JSONDecodeError:
                d[keys[-1]] = value_str
    return config


def load_config(config_file, opts):
    with open(config_file, 'r') as f:
        config = json.load(f)
    if opts:
        config = _override_nested_config(config, opts)
    cfg = Config(config, default=None)
    if cfg.run_dir is None:
        config_name = os.path.splitext(os.path.basename(config_file))[0]
        cfg.run_dir = os.path.join('runs', cfg.dataset.name, config_name)
    if is_main_process():
        if os.path.exists(cfg.run_dir) and not cfg.run_dir.endswith('_debug'):
            raise FileExistsError("Run directory already exists")
        os.makedirs(cfg.run_dir, exist_ok=True)
        with open(os.path.join(cfg.run_dir, 'config.json'), 'w') as f:
            json.dump(cfg.to_dict(), f, indent=4)
    return cfg
