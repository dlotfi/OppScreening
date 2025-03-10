import json
import os

from easydict import EasyDict

from .comm import is_main_process


class DefaultEasyDict(EasyDict):
    def __init__(self, *args, default=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._default = default

        # Convert nested dictionaries to DefaultEasyDict recursively
        for key, value in self.items():
            if isinstance(value, dict):
                self[key] = DefaultEasyDict(value, default=default)

    def __missing__(self, key):
        return self._default

    def __getattr__(self, key):
        return self.get(key, self._default)

    def to_dict(self):
        """Return a JSON-serializable dictionary without the _default key."""
        result = {}
        for key, value in self.items():
            if key not in {'_default', 'to_dict'}:
                if isinstance(value, DefaultEasyDict):
                    result[key] = value.to_dict()
                else:
                    result[key] = value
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
    cfg = DefaultEasyDict(config, default=None)
    if cfg.run_dir is None:
        config_name = os.path.splitext(os.path.basename(config_file))[0]
        cfg.run_dir = os.path.join('runs', cfg.dataset.name, config_name)
    c = 1
    run_dir = cfg.run_dir
    while os.path.exists(run_dir):
        run_dir = cfg.run_dir + f"_{c}"
        c += 1
    cfg.run_dir = run_dir
    if is_main_process():
        os.makedirs(cfg.run_dir, exist_ok=True)
        with open(os.path.join(cfg.run_dir, 'config.json'), 'w') as f:
            json.dump(cfg.to_dict(), f, indent=4)
    return cfg
