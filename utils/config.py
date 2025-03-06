import json
import os

from easydict import EasyDict

from .comm import is_main_process


def load_config(config_file):
    with open(config_file, 'r') as f:
        config = json.load(f)
    cfg = EasyDict(config)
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
            json.dump(cfg, f, indent=4)
    return cfg
