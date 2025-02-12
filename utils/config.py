import os
import importlib


def load_config(config_file):
    assert config_file.startswith('configs/'), 'config file setting must start with configs/'
    temp_config_name = os.path.basename(config_file)
    temp_module_name = os.path.splitext(temp_config_name)[0]
    config = importlib.import_module("configs.%s" % temp_module_name)
    cfg = config.config
    if cfg.run_dir is None:
        cfg.run_dir = os.path.join('runs', cfg.dataset_name, temp_module_name)
    c = 1
    run_dir = cfg.run_dir
    while os.path.exists(run_dir):
        run_dir = cfg.run_dir + f"_{c}"
        c += 1
    cfg.run_dir = run_dir
    return cfg
