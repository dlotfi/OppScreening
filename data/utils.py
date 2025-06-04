from .loader import GenericEvalDataLoader, GenericTrainDataLoader
from .shenzhen.loader import ShenzhenEvalDataLoader, ShenzhenTrainDataLoader


def get_train_loader(cfg, logger, seed, debug):
    if "Shenzhen_Hospital" in cfg.dataset.name:
        return ShenzhenTrainDataLoader(cfg, logger, seed, debug)
    elif "Generic" in cfg.dataset.name:
        return GenericTrainDataLoader(cfg, logger, seed, debug)
    else:
        raise ValueError(f"Unsupported dataset: {cfg.dataset.name}")


def get_eval_loader(cfg, logger, debug, **kwargs):
    if "Shenzhen_Hospital" in cfg.dataset.name:
        return ShenzhenEvalDataLoader(cfg, logger, debug, **kwargs)
    elif "Generic" in cfg.dataset.name:
        return GenericEvalDataLoader(cfg, logger, debug, **kwargs)
    else:
        raise ValueError(f"Unsupported dataset: {cfg.dataset.name}")
