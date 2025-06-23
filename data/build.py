from .loader import GenericEvalDataLoader, GenericTrainDataLoader
from .shenzhen.loader import ShenzhenEvalDataLoader, ShenzhenTrainDataLoader, ShenzhenSegTrainDataLoader
from .trials.loader import TriALSEvalDataLoader, TriALSTrainDataLoader


def get_train_loader(cfg, logger, seed, debug, task=None):
    if "Shenzhen_Hospital" in cfg.dataset.name:
        if task == "segmentation":
            return ShenzhenSegTrainDataLoader(cfg, logger, seed, debug)
        else:
            return ShenzhenTrainDataLoader(cfg, logger, seed, debug)
    elif cfg.dataset.name == "TriALS":
        return TriALSTrainDataLoader(cfg, logger, seed, debug)
    elif cfg.dataset.name == "Generic":
        return GenericTrainDataLoader(cfg, logger, seed, debug)
    else:
        raise ValueError(f"Unsupported dataset: {cfg.dataset.name}")


def get_eval_loader(cfg, logger, debug, **kwargs):
    if "Shenzhen_Hospital" in cfg.dataset.name:
        return ShenzhenEvalDataLoader(cfg, logger, debug, **kwargs)
    elif cfg.dataset.name == "TriALS":
        return TriALSEvalDataLoader(cfg, logger, debug, **kwargs)
    elif cfg.dataset.name == "Generic":
        return GenericEvalDataLoader(cfg, logger, debug, **kwargs)
    else:
        raise ValueError(f"Unsupported dataset: {cfg.dataset.name}")
