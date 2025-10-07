from utils import Config
from .pants.loader import PanTSSegTrainDataLoader, PanTSSegEvalDataLoader
from .shenzhen.loader_dyn import ShenzhenClsEvalDataLoaderDyn, ShenzhenClsTrainDataLoaderDyn, \
    ShenzhenSegEvalDataLoaderDyn, ShenzhenSegTrainDataLoaderDyn
from .shenzhen.loader import ShenzhenSegEvalDataLoader, ShenzhenSegTrainDataLoader
from .shenzhen.loader_multi import ShenzhenSegMultiLabelTrainDataLoader, ShenzhenSegMultiLabelEvalDataLoader
from .trials.loader import TriALSSegEvalDataLoader, TriALSSegTrainDataLoader


def get_train_loader(cfg, logger, seed, debug, **kwargs):
    cfg = Config(cfg)
    if cfg.dataset.name == "Shenzhen_Hospital_Dynamic":
        if cfg.task == "Classification":
            return ShenzhenClsTrainDataLoaderDyn(cfg, logger, seed, debug, **kwargs)
        elif cfg.task == "Segmentation":
            return ShenzhenSegTrainDataLoaderDyn(cfg, logger, seed, debug, **kwargs)
    if cfg.dataset.name == "Shenzhen_Hospital_MultiLabel" and cfg.task in {"Segmentation", "GAN"}:
            return ShenzhenSegMultiLabelTrainDataLoader(cfg, logger, seed, debug, **kwargs)
    if cfg.dataset.name == "Shenzhen_Hospital" and cfg.task == "Segmentation":
            return ShenzhenSegTrainDataLoader(cfg, logger, seed, debug, **kwargs)
    if cfg.dataset.name == "TriALS" and cfg.task == "Segmentation":
        return TriALSSegTrainDataLoader(cfg, logger, seed, debug, **kwargs)
    if cfg.dataset.name == "PanTS" and cfg.task == "Segmentation":
        return PanTSSegTrainDataLoader(cfg, logger, seed, debug, **kwargs)
    raise ValueError(f"Unsupported task: {cfg.task} or dataset: {cfg.dataset.name}. ")


def get_eval_loader(cfg, logger, debug, **kwargs):
    cfg = Config(cfg)
    if cfg.dataset.name == "Shenzhen_Hospital_Dynamic":
        if cfg.task == "Classification":
            return ShenzhenClsEvalDataLoaderDyn(cfg, logger, debug, **kwargs)
        elif cfg.task == "Segmentation":
            return ShenzhenSegEvalDataLoaderDyn(cfg, logger, debug, **kwargs)
    if cfg.dataset.name == "Shenzhen_Hospital_MultiLabel" and cfg.task in {"Segmentation", "GAN"}:
            return ShenzhenSegMultiLabelEvalDataLoader(cfg, logger, debug, **kwargs)
    if cfg.dataset.name == "Shenzhen_Hospital" and cfg.task == "Segmentation":
            return ShenzhenSegEvalDataLoader(cfg, logger, debug, **kwargs)
    if cfg.dataset.name == "TriALS" and cfg.task == "Segmentation":
        return TriALSSegEvalDataLoader(cfg, logger, debug, **kwargs)
    if cfg.dataset.name == "PanTS" and cfg.task == "Segmentation":
        return PanTSSegEvalDataLoader(cfg, logger, debug, **kwargs)
    raise ValueError(f"Unsupported task: {cfg.task} or dataset: {cfg.dataset.name}. ")
