from utils import Config
from .msd.loader import MedicalDecathlonSegEvalDataLoader
from .pants.loader_multi import PanTSSegTrainDataLoader, PanTSSegEvalDataLoader
from .prefetch import CudaPrefetcher
from .shenzhen.loader_dyn import ShenzhenClsEvalDataLoaderDyn, ShenzhenClsTrainDataLoaderDyn, \
    ShenzhenSegEvalDataLoaderDyn, ShenzhenSegTrainDataLoaderDyn
from .shenzhen.loader import ShenzhenSegEvalDataLoader, ShenzhenSegTrainDataLoader
from .shenzhen.loader_multi import ShenzhenSegMultiLabelTrainDataLoader, ShenzhenSegMultiLabelEvalDataLoader
from .trials.loader import TriALSSegEvalDataLoader, TriALSSegTrainDataLoader


def get_train_loader(cfg, logger, seed, device, debug, **kwargs):
    cfg = Config(cfg)
    loader = None
    if cfg.dataset.name == "Shenzhen_Hospital_Dynamic":
        if cfg.task == "Classification":
            loader = ShenzhenClsTrainDataLoaderDyn(cfg, logger, seed, debug, **kwargs)
        elif cfg.task == "Segmentation":
            loader = ShenzhenSegTrainDataLoaderDyn(cfg, logger, seed, debug, **kwargs)
    elif cfg.dataset.name == "Shenzhen_Hospital_MultiLabel" and cfg.task in {"Segmentation", "GAN"}:
            loader = ShenzhenSegMultiLabelTrainDataLoader(cfg, logger, seed, debug, **kwargs)
    elif cfg.dataset.name == "Shenzhen_Hospital" and cfg.task == "Segmentation":
            loader = ShenzhenSegTrainDataLoader(cfg, logger, seed, debug, **kwargs)
    elif cfg.dataset.name == "TriALS" and cfg.task == "Segmentation":
        loader = TriALSSegTrainDataLoader(cfg, logger, seed, debug, **kwargs)
    elif cfg.dataset.name == "PanTS" and cfg.task == "Segmentation":
        loader = PanTSSegTrainDataLoader(cfg, logger, seed, debug, **kwargs)
    if loader is not None:
        return CudaPrefetcher(loader, device) if cfg.train.prefetch_data else loader
    raise ValueError(f"Unsupported task: {cfg.task} or dataset: {cfg.dataset.name}. ")


def get_eval_loader(cfg, logger, device, debug, **kwargs):
    cfg = Config(cfg)
    loader = None
    if cfg.dataset.name == "Shenzhen_Hospital_Dynamic":
        if cfg.task == "Classification":
            loader = ShenzhenClsEvalDataLoaderDyn(cfg, logger, debug, **kwargs)
        elif cfg.task == "Segmentation":
            loader = ShenzhenSegEvalDataLoaderDyn(cfg, logger, debug, **kwargs)
    elif cfg.dataset.name == "Shenzhen_Hospital_MultiLabel" and cfg.task in {"Segmentation", "GAN"}:
            loader = ShenzhenSegMultiLabelEvalDataLoader(cfg, logger, debug, **kwargs)
    elif cfg.dataset.name == "Shenzhen_Hospital" and cfg.task == "Segmentation":
            loader = ShenzhenSegEvalDataLoader(cfg, logger, debug, **kwargs)
    elif cfg.dataset.name == "TriALS" and cfg.task == "Segmentation":
        loader = TriALSSegEvalDataLoader(cfg, logger, debug, **kwargs)
    elif cfg.dataset.name == "PanTS" and cfg.task == "Segmentation":
        loader = PanTSSegEvalDataLoader(cfg, logger, debug, **kwargs)
    elif cfg.dataset.name == "MedicalSegmentationDecathlon" and cfg.task == "Segmentation":
        loader = MedicalDecathlonSegEvalDataLoader(cfg, logger, debug, **kwargs)
    if loader is not None:
        return CudaPrefetcher(loader, device) if cfg.eval.prefetch_data else loader
    raise ValueError(f"Unsupported task: {cfg.task} or dataset: {cfg.dataset.name}. ")
