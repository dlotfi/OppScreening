import os
from abc import ABC

import pandas as pd
import monai.transforms as mt
import torch
from monai.data import load_decathlon_datalist

import data.transforms as t
from data.augmentations import Augmentationsd
from data.loader import PartitionedDataLoader
from utils import ensure_sequence


class MedicalDecathlonBaseDataLoader(PartitionedDataLoader, ABC):
    """
    Base class for data loaders for Medical Segmentation Decathlon dataset (multi-class).
    """
    def __init__(self, cfg, logger, seed, debug, keep_meta, split):
        self.split = split
        self.keep_meta = keep_meta
        split_config = cfg.train if split == "TRAIN" else cfg.eval
        super().__init__(
            cfg=cfg,
            split_config=split_config,
            seed=seed,
            logger=logger,
            shuffle=(split == "TRAIN"),
            debug=debug
        )

    def _get_category_names(self):
        return {
            "CLS": ["Normal", "Pancreas Cancer"],
            "SEG": self.cfg.dataset.roi_names,
        }

    def _read_data_list(self):
        data_dir = self.cfg.dataset.data_dir
        metadata_path = self.cfg.dataset.metadata_path
        data_list_key = ["training", "validation", "test"][["TRAIN", "VAL", "TEST"].index(self.split)]
        data_list = load_decathlon_datalist(metadata_path, True, data_list_key, base_dir=data_dir)

        data = []
        for item in data_list:
            data_item = {
                "image": item["image"],
                "category": 1
            }
            if "label" in item:
                data_item["mask"] = item["label"]
            else:
                self.has_mask = False
            data.append(data_item)
        return data


class MedicalDecathlonSegEvalDataLoader(MedicalDecathlonBaseDataLoader):
    def __init__(self, cfg, logger, debug=False, keep_meta=False, split="TEST"):
        super().__init__(cfg, logger, seed=0, debug=debug, keep_meta=keep_meta, split=split)

    def _get_transforms(self):
        image_key = ['image']
        mask_key = ['mask'] if self.has_mask else []

        transforms = [
            # DEBUGGING: Log image path
            t.LogFileNamed(keys=image_key, name=self.logger.name, prefix='Loading Image', enabled=self.debug),
            t.DefaultInitTransformsd(
                keys=image_key + mask_key,
                label_keys=mask_key,
                spacing=self.cfg.preprocess.spacing,
                orientation=self.cfg.preprocess.orientation,
                resample_labels_to_match_images=False,  # They should have the same spacings
                image_only=not (self.debug or self.keep_meta),
                intensity_range=self.cfg.preprocess.intensity_range,
                zscore_normalize=self.cfg.preprocess.zscore_normalize,
                log_stats=self.logger.name if self.debug else False
            ),
            # DEBUGGING: Log image shape after loading
            t.LogShaped(keys=image_key, name=self.logger.name, prefix='Loaded Image', enabled=self.debug),
            # Crop the non-empty part of the image
            mt.CropForegroundd(keys=image_key + mask_key, source_key=image_key[0], allow_smaller=True),
            # Pad if smaller than min_size
            mt.SpatialPadd(
                keys=image_key + mask_key, spatial_size=self.cfg.preprocess.min_size, mode='constant'
            ) if self.cfg.preprocess.min_size else None,
            t.RenameItemsd(mappings={'category': 'label'}),
            # DEBUGGING: Save images and masks for debugging purposes
            t.SafeSaveImaged(
                keys=image_key + mask_key, output_dir=os.path.join(self.cfg.run_dir, "eval_saved_samples")
            ) if self.debug else None,
            t.DefaultFinalTransformsd(keys=image_key + mask_key + ['label'], cleanup_keys=not self.debug)
        ]
        return transforms


def test_MedicalDecathlonDataLoader():
    from utils import setup_logger, TraceObjectsOnly
    from monai.utils import WorkflowProfiler
    import torch.multiprocessing as mp
    mp.set_sharing_strategy('file_system')

    # os.environ["MONAI_DEBUG"] = "True"
    cfg = {
        "run_dir": "runs",
        "dataset": {
            "data_dir": "datasets/Task07_Pancreas",
            "metadata_path": "datasets/Task07_Pancreas/dataset.json",
            "roi_names": ["background", "pancreas", "cancer"]
        },
        "preprocess": {
            "spacing": [1.25, 1.25, 1.25],
            "orientation": "RAS",
            "intensity_range": [-175, 250],
            "zscore_normalize": False,
            "crop_roi_name": "pancreas",
            "crop_roi_margin": 50,
            "min_size": [64, 64, 64]
        },
        "eval": {
            "num_workers": 0
        }
    }

    logger = setup_logger(name="TestShenzhenDataLoader", output="runs/loader_log.txt", debug=True)
    eval_loader = MedicalDecathlonSegEvalDataLoader(cfg, logger, debug=True)
    print("Eval data loader ....")
    with WorkflowProfiler(TraceObjectsOnly(eval_loader.transforms)) as wp:
        for _ in eval_loader:
            print(wp.get_times_summary_pd().to_string())


if __name__ == "__main__":
    test_MedicalDecathlonDataLoader()
