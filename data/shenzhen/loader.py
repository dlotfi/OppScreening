import os
from typing import List

import pandas as pd
import torch
import monai.transforms as mt
from monai.data import MetaTensor
from monai.utils import MetaKeys

from data.loader import PartitionedDataLoader
from data.shenzhen.transforms import MultiLabelToBinaryMaskd, RenameItemsd, \
    FgBgThresholdToIndicesd, BinaryMaskToGlobalLabeld
from data.transforms import DefaultInitTransformd, DefaultFinalTransformd, RandomPatchTransformd, SaveTransformd

SHENZHEN_PANCREAS_CLASSES = {
    "Normal": 0,
    "PDAC": 1,
    "Cystadenoma": 2,
    "PNET": 3,
    "SPT": 4,
    "IPMN": 5,
    "Other": 6
}


def _read_data_list(data_dir, metadata_path, split) -> List:
    data_df = pd.read_csv(metadata_path, dtype={"ROIs": "string"})
    data_df["ROIs"] = data_df["ROIs"].apply(lambda x: "" if pd.isna(x) else x)
    ct_dir = os.path.join(data_dir, "CTs")
    roi_dir = os.path.join(data_dir, "ROIs")
    data = []
    for _, row in data_df.iterrows():
        if split != row["Split"]:
            continue
        assert row["ROIs"] or row["Category"] == "Normal", \
            f"ROIs not found for {row['ExaminationNo']}"
        data_item = {
            "image": f'{ct_dir}/{row["ExaminationNo"]}.nii.gz',
            "roi_a": f'{roi_dir}/{row["ExaminationNo"]}A.nii.gz' if "A" in row["ROIs"] else None,
            "roi_p": f'{roi_dir}/{row["ExaminationNo"]}P.nii.gz' if "P" in row["ROIs"] else None,
            "roi_d": f'{roi_dir}/{row["ExaminationNo"]}D.nii.gz' if "D" in row["ROIs"] else None,
            "valid_rois": [phase in row["ROIs"] for phase in ("A", "P", "D")],
            "category": SHENZHEN_PANCREAS_CLASSES[row["Category"]]
        }
        data.append(data_item)
    return data


def _add_zero_mask_like_image(data, missing_keys):
    for key in missing_keys:
        if "roi_" not in key:
            continue
        image = data["image"]
        meta = {MetaKeys.ORIGINAL_CHANNEL_DIM: float('nan')}
        data[key] = MetaTensor(torch.zeros_like(image), affine=image.affine, meta=meta)


class ShenzhenTrainDataLoader(PartitionedDataLoader):
    def __init__(self, cfg, logger, seed, debug=False):
        self.data_dir = cfg.dataset.data_dir
        self.metadata_path = cfg.dataset.metadata_path
        keys = ['image', 'mask'] + (['roi_a', 'roi_p', 'roi_d'] if debug else [])
        interpolation_mode = ['bilinear', 'nearest'] + (['nearest'] * 3 if debug else [])
        transforms = [
            DefaultInitTransformd(
                keys=['image', 'roi_a', 'roi_p', 'roi_d'],
                label_keys=['roi_a', 'roi_p', 'roi_d'],
                spacing=cfg.preprocess.spacing,
                orientation=cfg.preprocess.orientation,
                missing_keys_handler=_add_zero_mask_like_image,
                resample_labels_to_match_images=True,
                lazy=True,
                image_only=not debug
            ),
            MultiLabelToBinaryMaskd(
                keys=['roi_a', 'roi_p', 'roi_d'],
                name='mask',
                valid_labels_key='valid_rois',
            ),
            # Delete unused keys to save memory
            mt.DeleteItemsd(keys=['roi_a', 'roi_p', 'roi_d']) if not debug else None,
            FgBgThresholdToIndicesd(
                keys='mask',
                image_key='image',
                fg_postfix='_fg_indices',
                bg_postfix='_bg_indices',
                crop_size=cfg.train.patch_size,
                fg_threshold=cfg.train.patch_fg_threshold,
                bg_threshold=0.0
            ),
            # Random Patch Sampling
            RandomPatchTransformd(
                keys=keys,
                image_key='image',
                patch_size=cfg.train.patch_size,
                pos_ratio=cfg.train.pos_ratio,
                patch_per_sample=cfg.train.patch_per_sample,
                fg_indices_key='mask_fg_indices',
                bg_indices_key='mask_bg_indices'
            ),
            # Random Augmentations
            # mt.RandFlipd(keys='image', spatial_axis=[0, 1, 2], prob=0.5),  # Not useful if lesion characteristics depend on orientation
            mt.RandRotated(keys=keys, mode=interpolation_mode, range_x=0.1, range_y=0.1, range_z=0.1, prob=0.5),
            mt.RandZoomd(keys=keys, mode=interpolation_mode, min_zoom=0.9, max_zoom=1.1, prob=0.5),
            mt.RandGridDistortiond(keys='image', prob=0.5, distort_limit=0.02),
            mt.RandAdjustContrastd(keys='image', gamma=(0.7, 1.5), prob=0.5),
            mt.RandShiftIntensityd(keys='image', offsets=0.05, prob=0.5),
            mt.RandHistogramShiftd(keys='image', num_control_points=3, prob=0.5),
            mt.RandGaussianNoised(keys='image', mean=0, std=0.01, prob=0.5),
            # mt.RandGaussianSmoothd(keys='image', sigma_x=(0.5, 1.5), prob=0.5),  # Not useful if lesions are very small
            # -------------------
            SaveTransformd(
                keys=keys,
                output_dir=os.path.join(cfg.run_dir, "train_saved_samples"),
            ) if debug else None,
            BinaryMaskToGlobalLabeld(
                keys='mask',
                output_postfix='_label',
                threshold=cfg.train.patch_fg_threshold,
                category_key='category'
            ),
            RenameItemsd(mappings={'mask_label': 'label'}),
            mt.SelectItemsd(keys=['image', 'label', 'mask']) if not debug else None,
            DefaultFinalTransformd(keys=['image', 'label', 'mask'])
        ]
        data_list = _read_data_list(self.data_dir, self.metadata_path, "TRAIN")
        super().__init__(
            cfg.train, 
            data_list=data_list,
            transforms=transforms,
            seed=seed,
            logger=logger,
            shuffle=False,
            debug=debug
        )


class ShenzhenEvalDataLoader(PartitionedDataLoader):
    CATEGORY_NAMES = list(SHENZHEN_PANCREAS_CLASSES.keys())

    def __init__(self, cfg, logger, debug=False, test_eval=False):
        self.data_dir = cfg.dataset.data_dir
        self.metadata_path = cfg.dataset.metadata_path
        transforms = [
            DefaultInitTransformd(
                keys=['image', 'roi_a', 'roi_p', 'roi_d'],
                label_keys=['roi_a', 'roi_p', 'roi_d'],
                spacing=cfg.preprocess.spacing,
                orientation=cfg.preprocess.orientation,
                missing_keys_handler=_add_zero_mask_like_image,
                resample_labels_to_match_images=True,
                lazy=True,
                image_only=not debug
            ),
            MultiLabelToBinaryMaskd(
                keys=['roi_a', 'roi_p', 'roi_d'],
                name='mask',
                valid_labels_key='valid_rois',
            ),
            # Delete unused keys to save memory
            mt.DeleteItemsd(keys=['roi_a', 'roi_p', 'roi_d']) if not debug else None,
            SaveTransformd(
                keys=['image', 'mask', 'roi_a', 'roi_p', 'roi_d'],
                output_dir=os.path.join(cfg.run_dir, "eval_saved_samples"),
            ) if debug else None,
            BinaryMaskToGlobalLabeld(
                keys='mask',
                output_postfix='_label',
                threshold=cfg.eval.patch_fg_threshold,
                category_key='category'
            ),
            RenameItemsd(mappings={'mask_label': 'label'}),
            mt.SelectItemsd(keys=['image', 'label', 'mask']) if not debug else None,
            DefaultFinalTransformd(keys=['image', 'label', 'mask'])
        ]
        data_list = _read_data_list(self.data_dir, self.metadata_path, ["VAL", "TEST"][test_eval])
        super().__init__(
            cfg.eval,
            data_list=data_list,
            transforms=transforms,
            seed=0,
            logger=logger,
            shuffle=False,
            debug=debug
        )


if __name__ == "__main__":
    from utils.logging import setup_logger
    from easydict import EasyDict
    from monai.utils import WorkflowProfiler

    class TraceObjectsOnly:
        def __init__(self, objects):
            self.objects = objects

        def __call__(self, frame):
            self_obj = frame.f_locals.get("self", None)
            return frame.f_code.co_name == "__call__" and self_obj in self.objects

    os.environ["MONAI_DEBUG"] = "True"
    cfg = EasyDict({
        "run_dir": "runs",
        "dataset": {
            "data_dir": "datasets/Shenzhen_Hospital",
            "metadata_path": "datasets/Shenzhen_Hospital/metadata.csv"
        },
        "preprocess": {
            "spacing": (0.8, 0.8, 0.8),
            "orientation": "LPS",
        },
        "train": {
            "batch_size": 1,
            "num_workers": 0,
            "cache_rate": 0.0,
            "patch_size": (48, 48, 48),
            "patch_per_sample": 4,
            "patch_fg_threshold": 0.01,
            "pos_ratio": 0.75,
        },
        "eval": {
            "batch_size": 1,
            "num_workers": 0,
            "cache_rate": 0.0,
            "patch_fg_threshold": 0.01,
        }
    })

    logger = setup_logger()
    train_loader = ShenzhenTrainDataLoader(cfg, logger, seed=0, debug=False)
    eval_loader = ShenzhenEvalDataLoader(cfg, logger, debug=False)
    print("Train data loader ....")
    with WorkflowProfiler(TraceObjectsOnly(train_loader.transforms)) as wp:
        for data in train_loader:
            print(wp.get_times_summary_pd().to_string())
    print("Eval data loader ....")
    with WorkflowProfiler(TraceObjectsOnly(eval_loader.transforms)) as wp:
        for data in eval_loader:
            print(wp.get_times_summary_pd().to_string())
