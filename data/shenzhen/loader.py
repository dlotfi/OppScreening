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
from data.transforms import DefaultInitTransformsd, DefaultFinalTransformsd, RandomPatchd, SafeSaveImaged


def _read_data_list(data_dir: str, metadata_path: str, split: str, image_postfix: str,
                    all_categories_names: List[str], binary_category: bool) -> List:
    data_df = pd.read_csv(metadata_path, dtype={"ROIs": "string"})
    data_df["ROIs"] = data_df["ROIs"].apply(lambda x: "" if pd.isna(x) else x)
    ct_dir = os.path.join(data_dir, "CTs")
    roi_dir = os.path.join(data_dir, "ROIs")
    image_postfix = image_postfix or ""

    def category_id(category_name):
        cat_id = all_categories_names.index(category_name)
        return int(cat_id > 0) if binary_category else cat_id

    data = []
    for _, row in data_df.iterrows():
        if split != row["Split"]:
            continue
        assert row["ROIs"] or row["Category"] == "Normal", \
            f"ROIs not found for {row['ExaminationNo']}"
        data_item = {
            "image": f'{ct_dir}/{row["ExaminationNo"]}{image_postfix}.nii.gz',
            "roi_a": f'{roi_dir}/{row["ExaminationNo"]}A.nii.gz' if "A" in row["ROIs"] else None,
            "roi_p": f'{roi_dir}/{row["ExaminationNo"]}P.nii.gz' if "P" in row["ROIs"] else None,
            "roi_d": f'{roi_dir}/{row["ExaminationNo"]}D.nii.gz' if "D" in row["ROIs"] else None,
            "valid_rois": [phase in row["ROIs"] for phase in ("A", "P", "D")],
            "category": category_id(row["Category"])
        }
        data.append(data_item)
    return data


def _log_category_stats(data_list, category_names, logger):
    category_stats = {category: 0 for category in category_names}
    for data_item in data_list:
        category_stats[category_names[data_item["category"]]] += 1
    logger.info(f"Category Stats (" +
                ", ".join(f"{category}: {count}" for category, count in category_stats.items()) +
                ")")
    return category_stats


def _add_zero_mask_like_image(data, missing_keys):
    for key in missing_keys:
        if "roi_" not in key:
            continue
        image = data["image"]
        meta = {MetaKeys.ORIGINAL_CHANNEL_DIM: float('nan')}
        data[key] = MetaTensor(torch.zeros_like(image), affine=image.affine, meta=meta)


def get_shenzhen_categories(categories, binary_category):
    return ["Normal", "Abnormal"] if binary_category else categories


class ShenzhenTrainDataLoader(PartitionedDataLoader):
    def __init__(self, cfg, logger, seed, debug=False):
        self.data_dir = cfg.dataset.data_dir
        self.metadata_path = cfg.dataset.metadata_path
        self.binary_category = cfg.train.binary_category
        self.category_names = get_shenzhen_categories(cfg.dataset.categories, self.binary_category)
        keys = ['image', 'mask'] + (['roi_a', 'roi_p', 'roi_d'] if debug else [])
        interpolation_mode = ['bilinear', 'nearest'] + (['nearest'] * 3 if debug else [])
        transforms = [
            DefaultInitTransformsd(
                keys=['image', 'roi_a', 'roi_p', 'roi_d'],
                label_keys=['roi_a', 'roi_p', 'roi_d'],
                spacing=cfg.preprocess.spacing,
                orientation=cfg.preprocess.orientation,
                missing_keys_handler=_add_zero_mask_like_image,
                resample_labels_to_match_images=True,
                image_only=not debug,
                log_stats=logger.name if debug else False
            ),
            MultiLabelToBinaryMaskd(
                keys=['roi_a', 'roi_p', 'roi_d'],
                name='mask',
                valid_labels_key='valid_rois',
                base_meta_key='image',
                soft_mask=True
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
            RandomPatchd(
                keys=keys,
                image_key='image',
                patch_size=cfg.train.patch_size,
                patch_per_sample=cfg.train.patch_per_sample,
                patch_fg_num=cfg.train.patch_fg_num,
                fg_indices_key='mask_fg_indices',
                bg_indices_key='mask_bg_indices'
            ),
            # Random Augmentations
            # mt.RandFlipd(keys='image', spatial_axis=[0, 1, 2], prob=0.5),  # Not useful if lesion characteristics depend on orientation
            mt.RandRotated(keys=keys, mode=interpolation_mode, range_x=0.1, range_y=0.1, range_z=0.1, prob=0.5),
            mt.RandZoomd(keys=keys, mode=interpolation_mode, min_zoom=0.9, max_zoom=1.1, prob=0.5),
            mt.RandGridDistortiond(keys='image', distort_limit=0.02, prob=0.5),
            mt.RandAdjustContrastd(keys='image', gamma=(0.7, 1.5), prob=0.5),
            mt.RandShiftIntensityd(keys='image', offsets=0.05, prob=0.5),
            mt.RandHistogramShiftd(keys='image', num_control_points=3, prob=0.5),
            mt.RandGaussianNoised(keys='image', mean=0, std=0.01, prob=0.5),
            # mt.RandGaussianSmoothd(keys='image', sigma_x=(0.5, 1.5), prob=0.5),  # Not useful if lesions are very small
            # -------------------
            SafeSaveImaged(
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
            DefaultFinalTransformsd(keys=['image', 'label', 'mask'], cleanup_keys=not debug)
        ]
        data_list = _read_data_list(
            data_dir=self.data_dir,
            metadata_path=self.metadata_path,
            split="TRAIN",
            all_categories_names=cfg.dataset.categories,
            binary_category=self.binary_category,
            image_postfix=cfg.dataset.image_postfix
        )
        _log_category_stats(data_list, self.category_names, logger)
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
    def __init__(self, cfg, logger, debug=False, keep_meta=False, split="TEST"):
        self.data_dir = cfg.dataset.data_dir
        self.metadata_path = cfg.dataset.metadata_path
        self.binary_category = cfg.eval.binary_category
        self.category_names = get_shenzhen_categories(cfg.dataset.categories, self.binary_category)
        transforms = [
            DefaultInitTransformsd(
                keys=['image', 'roi_a', 'roi_p', 'roi_d'],
                label_keys=['roi_a', 'roi_p', 'roi_d'],
                spacing=cfg.preprocess.spacing,
                orientation=cfg.preprocess.orientation,
                missing_keys_handler=_add_zero_mask_like_image,
                resample_labels_to_match_images=True,
                image_only=not (debug or keep_meta),
                log_stats=logger.name if debug else False
            ),
            MultiLabelToBinaryMaskd(
                keys=['roi_a', 'roi_p', 'roi_d'],
                name='mask',
                valid_labels_key='valid_rois',
                base_meta_key='image',
                soft_mask=True
            ),
            # Delete unused keys to save memory
            mt.DeleteItemsd(keys=['roi_a', 'roi_p', 'roi_d']) if not debug else None,
            SafeSaveImaged(
                keys=['image', 'mask', 'roi_a', 'roi_p', 'roi_d'],
                output_dir=os.path.join(cfg.run_dir, "eval_saved_samples"),
            ) if debug else None,
            RenameItemsd(mappings={'category': 'label'}),
            DefaultFinalTransformsd(keys=['image', 'label', 'mask'], cleanup_keys=not debug)
        ]
        data_list = _read_data_list(
            data_dir=self.data_dir,
            metadata_path=self.metadata_path,
            split=split,
            all_categories_names=cfg.dataset.categories,
            binary_category=self.binary_category,
            image_postfix=cfg.dataset.image_postfix
        )
        _log_category_stats(data_list, self.category_names, logger)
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
    from utils import setup_logger, TraceObjectsOnly, DefaultEasyDict
    from monai.utils import WorkflowProfiler

    # os.environ["MONAI_DEBUG"] = "True"
    cfg = DefaultEasyDict({
        "run_dir": "runs",
        "dataset": {
            "data_dir": "datasets/Shenzhen_Hospital",
            "metadata_path": "datasets/Shenzhen_Hospital/metadata_debug.csv",
            "categories": ["Normal", "PDAC", "Cystadenoma", "PNET", "SPT", "IPMN", "Other"]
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
            "patch_fg_num": 3,
            "patch_fg_threshold": 0.01,
        },
        "eval": {
            "num_workers": 0,
            "cache_rate": 0.0,
        }
    })

    logger = setup_logger(name="TestShenzhenDataLoader", debug=True)
    train_loader = ShenzhenTrainDataLoader(cfg, logger, seed=0, debug=True)
    eval_loader = ShenzhenEvalDataLoader(cfg, logger, debug=True)
    print("Train data loader ....")
    with WorkflowProfiler(TraceObjectsOnly(train_loader.transforms)) as wp:
        for _ in train_loader:
            print(wp.get_times_summary_pd().to_string())
    print("Eval data loader ....")
    with WorkflowProfiler(TraceObjectsOnly(eval_loader.transforms)) as wp:
        for _ in eval_loader:
            print(wp.get_times_summary_pd().to_string())
