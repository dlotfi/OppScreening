import os
from typing import List, Callable

import pandas as pd
import torch
import monai.transforms as mt
from monai.data import MetaTensor
from monai.utils import MetaKeys

from utils import get_filename_from_meta
from data.loader import PartitionedDataLoader
from data.shenzhen.transforms import MultiLabelToBinaryMaskd, FgBgThresholdToIndicesd, BinaryMaskToGlobalLabeld
from data.transforms import DefaultInitTransformsd, DefaultFinalTransformsd, RandomPatchd, SafeSaveImaged, RenameItemsd


def _read_data_list(data_dir: str, metadata_path: str, split: str, image_postfix: str,
                    category_id_mapper: Callable[[str], int], crop_roi: bool) -> List:
    data_df = pd.read_csv(metadata_path, dtype={"ROIs": "string"})
    data_df["ROIs"] = data_df["ROIs"].apply(lambda x: "" if pd.isna(x) else x)
    ct_dir = os.path.join(data_dir, "CTs")
    roi_dir = os.path.join(data_dir, "ROIs")
    crop_roi_dir = os.path.join(data_dir, "Crop_ROIs")
    image_postfix = image_postfix or ""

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
            "category": category_id_mapper(row["Category"]),
            "crop_roi": f'{crop_roi_dir}/{row["ExaminationNo"]}{image_postfix}.nii.gz' if crop_roi else None,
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


def _add_default_mask(data, missing_keys):
    for key in missing_keys:
        if key.startswith("roi_"):
            image = data["image"]
            meta = {MetaKeys.ORIGINAL_CHANNEL_DIM: float('nan')}
            data[key] = MetaTensor(torch.zeros_like(image), affine=image.affine, meta=meta)
        else:
            raise ValueError(f"{key} is missing")


def get_shenzhen_categories(categories, binary_category):
    return ["Normal", "Abnormal"] if binary_category else categories


class ShenzhenTrainDataLoader(PartitionedDataLoader):
    def __init__(self, cfg, logger, seed, debug=False):
        self.data_dir = cfg.dataset.data_dir
        self.metadata_path = cfg.dataset.metadata_path
        self.binary_category = cfg.train.binary_category
        self.category_names = get_shenzhen_categories(cfg.dataset.categories, self.binary_category)
        roi_keys = ['roi_a', 'roi_p', 'roi_d'] + (['crop_roi'] if cfg.preprocess.crop_roi else [])
        keys = ['image', 'mask'] + (roi_keys if debug else [])
        interpolation_mode = ['bilinear'] + ['nearest'] * (len(keys) - 1)
        transforms = [
            DefaultInitTransformsd(
                keys=['image'] + roi_keys,
                label_keys=roi_keys,
                spacing=cfg.preprocess.spacing,
                orientation=cfg.preprocess.orientation,
                missing_keys_handler=_add_default_mask,
                resample_labels_to_match_images=True,
                image_only=not debug,
                intensity_range=cfg.preprocess.intensity_range,
                zscore_normalize=cfg.preprocess.zscore_normalize,
                # log_stats=logger.name if debug else False
            ),
            # DEBUGGING: Log image shape and path after loading
            mt.DataStatsd(
                keys='image', name=logger.name, prefix='Loaded Image',
                additional_info=lambda x: get_filename_from_meta(x.meta),
                data_type=False, data_shape=True, value_range=False, data_value=False,
            ) if debug else None,
            # Ensemble ROIs into a single mask
            MultiLabelToBinaryMaskd(
                keys=['roi_a', 'roi_p', 'roi_d'],
                name='mask',
                valid_labels_key='valid_rois',
                soft_mask=True
            ),
            # Crop the non-empty part of the image
            mt.CropForegroundd(keys=keys, source_key='image', allow_smaller=True),
            # DEBUGGING: Log image shape after cropping the foreground
            mt.DataStatsd(
                keys='image', name=logger.name, prefix='Cropped Foreground Image',
                data_type=False, data_shape=True, value_range=False, data_value=False,
            ) if debug else None,
            # Crop the ROI (Pancreas and its surrounding area) if provided
            mt.CropForegroundd(
                keys=keys, source_key='crop_roi', margin=cfg.preprocess.crop_roi_margin or 0, allow_smaller=True
            ) if cfg.preprocess.crop_roi else None,
            # DEBUGGING: Log image shape after cropping ROI
            mt.DataStatsd(
                keys='image', name=logger.name, prefix='Cropped ROI Image',
                data_type=False, data_shape=True, value_range=False, data_value=False,
            ) if cfg.preprocess.crop_roi and debug else None,
            # Delete unused keys to save memory
            mt.DeleteItemsd(keys=roi_keys) if not debug else None,
            # Spatial augmentations that may add padding to the image or move part of the image out of the fov,
            # so better to be applied before random patch sampling.
            # Although having random transforms before FgBgThresholdToIndicesd, makes the caching less efficient.
            mt.RandAffined(
                keys=keys,
                rotate_range=(0.1, 0.1, 0.1),  # rotate each axis ±0.1 radians
                scale_range=(0.1, 0.1, 0.1),  # scale factor in [0.9, 1.1]
                shear_range=(0.1, 0.1, 0.1),  # shear each axis ±0.1 radians
                mode=interpolation_mode,
                padding_mode="border",
                prob=0.5,  # single probability for all affine transformations
            ),
            # mt.RandGridDistortiond(keys=keys, mode=interpolation_mode, distort_limit=0.02, prob=0.5),  # Computationally expensive
            # Find positions having the criteria as foreground and background
            FgBgThresholdToIndicesd(
                keys='mask',
                image_key='image',
                fg_postfix='_fg_indices',
                bg_postfix='_bg_indices',
                crop_size=cfg.train.patch_size,
                fg_threshold=cfg.train.patch_fg_threshold,
                bg_threshold=0.0
            ),
            # DEBUGGING: Log the foreground and background indices shapes
            mt.DataStatsd(
                keys=['mask_fg_indices', 'mask_bg_indices'], name=logger.name,
                prefix=['Foreground Indices', 'Background Indices'],
                data_type=False, data_shape=True, value_range=False, data_value=False
            ) if debug else None,
            # Random patch sampling
            RandomPatchd(
                keys=keys,
                image_key='image',
                # mask_key='mask',
                patch_size=cfg.train.patch_size,
                patch_per_sample=cfg.train.patch_per_sample,
                patch_fg_num=cfg.train.patch_fg_num,
                fg_indices_key='mask_fg_indices',
                bg_indices_key='mask_bg_indices'
            ),
            # Spatial and intensity augmentations that can be applied to patches, without any side effects
            mt.RandFlipd(keys=keys, spatial_axis=[0, 1, 2], prob=0.5),
            mt.RandAdjustContrastd(keys='image', gamma=(0.7, 1.5), prob=0.5),
            mt.RandShiftIntensityd(keys='image', offsets=0.05, prob=0.5),
            # mt.RandHistogramShiftd(keys='image', num_control_points=(3, 5), prob=0.5),
            mt.RandGaussianNoised(keys='image', mean=0, std=0.01, prob=0.5),
            mt.RandGaussianSmoothd(
                keys='image', sigma_x=(0, 0.5), sigma_y=(0, 0.5), sigma_z=(0, 0.5), prob=0.2),
            # DEBUGGING: Save the images and masks for debugging purposes
            SafeSaveImaged(
                keys=keys,
                output_dir=os.path.join(cfg.run_dir, "train_saved_samples"),
                add_key_suffix=True
            ) if debug else None,
            # Create a global label for each patch based on the mask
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
            category_id_mapper=lambda cat_name:
                cfg.dataset.categories.index(cat_name) if not self.binary_category else
                int(cfg.dataset.categories.index(cat_name) > 0),
            image_postfix=cfg.dataset.image_postfix,
            crop_roi=cfg.preprocess.crop_roi
        )
        _log_category_stats(data_list, self.category_names, logger)
        super().__init__(
            cfg.train, 
            data_list=data_list,
            transforms=transforms,
            seed=seed,
            logger=logger,
            shuffle=True,
            debug=debug
        )


class ShenzhenEvalDataLoader(PartitionedDataLoader):
    def __init__(self, cfg, logger, debug=False, keep_meta=False, split="TEST"):
        self.data_dir = cfg.dataset.data_dir
        self.metadata_path = cfg.dataset.metadata_path
        self.binary_category = cfg.eval.binary_category
        self.category_names = get_shenzhen_categories(cfg.dataset.categories, self.binary_category)
        roi_keys = ['roi_a', 'roi_p', 'roi_d'] + (['crop_roi'] if cfg.preprocess.crop_roi else [])
        keys = ['image', 'mask'] + (roi_keys if debug else [])
        transforms = [
            DefaultInitTransformsd(
                keys=['image'] + roi_keys,
                label_keys=roi_keys,
                spacing=cfg.preprocess.spacing,
                orientation=cfg.preprocess.orientation,
                missing_keys_handler=_add_default_mask,
                resample_labels_to_match_images=True,
                image_only=not (debug or keep_meta),
                intensity_range=cfg.preprocess.intensity_range,
                zscore_normalize=cfg.preprocess.zscore_normalize,
                log_stats=logger.name if debug else False
            ),
            # DEBUGGING: Log image shape and path after loading
            mt.DataStatsd(
                keys='image', name=logger.name, prefix='Loaded Image',
                additional_info=lambda x: get_filename_from_meta(x.meta),
                data_type=False, data_shape=True, value_range=False, data_value=False,
            ) if debug else None,
            # Ensemble ROIs into a single mask
            MultiLabelToBinaryMaskd(
                keys=['roi_a', 'roi_p', 'roi_d'],
                name='mask',
                valid_labels_key='valid_rois',
                soft_mask=True
            ),
            # Crop the non-empty part of the image
            mt.CropForegroundd(keys=keys, source_key='image', allow_smaller=True),
            # Crop the ROI (Pancreas and its surrounding area) if provided
            mt.CropForegroundd(
                keys=keys, source_key='crop_roi', margin=cfg.preprocess.crop_roi_margin or 0, allow_smaller=True
            ) if cfg.preprocess.crop_roi else None,
            # Delete unused keys to save memory
            mt.DeleteItemsd(keys=roi_keys) if not debug else None,
            # DEBUGGING: Save images and masks for debugging purposes
            SafeSaveImaged(
                keys=keys,
                output_dir=os.path.join(cfg.run_dir, "eval_saved_samples"),
                add_key_suffix=True
            ) if debug else None,
            RenameItemsd(mappings={'category': 'label'}),
            DefaultFinalTransformsd(keys=['image', 'label', 'mask'], cleanup_keys=not debug)
        ]
        data_list = _read_data_list(
            data_dir=self.data_dir,
            metadata_path=self.metadata_path,
            split=split,
            category_id_mapper=lambda cat_name:
                cfg.dataset.categories.index(cat_name) if not self.binary_category else
                int(cfg.dataset.categories.index(cat_name) > 0),
            image_postfix=cfg.dataset.image_postfix,
            crop_roi=cfg.preprocess.crop_roi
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
    import torch.multiprocessing as mp
    mp.set_sharing_strategy('file_system')

    # os.environ["MONAI_DEBUG"] = "True"
    cfg = DefaultEasyDict({
        "run_dir": "runs",
        "dataset": {
            "data_dir": "datasets/Shenzhen_Hospital",
            "metadata_path": "datasets/Shenzhen_Hospital/metadata4.csv",
            "categories": ["Normal", "PDAC", "Cystadenoma", "PNET", "SPT", "IPMN"]
        },
        "preprocess": {
            "spacing": (0.7, 0.7, 1.4),
            "orientation": "LPS",
            "intensity_range": (-175, 275),
            "zscore_normalize": True,
            "crop_roi": True,
            "crop_roi_margin": 50
        },
        "train": {
            "binary_category": True,
            "batch_size": 1,
            "num_workers": 0,
            "cache_rate": 0.0,
            "patch_size": (96, 96, 48),
            "patch_per_sample": 4,
            "patch_fg_num": 3,
            "patch_fg_threshold": 0.001,
        },
        "eval": {
            "binary_category": True,
            "num_workers": 0,
            "cache_rate": 0.0,
        }
    })

    logger = setup_logger(name="TestShenzhenDataLoader", output="runs/loader_log.txt", debug=True)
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
