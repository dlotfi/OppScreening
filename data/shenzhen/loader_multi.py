import os
from abc import ABC

import pandas as pd
import monai.transforms as mt

import data.transforms as t
from data.shenzhen.loader import ShenzhenBaseDataLoader
from data.utils import get_key, get_filename_from_data


class ShenzhenSegMultiLabelBaseDataLoader(ShenzhenBaseDataLoader, ABC):
    """
    Base class for data loaders for Multi-label Shenzhen dataset.
    In this class and all its subclasses, the masks are assumed to be binary and aligned with the image.
    """
    def __init__(self, cfg, logger, seed, debug, keep_meta, split):
        self.num_crop_rois = len(cfg.preprocess.crop_roi_name) \
            if isinstance(cfg.preprocess.crop_roi_name, list) \
            else 1 if cfg.preprocess.crop_roi_name else 0
        super().__init__(
            cfg=cfg,
            logger=logger,
            seed=seed,
            debug=debug,
            keep_meta=keep_meta,
            split=split
        )


    def _get_category_names(self):
        return {
            "CLS": ["Normal", "Pancreas Cancer"] if self.split_config.binary_category else self.cfg.dataset.categories,
            "SEG": self.cfg.dataset.roi_names
        }

    def _read_data_list(self):
        data_dir = self.cfg.dataset.data_dir
        metadata_path = self.cfg.dataset.metadata_path
        data_df = pd.read_csv(metadata_path, dtype={"ROIs": "string"})
        ct_dir = os.path.join(data_dir, self.cfg.dataset.ct_dir or "CTs")
        roi_dir = os.path.join(data_dir, self.cfg.dataset.roi_dir or "ROIs")
        image_postfix = self.cfg.dataset.image_postfix
        crop_roi_postfix = self.cfg.dataset.crop_roi_postfix or ""
        label_postfix = self.cfg.dataset.label_postfix or ""
        crop_roi_name = self.cfg.preprocess.crop_roi_name
        categories = self.cfg.dataset.categories
        binary_category = self.split_config.binary_category

        data = []
        for _, row in data_df.iterrows():
            if self.split != row["Split"]:
                continue
            if isinstance(image_postfix, list):
                image_path = [f'{ct_dir}/{row["ExaminationNo"]}{p}.nii.gz' for p in image_postfix]
            else:
                image_path = f'{ct_dir}/{row["ExaminationNo"]}{image_postfix or ""}.nii.gz'
            roi_path = [f'{roi_dir}/{row["ExaminationNo"]}{label_postfix}/{roi_name}.nii.gz'
                        for roi_name in self.cfg.dataset.roi_names]
            if isinstance(crop_roi_name, list):
                crop_roi_path = [f'{roi_dir}/{row["ExaminationNo"]}{crop_roi_postfix}/{n}.nii.gz' for n in crop_roi_name]
            elif crop_roi_name:
                crop_roi_path = f'{roi_dir}/{row["ExaminationNo"]}{crop_roi_postfix}/{crop_roi_name}.nii.gz'
            else:
                crop_roi_path = None
            data_item = {
                "image": image_path,
                "mask": roi_path,
                "crop_roi": crop_roi_path,
                "category": categories.index(row["Category"])
                    if not binary_category else int(categories.index(row["Category"]) > 0),
            }
            data.append(data_item)
        self._log_category_stats(data, self.category_names, self.logger)
        return data


class ShenzhenSegMultiLabelEvalDataLoader(ShenzhenSegMultiLabelBaseDataLoader):
    def __init__(self, cfg, logger, debug=False, keep_meta=False, split="TEST"):
        super().__init__(cfg, logger, seed=0, debug=debug, keep_meta=keep_meta, split=split)

    def _get_transforms(self):
        roi_keys = ['mask'] + (['crop_roi'] if self.num_crop_rois > 0 else [])
        keys = ['image'] + roi_keys

        transforms = [
            t.DefaultInitTransformsd(
                keys=keys,
                label_keys=roi_keys,
                spacing=self.cfg.preprocess.spacing,
                orientation=self.cfg.preprocess.orientation,
                resample_labels_to_match_images=False,  # They should have the same spacings
                image_only=not (self.debug or self.keep_meta),
                intensity_range=self.cfg.preprocess.intensity_range,
                zscore_normalize=self.cfg.preprocess.zscore_normalize,
                log_stats=self.logger.name if self.debug else False
            ),
            # DEBUGGING: Log image shape and path after loading
            mt.DataStatsd(
                keys='image', name=self.logger.name, prefix='Loaded Image',
                additional_info=get_filename_from_data,
                data_type=False, data_shape=True, value_range=False, data_value=False,
            ) if self.debug else None,
            # Crop the non-empty part of the image
            mt.CropForegroundd(keys=keys, source_key='image', allow_smaller=True),
            # Merge (union) all crop_rois if multiple are provided
            mt.LabelToMaskd(
                keys="crop_roi", select_labels=list(range(self.num_crop_rois)), merge_channels=True
            ) if self.num_crop_rois > 1 else None,
            # Crop the ROI (Pancreas and its surrounding area) if provided
            mt.CropForegroundd(
                keys=keys, source_key='crop_roi', margin=self.cfg.preprocess.crop_roi_margin or 0, allow_smaller=True
            ) if self.num_crop_rois > 0 else None,
            t.RenameItemsd(mappings={'category': 'label'}),
            # DEBUGGING: Save images and masks for debugging purposes
            t.SafeSaveImaged(
                keys=keys,
                output_dir=os.path.join(self.cfg.run_dir, "eval_saved_samples"),
                suffix=get_key
            ) if self.debug else None,
            t.DefaultFinalTransformsd(keys=['image', 'label', 'mask'], cleanup_keys=not self.debug)
        ]
        return transforms


class ShenzhenSegMultiLabelTrainDataLoader(ShenzhenSegMultiLabelBaseDataLoader):
    def __init__(self, cfg, logger, seed, debug=False):
        super().__init__(cfg, logger, seed=seed, debug=debug, keep_meta=False, split="TRAIN")

    def _get_transforms(self):
        roi_keys = ['mask'] + (['crop_roi'] if self.num_crop_rois > 0 else [])
        keys = ['image'] + roi_keys
        interpolation_mode = ['bilinear'] + ['nearest'] * (len(keys) - 1)

        transforms = [
            t.DefaultInitTransformsd(
                keys=keys,
                label_keys=roi_keys,
                spacing=self.cfg.preprocess.spacing,
                orientation=self.cfg.preprocess.orientation,
                resample_labels_to_match_images=False,  # They should have the same spacings
                image_only=not self.debug,
                intensity_range=self.cfg.preprocess.intensity_range,
                zscore_normalize=self.cfg.preprocess.zscore_normalize,
                # log_stats=logger.name if debug else False
            ),
            # DEBUGGING: Log image shape and path after loading
            mt.DataStatsd(
                keys='image', name=self.logger.name, prefix='Loaded Image',
                additional_info=get_filename_from_data,
                data_type=False, data_shape=True, value_range=False, data_value=False,
            ) if self.debug else None,
            # Crop the non-empty part of the image
            mt.CropForegroundd(keys=keys, source_key='image', allow_smaller=True),
            # DEBUGGING: Log image shape after cropping the foreground
            mt.DataStatsd(
                keys='image', name=self.logger.name, prefix='Cropped Foreground Image',
                data_type=False, data_shape=True, value_range=False, data_value=False,
            ) if self.debug else None,
            # Merge (union) all crop_rois if multiple are provided
            mt.LabelToMaskd(
                keys="crop_roi", select_labels=list(range(self.num_crop_rois)), merge_channels=True
            ) if self.num_crop_rois > 1 else None,
            # Crop the ROI (Pancreas and its surrounding area) if provided
            mt.CropForegroundd(
                keys=keys, source_key='crop_roi', margin=self.cfg.preprocess.crop_roi_margin or 0, allow_smaller=True
            ) if self.num_crop_rois > 0 else None,
            # DEBUGGING: Log image shape after cropping ROI
            mt.DataStatsd(
                keys='image', name=self.logger.name, prefix='Cropped ROI Image',
                data_type=False, data_shape=True, value_range=False, data_value=False,
            ) if self.num_crop_rois > 0 and self.debug else None,
            # Random patch sampling
            t.RandomPatchd(
                keys=keys,
                image_key='image',
                mask_key='mask',
                mask_key_index=self.cfg.train.patch_fg_class_index,
                patch_size=self.cfg.train.patch_size,
                patch_per_sample=self.cfg.train.patch_per_sample,
                patch_fg_num=self.cfg.train.patch_fg_num
            ),
            # Spatial Augmentations
            mt.RandAffined(
                keys=keys,
                rotate_range=(0.1, 0.1, 0.1),  # rotate each axis ±0.1 radians
                scale_range=(0.1, 0.1, 0.1),  # scale factor in [0.9, 1.1]
                shear_range=(0.1, 0.1, 0.1),  # shear each axis ±0.1 radians
                mode=interpolation_mode,
                padding_mode="border",
                prob=0.5,  # single probability for all affine transformations
            ),
            # mt.RandGridDistortiond(keys=keys, mode=interpolation_mode, distort_limit=0.02, prob=0.5),
            mt.RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
            mt.RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
            mt.RandFlipd(keys=keys, prob=0.5, spatial_axis=2),
            # Intensity Augmentations
            mt.RandAdjustContrastd(keys='image', gamma=(0.7, 1.5), prob=0.5),
            mt.RandShiftIntensityd(keys='image', offsets=0.05, prob=0.5),
            # mt.RandHistogramShiftd(keys='image', num_control_points=(3, 5), prob=0.5),
            mt.RandGaussianNoised(keys='image', mean=0, std=0.01, prob=0.5),
            mt.RandGaussianSmoothd(
                keys='image', sigma_x=(0, 0.5), sigma_y=(0, 0.5), sigma_z=(0, 0.5), prob=0.2),
            t.RenameItemsd(mappings={'category': 'label'}),
            # DEBUGGING: Save the images and masks for debugging purposes
            t.SafeSaveImaged(
                keys=keys,
                output_dir=os.path.join(self.cfg.run_dir, "train_saved_samples"),
                suffix=get_key
            ) if self.debug else None,
            t.DefaultFinalTransformsd(keys=['image', 'label', 'mask'], cleanup_keys=not self.debug)
        ]
        return transforms


def test_ShenzhenDataLoader():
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
            "categories": ["Normal", "PDAC", "Cystadenoma", "PNET", "SPT", "IPMN"],
            "roi_names": ["spleen", "kidney_right", "kidney_left", "gall_bladder", "esophagus", "liver", "stomach",
                          "aorta", "postcava", "portal_vein_and_splenic_vein", "pancreas", "adrenal_gland_right",
                          "adrenal_gland_left", "duodenum", "hepatic_vessel", "lung_right", "lung_left", "colon",
                          "intestine", "rectum", "bladder", "prostate", "femur_left", "femur_right", "celiac_truck",
                          "kidney_tumor", "liver_tumor", "pancreas_tumor", "hepatic_vessel_tumor", "lung_tumor",
                          "colon_tumor", "kidney_cyst"]
        },
        "preprocess": {
            "spacing": [1.25, 1.25, 1.25],
            "orientation": "RAS",
            "intensity_range": [-175, 250],
            "zscore_normalize": False,
            "crop_roi_name": "pancreas",
            "crop_roi_margin": 50
        },
        "train": {
            "binary_category": True,
            "batch_size": 1,
            "num_workers": 0,
            "cache_rate": 0.0,
            "patch_size": [64, 64, 64],
            "patch_per_sample": 4,
            "patch_fg_num": 2,
            "patch_fg_class_index": 27
        },
        "eval": {
            "binary_category": True,
            "num_workers": 0,
            "cache_rate": 0.0,
        }
    })

    logger = setup_logger(name="TestShenzhenDataLoader", output="runs/loader_log.txt", debug=True)
    train_loader = ShenzhenSegMultiLabelTrainDataLoader(cfg, logger, seed=0, debug=True)
    eval_loader = ShenzhenSegMultiLabelEvalDataLoader(cfg, logger, debug=True)
    print("Train data loader ....")
    with WorkflowProfiler(TraceObjectsOnly(train_loader.transforms)) as wp:
        for _ in train_loader:
            print(wp.get_times_summary_pd().to_string())
    print("Eval data loader ....")
    with WorkflowProfiler(TraceObjectsOnly(eval_loader.transforms)) as wp:
        for _ in eval_loader:
            print(wp.get_times_summary_pd().to_string())


if __name__ == "__main__":
    test_ShenzhenDataLoader()
