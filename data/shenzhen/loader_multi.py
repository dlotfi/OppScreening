import os
from abc import ABC

import pandas as pd
import monai.transforms as mt

import data.transforms as t
from data.augmentations import Augmentationsd
from data.shenzhen.common import get_dataset_categories
from data.shenzhen.loader import ShenzhenBaseDataLoader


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
        category_names = get_dataset_categories(self.cfg, self.split_config.binary_category)
        category_names["SEG"] = self.cfg.dataset.roi_names
        return category_names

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
            if self.split_config.split != row["Split"]:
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
        return data


class ShenzhenSegMultiLabelEvalDataLoader(ShenzhenSegMultiLabelBaseDataLoader):
    def __init__(self, cfg, logger, debug=False, keep_meta=False, split="eval"):
        super().__init__(cfg, logger, seed=0, debug=debug, keep_meta=keep_meta, split=split)

    def _get_transforms(self):
        image_key = ['image']
        mask_key = ['mask']
        crop_roi_key = ['crop_roi'] if self.num_crop_rois > 0 else []

        transforms = [
            # DEBUGGING: Log image path
            t.LogFileNamed(keys=image_key, name=self.logger.name, prefix='Loading Image') if self.debug else None,
            t.DefaultInitTransformsd(
                keys=image_key + mask_key + crop_roi_key,
                label_keys=mask_key + crop_roi_key,
                spacing=self.cfg.preprocess.spacing,
                orientation=self.cfg.preprocess.orientation,
                resample_labels_to_match_images=False,  # They should have the same spacings
                image_only=not (self.debug or self.keep_meta),
                intensity_range=self.cfg.preprocess.intensity_range,
                zscore_normalize=self.cfg.preprocess.zscore_normalize,
                log_stats=self.logger.name if self.debug else False
            ),
            # DEBUGGING: Log image shape after loading
            t.LogShaped(keys=image_key, name=self.logger.name, prefix='Loaded Image') if self.debug else None,
            # Crop the non-empty part of the image
            mt.CropForegroundd(keys=image_key + mask_key + crop_roi_key, source_key=image_key[0], allow_smaller=True),
            # Crop the ROI (Pancreas and its surrounding area) if provided
            t.StaticCompose([
                # Merge (union) all crop_rois if multiple are provided
                t.MergeChannelsd(keys=crop_roi_key, num_channels=self.num_crop_rois),
                mt.CropForegroundd(keys=image_key + mask_key, source_key=crop_roi_key[0],
                                   margin=self.cfg.preprocess.crop_roi_margin or 0, allow_smaller=True),
                mt.DeleteItemsd(keys=crop_roi_key),  # Memory cleanup
            ]) if self.num_crop_rois > 0 else None,
            t.RenameItemsd(mappings={'category': 'label'}),
            # DEBUGGING: Save images and masks for debugging purposes
            t.SafeSaveImaged(
                keys=image_key + mask_key, output_dir=os.path.join(self.cfg.run_dir, "eval_saved_samples")
            ) if self.debug else None,
            t.DefaultFinalTransformsd(keys=image_key + mask_key + ['label'], cleanup_keys=not self.debug)
        ]
        return transforms


class ShenzhenSegMultiLabelTrainDataLoader(ShenzhenSegMultiLabelBaseDataLoader):
    def __init__(self, cfg, logger, seed, debug=False, split="train"):
        super().__init__(cfg, logger, seed=seed, debug=debug, keep_meta=False, split=split)

    def _get_transforms(self):
        image_key = ['image']
        mask_key = ['mask']
        crop_roi_key = ['crop_roi'] if self.num_crop_rois > 0 else []

        transforms = [
            # DEBUGGING: Log image path
            t.LogFileNamed(keys=image_key, name=self.logger.name, prefix='Loading Image') if self.debug else None,
            t.DefaultInitTransformsd(
                keys=image_key + mask_key + crop_roi_key,
                label_keys=mask_key + crop_roi_key,
                spacing=self.cfg.preprocess.spacing,
                orientation=self.cfg.preprocess.orientation,
                resample_labels_to_match_images=False,  # They should have the same spacings
                image_only=not self.debug,
                intensity_range=self.cfg.preprocess.intensity_range,
                zscore_normalize=self.cfg.preprocess.zscore_normalize,
                # log_stats=logger.name if debug else False
            ),
            # DEBUGGING: Log image shape after loading
            t.LogShaped(keys=image_key, name=self.logger.name, prefix='Loaded Image') if self.debug else None,
            # Crop the non-empty part of the image
            t.StaticCompose([
                mt.CropForegroundd(keys=image_key + mask_key + crop_roi_key, source_key=image_key[0], allow_smaller=True),
                # DEBUGGING: Log image shape after cropping the foreground
                t.LogShaped(keys=image_key, name=self.logger.name, prefix='Cropped Foreground Image') if self.debug else None,
            ]),
            # Crop the ROI (Pancreas and its surrounding area) if provided
            t.StaticCompose([
                # Merge (union) all crop_rois if multiple are provided
                t.MergeChannelsd(keys=crop_roi_key, num_channels=self.num_crop_rois),
                mt.CropForegroundd(keys=image_key + mask_key, source_key=crop_roi_key[0],
                                   margin=self.cfg.preprocess.crop_roi_margin or 0, allow_smaller=True),
                mt.DeleteItemsd(keys=crop_roi_key),  # Memory cleanup
                # DEBUGGING: Log image shape after cropping ROI
                t.LogShaped(keys=image_key, name=self.logger.name, prefix='Cropped ROI Image') if self.debug else None,
            ]) if self.num_crop_rois > 0 else None,
            # Random patch sampling
            t.RandomPatchd(
                keys=image_key + mask_key,
                # image_key=image_key[0],
                mask_key=mask_key[0],
                mask_key_index=self.cfg.dataset.roi_names.index(self.cfg.train.patch_fg_class),
                patch_size=self.cfg.train.patch_size,
                patch_per_sample=self.cfg.train.patch_per_sample,
                patch_fg_num=self.cfg.train.patch_fg_num
            ),
            # Apply augmentations
            Augmentationsd(keys=image_key + mask_key, image_keys=image_key),
            t.RenameItemsd(mappings={'category': 'label'}),
            # DEBUGGING: Save the images and masks for debugging purposes
            t.SafeSaveImaged(
                keys=image_key + mask_key, output_dir=os.path.join(self.cfg.run_dir, "train_saved_samples")
            ) if self.debug else None,
            t.DefaultFinalTransformsd(keys=image_key + mask_key + ['label'], cleanup_keys=not self.debug)
        ]
        return transforms


def test_ShenzhenDataLoader():
    from utils import setup_logger, TraceObjectsOnly
    from monai.utils import WorkflowProfiler
    import torch.multiprocessing as mp
    mp.set_sharing_strategy('file_system')

    # os.environ["MONAI_DEBUG"] = "True"
    cfg = {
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
            "patch_size": [64, 64, 64],
            "patch_per_sample": 4,
            "patch_fg_num": 2,
            "patch_fg_class": "pancreas_tumor"
        },
        "eval": {
            "binary_category": True,
            "num_workers": 0
        }
    }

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
