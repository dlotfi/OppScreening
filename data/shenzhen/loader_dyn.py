import os
from abc import ABC

import pandas as pd
import torch
import monai.transforms as mt
from monai.data import MetaTensor
from monai.utils import MetaKeys

import data.transforms as t
from data.shenzhen.common import get_dataset_categories
from data.shenzhen.transforms import MultiLabelToBinaryMaskd, MultiplyMaskByCatd, Augmentationsd, LogImageShaped
from data.loader import PartitionedDataLoader


class ShenzhenBaseDataLoaderDyn(PartitionedDataLoader, ABC):
    """
    Base class for data loaders for Shenzhen dataset.
    In this class and all its subclasses, the masks are read from different phases and
    ensembled into a single mask on-the-fly.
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
        return get_dataset_categories(self.cfg, self.split_config.binary_category)

    def _read_data_list(self):
        data_dir = self.cfg.dataset.data_dir
        metadata_path = self.cfg.dataset.metadata_path
        data_df = pd.read_csv(metadata_path, dtype={"ROIs": "string"})
        data_df["ROIs"] = data_df["ROIs"].apply(lambda x: "" if pd.isna(x) else x)
        ct_dir = os.path.join(data_dir, "CTs")
        roi_dir = os.path.join(data_dir, "ROIs")
        crop_roi_dir = os.path.join(data_dir, "Crop_ROIs")
        image_postfix = self.cfg.dataset.image_postfix or ""
        categories = self.cfg.dataset.categories
        crop_roi = self.cfg.preprocess.crop_roi
        binary_category = self.split_config.binary_category

        data = []
        for _, row in data_df.iterrows():
            if self.split != row["Split"]:
                continue
            assert row["ROIs"] or row["Category"] == "Normal", \
                f"ROIs not found for {row['ExaminationNo']}"
            data_item = {
                "image": f'{ct_dir}/{row["ExaminationNo"]}{image_postfix}.nii.gz',
                "roi_a": f'{roi_dir}/{row["ExaminationNo"]}A.nii.gz' if "A" in row["ROIs"] else None,
                "roi_p": f'{roi_dir}/{row["ExaminationNo"]}P.nii.gz' if "P" in row["ROIs"] else None,
                "roi_d": f'{roi_dir}/{row["ExaminationNo"]}D.nii.gz' if "D" in row["ROIs"] else None,
                "valid_rois": [phase in row["ROIs"] for phase in ("A", "P", "D")],
                "category": categories.index(row["Category"])
                    if not binary_category else int(categories.index(row["Category"]) > 0),
                "crop_roi": f'{crop_roi_dir}/{row["ExaminationNo"]}{image_postfix}.nii.gz' if crop_roi else None,
            }
            data.append(data_item)
        self._log_category_stats(data, self.category_names, self.logger)
        return data

    @classmethod
    def _log_category_stats(cls, data_list, category_names, logger):
        category_stats = {category: 0 for category in category_names["CLS"]}
        for data_item in data_list:
            category_stats[category_names["CLS"][data_item["category"]]] += 1
        logger.info(f"Category Stats (" +
                    ", ".join(f"{category}: {count}" for category, count in category_stats.items()) +
                    ")")
        return category_stats

    @classmethod
    def _add_default_mask(cls, data, missing_keys):
        for key in missing_keys:
            if key.startswith("roi_"):
                image = data["image"]
                meta = {MetaKeys.ORIGINAL_CHANNEL_DIM: float('nan')}
                data[key] = MetaTensor(torch.zeros_like(image), affine=image.affine, meta=meta)
            else:
                raise ValueError(f"{key} is missing")


class ShenzhenClsTrainDataLoaderDyn(ShenzhenBaseDataLoaderDyn):
    def __init__(self, cfg, logger, seed, debug=False):
        super().__init__(cfg, logger, seed=seed, debug=debug, keep_meta=False, split="TRAIN")

    def _get_transforms(self):
        roi_keys = ['roi_a', 'roi_p', 'roi_d'] + (['crop_roi'] if self.cfg.preprocess.crop_roi else [])
        keys = ['image', 'mask'] + (roi_keys if self.debug else [])
        
        transforms = [
            t.DefaultInitTransformsd(
                keys=['image'] + roi_keys,
                label_keys=roi_keys,
                spacing=self.cfg.preprocess.spacing,
                orientation=self.cfg.preprocess.orientation,
                missing_keys_handler=self._add_default_mask,
                resample_labels_to_match_images=True,
                image_only=not self.debug,
                intensity_range=self.cfg.preprocess.intensity_range,
                zscore_normalize=self.cfg.preprocess.zscore_normalize,
                # log_stats=logger.name if debug else False
            ),
            # DEBUGGING: Log image shape and path after loading
            LogImageShaped(name=self.logger.name, include_filename=True, prefix='Loaded Image', enabled=self.debug),
            # Ensemble ROIs into a single mask
            MultiLabelToBinaryMaskd(
                keys=['roi_a', 'roi_p', 'roi_d'],
                name='mask',
                valid_labels_key='valid_rois',
                ensemble_method='average'
            ),
            # Crop the non-empty part of the image
            mt.Compose([
                mt.CropForegroundd(keys=keys, source_key='image', allow_smaller=True),
                # DEBUGGING: Log image shape after cropping the foreground
                LogImageShaped(name=self.logger.name, prefix='Cropped Foreground Image', enabled=self.debug),
            ]),
            # Crop the ROI (Pancreas and its surrounding area) if provided
            mt.Compose([
                mt.CropForegroundd(keys=keys, source_key='crop_roi', margin=self.cfg.preprocess.crop_roi_margin or 0, allow_smaller=True),
                # DEBUGGING: Log image shape after cropping ROI
                LogImageShaped(name=self.logger.name, prefix='Cropped ROI Image', enabled=self.debug),
            ]) if self.cfg.preprocess.crop_roi else None,
            # Find positions having the criteria as foreground and background
            t.FgBgThresholdToIndicesd(
                keys='mask',
                image_key='image',
                fg_postfix='_fg_indices',
                bg_postfix='_bg_indices',
                crop_size=self.cfg.train.patch_size,
                fg_threshold=self.cfg.train.patch_fg_threshold,
                bg_threshold=0.0
            ),
            # DEBUGGING: Log the foreground and background indices shapes
            mt.DataStatsd(
                keys=['mask_fg_indices', 'mask_bg_indices'], name=self.logger.name,
                prefix=['Foreground Indices', 'Background Indices'],
                data_type=False, data_shape=True, value_range=False, data_value=False
            ) if self.debug else None,
            # Random patch sampling
            t.RandomPatchd(
                keys=keys,
                image_key='image',
                # mask_key='mask',
                patch_size=self.cfg.train.patch_size,
                patch_per_sample=self.cfg.train.patch_per_sample,
                patch_fg_num=self.cfg.train.patch_fg_num,
                fg_indices_key='mask_fg_indices',
                bg_indices_key='mask_bg_indices'
            ),
            # Apply augmentations
            Augmentationsd(keys=keys),
            # Create a global label for each patch based on the mask
            t.BinaryMaskToGlobalLabeld(
                keys='mask',
                output_postfix='_label',
                threshold=self.cfg.train.patch_fg_threshold,
                category_key='category'
            ),
            t.RenameItemsd(mappings={'mask_label': 'label'}),
            # DEBUGGING: Save the images and masks for debugging purposes
            t.SafeSaveImaged(
                keys=keys, output_dir=os.path.join(self.cfg.run_dir, "train_saved_samples")
            ) if self.debug else None,
            t.DefaultFinalTransformsd(keys=['image', 'label', 'mask'], cleanup_keys=not self.debug)
        ]
        return transforms


class ShenzhenClsEvalDataLoaderDyn(ShenzhenBaseDataLoaderDyn):
    def __init__(self, cfg, logger, debug=False, keep_meta=False, split="TEST"):
        super().__init__(cfg, logger, seed=0, debug=debug, keep_meta=keep_meta, split=split)

    def _get_transforms(self):
        roi_keys = ['roi_a', 'roi_p', 'roi_d'] + (['crop_roi'] if self.cfg.preprocess.crop_roi else [])
        keys = ['image', 'mask'] + (roi_keys if self.debug else [])
        transforms = [
            t.DefaultInitTransformsd(
                keys=['image'] + roi_keys,
                label_keys=roi_keys,
                spacing=self.cfg.preprocess.spacing,
                orientation=self.cfg.preprocess.orientation,
                missing_keys_handler=self._add_default_mask,
                resample_labels_to_match_images=True,
                image_only=not (self.debug or self.keep_meta),
                intensity_range=self.cfg.preprocess.intensity_range,
                zscore_normalize=self.cfg.preprocess.zscore_normalize,
                log_stats=self.logger.name if self.debug else False
            ),
            # DEBUGGING: Log image shape and path after loading
            LogImageShaped(name=self.logger.name, include_filename=True, prefix='Loaded Image', enabled=self.debug),
            # Ensemble ROIs into a single mask
            MultiLabelToBinaryMaskd(
                keys=['roi_a', 'roi_p', 'roi_d'],
                name='mask',
                valid_labels_key='valid_rois',
                ensemble_method='average'
            ),
            # Crop the non-empty part of the image
            mt.CropForegroundd(keys=keys, source_key='image', allow_smaller=True),
            # Crop the ROI (Pancreas and its surrounding area) if provided
            mt.CropForegroundd(
                keys=keys, source_key='crop_roi', margin=self.cfg.preprocess.crop_roi_margin or 0, allow_smaller=True
            ) if self.cfg.preprocess.crop_roi else None,
            # Multiply 'mask' by 'category' to create a class-specific mask
            MultiplyMaskByCatd(mask_key='mask', category_key='category'),
            t.RenameItemsd(mappings={'category': 'label'}),
            # DEBUGGING: Save images and masks for debugging purposes
            t.SafeSaveImaged(
                keys=keys, output_dir=os.path.join(self.cfg.run_dir, "eval_saved_samples")
            ) if self.debug else None,
            t.DefaultFinalTransformsd(keys=['image', 'label', 'mask'], cleanup_keys=not self.debug)
        ]
        return transforms


class ShenzhenSegTrainDataLoaderDyn(ShenzhenBaseDataLoaderDyn):
    def __init__(self, cfg, logger, seed, debug=False):
        super().__init__(cfg, logger, seed=seed, debug=debug, keep_meta=False, split="TRAIN")

    def _get_transforms(self):
        roi_keys = ['roi_a', 'roi_p', 'roi_d'] + (['crop_roi'] if self.cfg.preprocess.crop_roi else [])
        keys = ['image', 'mask'] + (roi_keys if self.debug else [])

        transforms = [
            t.DefaultInitTransformsd(
                keys=['image'] + roi_keys,
                label_keys=roi_keys,
                spacing=self.cfg.preprocess.spacing,
                orientation=self.cfg.preprocess.orientation,
                missing_keys_handler=self._add_default_mask,
                resample_labels_to_match_images=True,
                image_only=not self.debug,
                intensity_range=self.cfg.preprocess.intensity_range,
                zscore_normalize=self.cfg.preprocess.zscore_normalize,
                # log_stats=logger.name if debug else False
            ),
            # DEBUGGING: Log image shape and path after loading
            LogImageShaped(name=self.logger.name, include_filename=True, prefix='Loaded Image', enabled=self.debug),
            # Ensemble ROIs into a single mask
            MultiLabelToBinaryMaskd(
                keys=['roi_a', 'roi_p', 'roi_d'],
                name='mask',
                valid_labels_key='valid_rois',
                ensemble_method='average'
            ),
            # Make the binary mask discrete for segmentation task
            mt.AsDiscreted(keys='mask', threshold=0.5),
            # Crop the non-empty part of the image
            mt.Compose([
                mt.CropForegroundd(keys=keys, source_key='image', allow_smaller=True),
                # DEBUGGING: Log image shape after cropping the foreground
                LogImageShaped(name=self.logger.name, prefix='Cropped Foreground Image', enabled=self.debug),
            ]),
            # Crop the ROI (Pancreas and its surrounding area) if provided
            mt.Compose([
                mt.CropForegroundd(keys=keys, source_key='crop_roi', margin=self.cfg.preprocess.crop_roi_margin or 0, allow_smaller=True),
                # DEBUGGING: Log image shape after cropping ROI
                LogImageShaped(name=self.logger.name, prefix='Cropped ROI Image', enabled=self.debug),
            ]) if self.cfg.preprocess.crop_roi else None,
            # Crop the ROI (Pancreas and its surrounding area) if provided
            mt.Compose([
                mt.CropForegroundd(keys=keys, source_key='crop_roi', margin=self.cfg.preprocess.crop_roi_margin or 0, allow_smaller=True),
                # DEBUGGING: Log image shape after cropping ROI
                LogImageShaped(name=self.logger.name, prefix='Cropped ROI Image', enabled=self.debug),
            ]) if self.cfg.preprocess.crop_roi else None,
            # Random patch sampling
            t.RandomPatchd(
                keys=keys,
                image_key='image',
                mask_key='mask',
                patch_size=self.cfg.train.patch_size,
                patch_per_sample=self.cfg.train.patch_per_sample,
                patch_fg_num=self.cfg.train.patch_fg_num
            ),
            # Apply augmentations
            Augmentationsd(keys=keys),
            # Multiply 'mask' by 'category' to create a class-specific mask
            MultiplyMaskByCatd(mask_key='mask', category_key='category'),
            # DEBUGGING: Save the images and masks for debugging purposes
            t.SafeSaveImaged(
                keys=keys, output_dir=os.path.join(self.cfg.run_dir, "train_saved_samples")
            ) if self.debug else None,
            t.DefaultFinalTransformsd(keys=['image', 'mask'], cleanup_keys=not self.debug)
        ]
        return transforms


class ShenzhenSegEvalDataLoaderDyn(ShenzhenBaseDataLoaderDyn):
    def __init__(self, cfg, logger, debug=False, keep_meta=False, split="TEST"):
        super().__init__(cfg, logger, seed=0, debug=debug, keep_meta=keep_meta, split=split)

    def _get_transforms(self):
        roi_keys = ['roi_a', 'roi_p', 'roi_d'] + (['crop_roi'] if self.cfg.preprocess.crop_roi else [])
        keys = ['image', 'mask'] + (roi_keys if self.debug else [])
        transforms = [
            t.DefaultInitTransformsd(
                keys=['image'] + roi_keys,
                label_keys=roi_keys,
                spacing=self.cfg.preprocess.spacing,
                orientation=self.cfg.preprocess.orientation,
                missing_keys_handler=self._add_default_mask,
                resample_labels_to_match_images=True,
                image_only=not (self.debug or self.keep_meta),
                intensity_range=self.cfg.preprocess.intensity_range,
                zscore_normalize=self.cfg.preprocess.zscore_normalize,
                log_stats=self.logger.name if self.debug else False
            ),
            # DEBUGGING: Log image shape and path after loading
            LogImageShaped(name=self.logger.name, include_filename=True, prefix='Loaded Image', enabled=self.debug),
            # Ensemble ROIs into a single mask
            MultiLabelToBinaryMaskd(
                keys=['roi_a', 'roi_p', 'roi_d'],
                name='mask',
                valid_labels_key='valid_rois',
                ensemble_method='average'
            ),
            # Make the binary mask discrete for segmentation task
            mt.AsDiscreted(keys='mask', threshold=0.5),
            # Crop the non-empty part of the image
            mt.CropForegroundd(keys=keys, source_key='image', allow_smaller=True),
            # Crop the ROI (Pancreas and its surrounding area) if provided
            mt.CropForegroundd(
                keys=keys, source_key='crop_roi', margin=self.cfg.preprocess.crop_roi_margin or 0, allow_smaller=True
            ) if self.cfg.preprocess.crop_roi else None,
            # Multiply 'mask' by 'category' to create a class-specific mask
            MultiplyMaskByCatd(mask_key='mask', category_key='category'),
            t.RenameItemsd(mappings={'category': 'label'}),
            # DEBUGGING: Save images and masks for debugging purposes
            t.SafeSaveImaged(
                keys=keys, output_dir=os.path.join(self.cfg.run_dir, "eval_saved_samples")
            ) if self.debug else None,
            t.DefaultFinalTransformsd(keys=['image', 'label', 'mask'], cleanup_keys=not self.debug)
        ]
        return transforms


def test_ShenzhenDynamicDataLoader():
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
    train_loader = ShenzhenClsTrainDataLoaderDyn(cfg, logger, seed=0, debug=True)
    eval_loader = ShenzhenClsEvalDataLoaderDyn(cfg, logger, debug=True)
    print("Train data loader ....")
    with WorkflowProfiler(TraceObjectsOnly(train_loader.transforms)) as wp:
        for _ in train_loader:
            print(wp.get_times_summary_pd().to_string())
    print("Eval data loader ....")
    with WorkflowProfiler(TraceObjectsOnly(eval_loader.transforms)) as wp:
        for _ in eval_loader:
            print(wp.get_times_summary_pd().to_string())


if __name__ == "__main__":
    test_ShenzhenDynamicDataLoader()
