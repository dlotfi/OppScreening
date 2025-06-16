import os
from abc import ABC

import pandas as pd
import monai.transforms as mt

from data.loader import PartitionedDataLoader
from data.shenzhen.transforms import FgBgThresholdToIndicesd, BinaryMaskToGlobalLabeld
from data.transforms import DefaultInitTransformsd, DefaultFinalTransformsd, RandomPatchd, SafeSaveImaged, RenameItemsd
from data.utils import get_filename_from_data, get_key


class TriALSBaseDataLoader(PartitionedDataLoader, ABC):
    def __init__(self, cfg, logger, seed, debug, keep_meta, split):
        self.split = split
        self.keep_meta = keep_meta
        split_config = cfg.train if split == "TRAIN" else cfg.eval
        self.category_names = cfg.dataset.categories
        super().__init__(
            cfg=cfg,
            split_config=split_config,
            seed=seed,
            logger=logger,
            shuffle=(split == "TRAIN"),
            debug=debug
        )

    def _read_data_list(self):
        data_dir = self.cfg.dataset.data_dir
        metadata_path = self.cfg.dataset.metadata_path
        data_df = pd.read_csv(metadata_path)
        ct_dir = os.path.join(data_dir, "imagesTr")
        roi_dir = os.path.join(data_dir, "labelsTr")
        crop_roi_dir = os.path.join(data_dir, "labelsTr_PseudoLiver")
        image_postfix = self.cfg.dataset.image_postfix or "nocontrast"
        label_postfix = self.cfg.dataset.label_postfix or "combined"
        crop_roi_postfix = "combined"
        crop_roi = self.cfg.preprocess.crop_roi

        data = []
        for _, row in data_df.iterrows():
            if self.split != row["Split"]:
                continue
            data_item = {
                "image": f'{ct_dir}/{row["ExaminationNo"]}/{row["ExaminationNo"]}_{image_postfix}.nii.gz',
                "mask": f'{roi_dir}/{row["ExaminationNo"]}/{row["ExaminationNo"]}_{label_postfix}.nii.gz',
                "category": 1,
                "crop_roi": f'{crop_roi_dir}/{row["ExaminationNo"]}/{row["ExaminationNo"]}_{crop_roi_postfix}.nii.gz' if crop_roi else None,
            }
            data.append(data_item)
        return data


class TriALSTrainDataLoader(TriALSBaseDataLoader):
    def __init__(self, cfg, logger, seed, debug=False):
        super().__init__(cfg, logger, seed=seed, debug=debug, keep_meta=False, split="TRAIN")

    def _get_transforms(self):
        roi_keys = ['mask'] + (['crop_roi'] if self.cfg.preprocess.crop_roi else [])
        keys = ['image'] + roi_keys
        interpolation_mode = ['bilinear'] + ['nearest'] * (len(keys) - 1)

        transforms = [
            DefaultInitTransformsd(
                keys=keys,
                label_keys=roi_keys,
                spacing=self.cfg.preprocess.spacing,
                orientation=self.cfg.preprocess.orientation,
                resample_labels_to_match_images=True,
                image_only=not self.debug,
                intensity_range=self.cfg.preprocess.intensity_range,
                zscore_normalize=self.cfg.preprocess.zscore_normalize,
                # log_stats=logger.name if debug else False
            ),
            # Make sure the masks are binary
            mt.AsDiscreted(keys=roi_keys, threshold=0.5),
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
            # Crop the ROI (Pancreas and its surrounding area) if provided
            mt.CropForegroundd(
                keys=keys, source_key='crop_roi',
                margin=self.cfg.preprocess.crop_roi_margin or 0,
                allow_smaller=True
            ) if self.cfg.preprocess.crop_roi else None,
            # DEBUGGING: Log image shape after cropping ROI
            mt.DataStatsd(
                keys='image', name=self.logger.name, prefix='Cropped ROI Image',
                data_type=False, data_shape=True, value_range=False, data_value=False,
            ) if self.cfg.preprocess.crop_roi and self.debug else None,
            # Find positions having the criteria as foreground and background
            FgBgThresholdToIndicesd(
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
            RandomPatchd(
                keys=keys,
                image_key='image',
                # mask_key='mask',
                patch_size=self.cfg.train.patch_size,
                patch_per_sample=self.cfg.train.patch_per_sample,
                patch_fg_num=self.cfg.train.patch_fg_num,
                fg_indices_key='mask_fg_indices',
                bg_indices_key='mask_bg_indices'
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
            # Create a global label for each patch based on the mask
            BinaryMaskToGlobalLabeld(
                keys='mask',
                output_postfix='_label',
                threshold=self.cfg.train.patch_fg_threshold,
                category_key='category'
            ),
            RenameItemsd(mappings={'mask_label': 'label'}),
            # DEBUGGING: Save the images and masks for debugging purposes
            SafeSaveImaged(
                keys=keys,
                output_dir=os.path.join(self.cfg.run_dir, "train_saved_samples"),
                suffix=get_key
            ) if self.debug else None,
            DefaultFinalTransformsd(keys=['image', 'label', 'mask'], cleanup_keys=not self.debug)
        ]
        return transforms


class TriALSEvalDataLoader(TriALSBaseDataLoader):
    def __init__(self, cfg, logger, debug=False, keep_meta=False, split="TEST"):
        super().__init__(cfg, logger, seed=0, debug=debug, keep_meta=keep_meta, split=split)

    def _get_transforms(self):
        roi_keys = ['mask'] + (['crop_roi'] if self.cfg.preprocess.crop_roi else [])
        keys = ['image'] + roi_keys

        transforms = [
            DefaultInitTransformsd(
                keys=keys,
                label_keys=roi_keys,
                spacing=self.cfg.preprocess.spacing,
                orientation=self.cfg.preprocess.orientation,
                resample_labels_to_match_images=True,
                image_only=not (self.debug or self.keep_meta),
                intensity_range=self.cfg.preprocess.intensity_range,
                zscore_normalize=self.cfg.preprocess.zscore_normalize,
                log_stats=self.logger.name if self.debug else False
            ),
            # Make sure the masks are binary
            mt.AsDiscreted(keys=roi_keys, threshold=0.5),
            # DEBUGGING: Log image shape and path after loading
            mt.DataStatsd(
                keys='image', name=self.logger.name, prefix='Loaded Image',
                additional_info=get_filename_from_data,
                data_type=False, data_shape=True, value_range=False, data_value=False,
            ) if self.debug else None,
            # Crop the non-empty part of the image
            mt.CropForegroundd(keys=keys, source_key='image', allow_smaller=True),
            # Crop the ROI (Pancreas and its surrounding area) if provided
            mt.CropForegroundd(
                keys=keys, source_key='crop_roi', margin=self.cfg.preprocess.crop_roi_margin or 0, allow_smaller=True
            ) if self.cfg.preprocess.crop_roi else None,
            RenameItemsd(mappings={'category': 'label'}),
            # DEBUGGING: Save images and masks for debugging purposes
            SafeSaveImaged(
                keys=keys,
                output_dir=os.path.join(self.cfg.run_dir, "eval_saved_samples"),
                suffix=get_key
            ) if self.debug else None,
            DefaultFinalTransformsd(keys=['image', 'label', 'mask'], cleanup_keys=not self.debug)
        ]
        return transforms


def test_TriALSDataLoader():
    from utils import setup_logger, TraceObjectsOnly, DefaultEasyDict
    from monai.utils import WorkflowProfiler
    import torch.multiprocessing as mp
    mp.set_sharing_strategy('file_system')

    # os.environ["MONAI_DEBUG"] = "True"
    cfg = DefaultEasyDict({
        "run_dir": "runs",
        "dataset": {
            "name": "TriALS",
            "data_dir": "datasets/TriALS24",
            "metadata_path": "datasets/TriALS24/metadata.csv",
            "categories": ["Normal", "Abnormal"]
        },
        "preprocess": {
            "spacing": [0.8, 0.8, 0.8],
            "orientation": "LPS",
            "intensity_range": [-175, 275],
            "zscore_normalize": True,
            "crop_roi": True,
            "crop_roi_margin": 50
        },
        "train": {
            "batch_size": 1,
            "num_workers": 0,
            "cache_rate": 0.0,
            "patch_size": (96, 96, 96),
            "patch_per_sample": 16,
            "patch_fg_num": 15,
            "patch_fg_threshold": 0.001,
        },
        "eval": {
            "split": "TEST",
            "num_workers": 0,
            "cache_rate": 0.0,
        }
    })

    logger = setup_logger(name="TestTriALSDataLoader", output="runs/loader_log.txt", debug=True)
    train_loader = TriALSTrainDataLoader(cfg, logger, seed=0, debug=True)
    eval_loader = TriALSEvalDataLoader(cfg, logger, debug=True)
    print("Train data loader ....")
    with WorkflowProfiler(TraceObjectsOnly(train_loader.transforms)) as wp:
        for _ in train_loader:
            print(wp.get_times_summary_pd().to_string())
    print("Eval data loader ....")
    with WorkflowProfiler(TraceObjectsOnly(eval_loader.transforms)) as wp:
        for _ in eval_loader:
            print(wp.get_times_summary_pd().to_string())


if __name__ == "__main__":
    test_TriALSDataLoader()
