import os
from abc import ABC

import pandas as pd
import monai.transforms as mt

import data.transforms as t
import data.shenzhen.transforms as st
from data.augmentations import Augmentationsd
from data.loader import PartitionedDataLoader


class TriALSBaseDataLoader(PartitionedDataLoader, ABC):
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
            "CLS": self.cfg.dataset.categories,
            "SEG": self.cfg.dataset.categories
        }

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


class TriALSSegTrainDataLoader(TriALSBaseDataLoader):
    def __init__(self, cfg, logger, seed, debug=False):
        super().__init__(cfg, logger, seed=seed, debug=debug, keep_meta=False, split=cfg.train.split or "TRAIN")

    def _get_transforms(self):
        image_key = ['image']
        mask_key = ['mask']
        crop_roi_key = ['crop_roi'] if self.cfg.preprocess.crop_roi else []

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
            # Make sure the masks are binary
            mt.AsDiscreted(keys=mask_key + crop_roi_key, threshold=0.5),
            # DEBUGGING: Log image shape after loading
            t.LogShaped(keys=image_key, name=self.logger.name, prefix='Loaded Image') if self.debug else None,
            # Crop the non-empty part of the image
            t.StaticCompose([
                mt.CropForegroundd(keys=image_key + mask_key + crop_roi_key, source_key=image_key[0], allow_smaller=True),
                # DEBUGGING: Log image shape after cropping the foreground
                t.LogShaped(keys=image_key, name=self.logger.name, prefix='Cropped Foreground Image') if self.debug else None,
            ]),
            # Crop the ROI (Liver and its surrounding area) if provided
            t.StaticCompose([
                mt.CropForegroundd(keys=image_key + mask_key, source_key=crop_roi_key[0],
                                   margin=self.cfg.preprocess.crop_roi_margin or 0, allow_smaller=True),
                mt.DeleteItemsd(keys=crop_roi_key), # Memory cleanup
                # DEBUGGING: Log image shape after cropping ROI
                t.LogShaped(keys=image_key, name=self.logger.name, prefix='Cropped ROI Image') if self.debug else None,
            ]) if self.cfg.preprocess.crop_roi else None,
            # Find positions having the criteria as foreground and background
            t.StaticCompose([
                st.FgBgThresholdToIndicesd(
                    keys=mask_key[0],
                    # image_key=image_key[0],
                    fg_postfix='_fg_indices',
                    bg_postfix='_bg_indices',
                    crop_size=self.cfg.train.patch_size,
                    fg_threshold=self.cfg.train.patch_fg_threshold,
                    bg_threshold=0.0
                ),
                # DEBUGGING: Log the foreground and background indices shapes
                t.LogShaped(
                    keys=['mask_fg_indices', 'mask_bg_indices'], name=self.logger.name,
                    prefix=['Foreground Indices', 'Background Indices'], include_filename=False
                ) if self.debug else None
            ]),
            # Random patch sampling
            t.RandomPatchd(
                keys=image_key + mask_key,
                # image_key='image',
                # mask_key='mask',
                patch_size=self.cfg.train.patch_size,
                patch_per_sample=self.cfg.train.patch_per_sample,
                patch_fg_num=self.cfg.train.patch_fg_num,
                fg_indices_key='mask_fg_indices',
                bg_indices_key='mask_bg_indices'
            ),
            # Apply augmentations
            Augmentationsd(keys=image_key + mask_key, image_keys=image_key),
            # DEBUGGING: Save the images and masks for debugging purposes
            t.SafeSaveImaged(
                keys=image_key + mask_key, output_dir=os.path.join(self.cfg.run_dir, "train_saved_samples")
            ) if self.debug else None,
            t.DefaultFinalTransformsd(keys=image_key + mask_key, cleanup_keys=not self.debug)
        ]
        return transforms


class TriALSSegEvalDataLoader(TriALSBaseDataLoader):
    def __init__(self, cfg, logger, debug=False, keep_meta=False):
        super().__init__(cfg, logger, seed=0, debug=debug, keep_meta=keep_meta, split=cfg.eval.split or "TEST")

    def _get_transforms(self):
        image_key = ['image']
        mask_key = ['mask']
        crop_roi_key = ['crop_roi'] if self.cfg.preprocess.crop_roi else []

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
            # Make sure the masks are binary
            mt.AsDiscreted(keys=mask_key + crop_roi_key, threshold=0.5),
            # DEBUGGING: Log image shape after loading
            t.LogShaped(keys=image_key, name=self.logger.name, prefix='Loaded Image') if self.debug else None,
            # Crop the non-empty part of the image
            mt.CropForegroundd(keys=image_key + mask_key + crop_roi_key, source_key=image_key[0], allow_smaller=True),
            # Crop the ROI (Pancreas and its surrounding area) if provided
            t.StaticCompose([
                mt.CropForegroundd(keys=image_key + mask_key, source_key=crop_roi_key[0],
                                   margin=self.cfg.preprocess.crop_roi_margin or 0, allow_smaller=True),
                mt.DeleteItemsd(keys=crop_roi_key),  # Memory cleanup
            ]) if self.cfg.preprocess.crop_roi else None,
            # DEBUGGING: Save images and masks for debugging purposes
            t.SafeSaveImaged(
                keys=image_key + mask_key, output_dir=os.path.join(self.cfg.run_dir, "eval_saved_samples")
            ) if self.debug else None,
            t.DefaultFinalTransformsd(keys=image_key + mask_key, cleanup_keys=not self.debug)
        ]
        return transforms


def test_TriALSDataLoader():
    from utils import setup_logger, TraceObjectsOnly
    from monai.utils import WorkflowProfiler
    import torch.multiprocessing as mp
    mp.set_sharing_strategy('file_system')

    # os.environ["MONAI_DEBUG"] = "True"
    cfg = {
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
            "patch_size": (96, 96, 96),
            "patch_per_sample": 16,
            "patch_fg_num": 15,
            "patch_fg_threshold": 0.001,
        },
        "eval": {
            "split": "TEST",
            "num_workers": 0
        }
    }

    logger = setup_logger(name="TestTriALSDataLoader", output="runs/loader_log.txt", debug=True)
    train_loader = TriALSSegTrainDataLoader(cfg, logger, seed=0, debug=True)
    eval_loader = TriALSSegEvalDataLoader(cfg, logger, debug=True)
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
