import os
from abc import ABC

import pandas as pd
import monai.transforms as mt
import torch

import data.transforms as t
from data.augmentations import Augmentationsd
from data.loader import PartitionedDataLoader
from utils import ensure_sequence


class PanTSBaseDataLoader(PartitionedDataLoader, ABC):
    """
    Base class for data loaders for PanTS dataset (multi-label).
    In this class and all its subclasses, the masks are assumed to be binary and aligned with the image.
    """
    def __init__(self, cfg, logger, seed, debug, keep_meta, split):
        self.split = split
        self.keep_meta = keep_meta
        split_config = cfg.train if split == "TRAIN" else cfg.eval
        self.num_crop_rois = len(cfg.preprocess.crop_roi_name) \
            if isinstance(cfg.preprocess.crop_roi_name, list) \
            else 1 if cfg.preprocess.crop_roi_name else 0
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
        data_df = pd.read_csv(metadata_path)
        crop_roi_name = self.cfg.preprocess.crop_roi_name
        roi_names = self.cfg.dataset.roi_names

        def split_prefix(row):
            return ("Tr", "Te")[row["split"] == "TEST"]

        data = []
        for _, row in data_df.iterrows():
            if self.split != row["split"]:
                continue
            image_path = f'{data_dir}/Image{split_prefix(row)}/{row["PanTS ID"]}/ct.nii.gz'
            roi_path = [f'{data_dir}/Label{split_prefix(row)}/{row["PanTS ID"]}/segmentations/{roi_name}.nii.gz'
                        for roi_name in roi_names]
            crop_roi_path = [roi_path[roi_names.index(n)] for n in ensure_sequence(crop_roi_name)]
            if len(crop_roi_path) == 0:
                crop_roi_path = None
            elif len(crop_roi_path) == 1:
                crop_roi_path = crop_roi_path[0]
            data_item = {
                "image": image_path,
                "mask": roi_path,
                "crop_roi": crop_roi_path,
                "category": row["tumor"],
                "ct_phase": row["ct phase"]
            }
            data.append(data_item)
        return data

    def _format_stats_for_log(self, data_list):
        stats = super()._format_stats_for_log(data_list)
        phase_stats = {}
        for data_item in data_list:
            phase = data_item.get("ct_phase", "Unknown")
            phase_stats[phase] = phase_stats.get(phase, 0) + 1
        return stats + " | " + \
            f"CT Phase Stats (" + \
            ", ".join(f"{phase}: {count}" for phase, count in phase_stats.items()) + ")"


class PanTSSegEvalDataLoader(PanTSBaseDataLoader):
    def __init__(self, cfg, logger, debug=False, keep_meta=False):
        super().__init__(cfg, logger, seed=0, debug=debug, keep_meta=keep_meta, split=cfg.eval.split or "TEST")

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
            mt.EnsureTyped(keys=image_key, dtype=torch.float16),  # Use float16 to save memory
            # DEBUGGING: Log image shape after loading
            t.LogShaped(keys=image_key, name=self.logger.name, prefix='Loaded Image') if self.debug else None,
            # Crop the non-empty part of the image
            mt.CropForegroundd(keys=image_key + mask_key + crop_roi_key, source_key=image_key[0], allow_smaller=True),
            # Crop the ROI (Pancreas and its surrounding area) if provided
            t.StaticCompose([
                # Merge (union) all crop_rois if multiple are provided
                t.MergeChannelsd(keys=crop_roi_key, num_channels=self.num_crop_rois),
                t.SafeCropForegroundd(
                    keys=image_key + mask_key, source_key=crop_roi_key[0],
                    margin=self.cfg.preprocess.crop_roi_margin or 0,
                    min_size=self.cfg.preprocess.min_size or 0),
                mt.DeleteItemsd(keys=crop_roi_key), # Memory cleanup
            ]) if self.num_crop_rois > 0 else None,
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


class PanTSSegTrainDataLoader(PanTSBaseDataLoader):
    def __init__(self, cfg, logger, seed, debug=False):
        super().__init__(cfg, logger, seed=seed, debug=debug, keep_meta=False, split=cfg.train.split or "TRAIN")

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
                # log_stats=self.logger.name if self.debug else False
            ),
            mt.EnsureTyped(keys=image_key, dtype=torch.float16),  # Use float16 to save memory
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
                t.SafeCropForegroundd(
                    keys=image_key + mask_key, source_key=crop_roi_key[0],
                    margin=self.cfg.preprocess.crop_roi_margin or 0,
                    min_size=self.cfg.preprocess.min_size or 0),
                mt.DeleteItemsd(keys=crop_roi_key), # Memory cleanup
                # DEBUGGING: Log image shape after cropping ROI
                t.LogShaped(keys=image_key, name=self.logger.name, prefix='Cropped ROI Image') if self.debug else None,
            ]) if self.num_crop_rois > 0 else None,
            # Pad if smaller than min_size
            t.StaticCompose([
                mt.SpatialPadd(
                    keys=image_key + mask_key, spatial_size=self.cfg.preprocess.min_size, mode='constant'
                ),
                # DEBUGGING: Log image shape after padding
                t.LogShaped(keys=image_key, name=self.logger.name, prefix='Padded Image') if self.debug else None,
            ]) if self.cfg.preprocess.min_size else None,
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


def test_PanTSDataLoader():
    from utils import setup_logger, TraceObjectsOnly
    from monai.utils import WorkflowProfiler
    import torch.multiprocessing as mp
    mp.set_sharing_strategy('file_system')

    # os.environ["MONAI_DEBUG"] = "True"
    cfg = {
        "run_dir": "runs",
        "dataset": {
            "data_dir": "datasets/PanTS",
            "metadata_path": "datasets/PanTS/metadata_mini_1.csv",
            "roi_names": ["adrenal_gland_left", "adrenal_gland_right", "aorta", "bladder", "celiac_artery", "colon",
                          "common_bile_duct", "duodenum", "femur_left", "femur_right", "gall_bladder", "kidney_left",
                          "kidney_right", "liver", "lung_left", "lung_right", "pancreas", "pancreas_body",
                          "pancreas_head", "pancreas_tail", "pancreatic_duct", "pancreatic_lesion", "postcava",
                          "prostate", "spleen", "stomach", "superior_mesenteric_artery", "veins"]
        },
        "preprocess": {
            "spacing": [1.25, 1.25, 1.25],
            "orientation": "RAS",
            "intensity_range": [-175, 250],
            "zscore_normalize": False,
            "crop_roi_name": ["pancreas", "pancreas_body", "pancreas_head", "pancreas_tail"],
            "crop_roi_margin": 50,
            "min_size": [64, 64, 64]
        },
        "train": {
            "batch_size": 1,
            "num_workers": 0,
            "patch_size": [64, 64, 64],
            "patch_per_sample": 2,
            "patch_fg_num": 1,
            "patch_fg_class": "pancreatic_lesion"
        },
        "eval": {
            "num_workers": 0
        }
    }

    logger = setup_logger(name="TestPanTSDataLoader", output="runs/loader_log.txt", debug=True)
    train_loader = PanTSSegTrainDataLoader(cfg, logger, seed=0, debug=True)
    eval_loader = PanTSSegEvalDataLoader(cfg, logger, debug=True)
    print("Train data loader ....")
    with WorkflowProfiler(TraceObjectsOnly(train_loader.transforms)) as wp:
        for _ in train_loader:
            print(wp.get_times_summary_pd().to_string())
    print("Eval data loader ....")
    with WorkflowProfiler(TraceObjectsOnly(eval_loader.transforms)) as wp:
        for _ in eval_loader:
            print(wp.get_times_summary_pd().to_string())


if __name__ == "__main__":
    test_PanTSDataLoader()
