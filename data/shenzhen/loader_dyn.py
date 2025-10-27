import os
from abc import ABC

import pandas as pd
import torch
import monai.transforms as mt
from monai.data import MetaTensor
from monai.utils import MetaKeys

import data.transforms as t
import data.shenzhen.transforms as st
from data.augmentations import Augmentationsd
from data.shenzhen.common import get_dataset_categories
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
        return data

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
        super().__init__(cfg, logger, seed=seed, debug=debug, keep_meta=False, split=cfg.train.split or "TRAIN")

    def _get_transforms(self):
        image_key = ['image']
        roi_keys = ['roi_a', 'roi_p', 'roi_d']
        mask_key = ['mask']
        crop_roi_key = ['crop_roi'] if self.cfg.preprocess.crop_roi else []
        
        transforms = [
            # DEBUGGING: Log image path
            t.LogFileNamed(keys=image_key, name=self.logger.name, prefix='Loading Image') if self.debug else None,
            t.DefaultInitTransformsd(
                keys=image_key + roi_keys + crop_roi_key,
                label_keys=roi_keys + crop_roi_key,
                spacing=self.cfg.preprocess.spacing,
                orientation=self.cfg.preprocess.orientation,
                missing_keys_handler=self._add_default_mask,
                resample_labels_to_match_images=True,
                image_only=not self.debug,
                intensity_range=self.cfg.preprocess.intensity_range,
                zscore_normalize=self.cfg.preprocess.zscore_normalize,
                # log_stats=logger.name if debug else False
            ),
            # DEBUGGING: Log image shape after loading
            t.LogShaped(keys=image_key, name=self.logger.name, prefix='Loaded Image') if self.debug else None,
            # Ensemble ROIs into a single mask
            t.StaticCompose([
                st.MultiLabelToBinaryMaskd(
                    keys=roi_keys,
                    name=mask_key[0],
                    valid_labels_key='valid_rois',
                    ensemble_method='average'
                ),
                mt.DeleteItemsd(keys=roi_keys), # Memory cleanup
            ]),
            # Crop the non-empty part of the image
            t.StaticCompose([
                mt.CropForegroundd(keys=image_key + mask_key + crop_roi_key, source_key=image_key[0], allow_smaller=True),
                # DEBUGGING: Log image shape after cropping the foreground
                t.LogShaped(keys=image_key, name=self.logger.name, prefix='Cropped Foreground Image') if self.debug else None,
            ]),
            # Crop the ROI (Pancreas and its surrounding area) if provided
            t.StaticCompose([
                mt.CropForegroundd(keys=image_key + mask_key, source_key=crop_roi_key[0], margin=self.cfg.preprocess.crop_roi_margin or 0, allow_smaller=True),
                mt.DeleteItemsd(keys=crop_roi_key), # Memory cleanup
                # DEBUGGING: Log image shape after cropping ROI
                t.LogShaped(keys=image_key, name=self.logger.name, prefix='Cropped ROI Image') if self.debug else None,
            ]) if self.cfg.preprocess.crop_roi else None,
            # Find positions having the criteria as foreground and background
            t.StaticCompose([
                st.FgBgThresholdToIndicesd(
                    keys=mask_key,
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
                # image_key=image_key[0],
                # mask_key='mask',
                patch_size=self.cfg.train.patch_size,
                patch_per_sample=self.cfg.train.patch_per_sample,
                patch_fg_num=self.cfg.train.patch_fg_num,
                fg_indices_key='mask_fg_indices',
                bg_indices_key='mask_bg_indices'
            ),
            # Apply augmentations
            Augmentationsd(keys=image_key + mask_key, image_keys=image_key),
            # Create a global label for each patch based on the mask
            st.BinaryMaskToGlobalLabeld(
                keys=mask_key,
                output_postfix='_label',
                threshold=self.cfg.train.patch_fg_threshold,
                category_key='category'
            ),
            t.RenameItemsd(mappings={'mask_label': 'label'}),
            # DEBUGGING: Save the images and masks for debugging purposes
            t.SafeSaveImaged(
                keys=image_key + mask_key, output_dir=os.path.join(self.cfg.run_dir, "train_saved_samples")
            ) if self.debug else None,
            t.DefaultFinalTransformsd(keys=image_key + mask_key + ['label'], cleanup_keys=not self.debug)
        ]
        return transforms


class ShenzhenClsEvalDataLoaderDyn(ShenzhenBaseDataLoaderDyn):
    def __init__(self, cfg, logger, debug=False, keep_meta=False):
        super().__init__(cfg, logger, seed=0, debug=debug, keep_meta=keep_meta, split=cfg.eval.split or "TEST")

    def _get_transforms(self):
        image_key = ['image']
        roi_keys = ['roi_a', 'roi_p', 'roi_d']
        mask_key = ['mask']
        crop_roi_key = ['crop_roi'] if self.cfg.preprocess.crop_roi else []

        transforms = [
            # DEBUGGING: Log image path
            t.LogFileNamed(keys=image_key, name=self.logger.name, prefix='Loading Image') if self.debug else None,
            t.DefaultInitTransformsd(
                keys=image_key + roi_keys + crop_roi_key,
                label_keys=roi_keys + crop_roi_key,
                spacing=self.cfg.preprocess.spacing,
                orientation=self.cfg.preprocess.orientation,
                missing_keys_handler=self._add_default_mask,
                resample_labels_to_match_images=True,
                image_only=not (self.debug or self.keep_meta),
                intensity_range=self.cfg.preprocess.intensity_range,
                zscore_normalize=self.cfg.preprocess.zscore_normalize,
                log_stats=self.logger.name if self.debug else False
            ),
            # DEBUGGING: Log image shape after loading
            t.LogShaped(keys=image_key, name=self.logger.name, prefix='Loaded Image') if self.debug else None,
            # Ensemble ROIs into a single mask
            t.StaticCompose([
                st.MultiLabelToBinaryMaskd(
                    keys=roi_keys,
                    name=mask_key[0],
                    valid_labels_key='valid_rois',
                    ensemble_method='average'
                ),
                mt.DeleteItemsd(keys=roi_keys),  # Memory cleanup
            ]),
            # Crop the non-empty part of the image
            mt.CropForegroundd(keys=image_key + mask_key + crop_roi_key, source_key=image_key[0], allow_smaller=True),
            # Crop the ROI (Pancreas and its surrounding area) if provided
            t.StaticCompose([
                mt.CropForegroundd(keys=image_key + mask_key, source_key=crop_roi_key[0],
                                   margin=self.cfg.preprocess.crop_roi_margin or 0, allow_smaller=True),
                mt.DeleteItemsd(keys=crop_roi_key),  # Memory cleanup
            ]) if self.cfg.preprocess.crop_roi else None,
            # Multiply 'mask' by 'category' to create a class-specific mask
            st.MultiplyMaskByCatd(mask_key=mask_key[0], category_key='category'),
            t.RenameItemsd(mappings={'category': 'label'}),
            # DEBUGGING: Save images and masks for debugging purposes
            t.SafeSaveImaged(
                keys=image_key + mask_key, output_dir=os.path.join(self.cfg.run_dir, "eval_saved_samples")
            ) if self.debug else None,
            t.DefaultFinalTransformsd(keys=image_key + mask_key + ['label'], cleanup_keys=not self.debug)
        ]
        return transforms


class ShenzhenSegTrainDataLoaderDyn(ShenzhenBaseDataLoaderDyn):
    def __init__(self, cfg, logger, seed, debug=False):
        super().__init__(cfg, logger, seed=seed, debug=debug, keep_meta=False, split=cfg.train.split or "TRAIN")

    def _get_transforms(self):
        image_key = ['image']
        roi_keys = ['roi_a', 'roi_p', 'roi_d']
        mask_key = ['mask']
        crop_roi_key = ['crop_roi'] if self.cfg.preprocess.crop_roi else []

        transforms = [
            # DEBUGGING: Log image path
            t.LogFileNamed(keys=image_key, name=self.logger.name, prefix='Loading Image') if self.debug else None,
            t.DefaultInitTransformsd(
                keys=image_key + roi_keys + crop_roi_key,
                label_keys=roi_keys + crop_roi_key,
                spacing=self.cfg.preprocess.spacing,
                orientation=self.cfg.preprocess.orientation,
                missing_keys_handler=self._add_default_mask,
                resample_labels_to_match_images=True,
                image_only=not self.debug,
                intensity_range=self.cfg.preprocess.intensity_range,
                zscore_normalize=self.cfg.preprocess.zscore_normalize,
                # log_stats=logger.name if debug else False
            ),
            # DEBUGGING: Log image shape after loading
            t.LogShaped(keys=image_key, name=self.logger.name, prefix='Loaded Image') if self.debug else None,
            # Ensemble ROIs into a single mask
            t.StaticCompose([
                st.MultiLabelToBinaryMaskd(
                    keys=roi_keys,
                    name=mask_key[0],
                    valid_labels_key='valid_rois',
                    ensemble_method='average'
                ),
                mt.DeleteItemsd(keys=roi_keys),  # Memory cleanup
                # Make the binary mask discrete for segmentation task
                mt.AsDiscreted(keys=mask_key[0], threshold=0.5),
            ]),
            # Crop the non-empty part of the image
            t.StaticCompose([
                mt.CropForegroundd(keys=image_key + mask_key + crop_roi_key, source_key=image_key[0], allow_smaller=True),
                # DEBUGGING: Log image shape after cropping the foreground
                t.LogShaped(keys=image_key, name=self.logger.name, prefix='Cropped Foreground Image') if self.debug else None,
            ]),
            # Crop the ROI (Pancreas and its surrounding area) if provided
            t.StaticCompose([
                mt.CropForegroundd(keys=image_key + mask_key, source_key=crop_roi_key[0], margin=self.cfg.preprocess.crop_roi_margin or 0, allow_smaller=True),
                mt.DeleteItemsd(keys=crop_roi_key),  # Memory cleanup
                # DEBUGGING: Log image shape after cropping ROI
                t.LogShaped(keys=image_key, name=self.logger.name, prefix='Cropped ROI Image') if self.debug else None,
            ]) if self.cfg.preprocess.crop_roi else None,
            # Random patch sampling
            t.RandomPatchd(
                keys=image_key + mask_key,
                # image_key=image_key[0],
                mask_key=mask_key[0],
                patch_size=self.cfg.train.patch_size,
                patch_per_sample=self.cfg.train.patch_per_sample,
                patch_fg_num=self.cfg.train.patch_fg_num
            ),
            # Apply augmentations
            Augmentationsd(keys=image_key + mask_key, image_keys=image_key),
            # Multiply 'mask' by 'category' to create a class-specific mask
            st.MultiplyMaskByCatd(mask_key=mask_key[0], category_key='category'),
            # DEBUGGING: Save the images and masks for debugging purposes
            t.SafeSaveImaged(
                keys=image_key + mask_key, output_dir=os.path.join(self.cfg.run_dir, "train_saved_samples")
            ) if self.debug else None,
            t.DefaultFinalTransformsd(keys=image_key + mask_key, cleanup_keys=not self.debug)
        ]
        return transforms


class ShenzhenSegEvalDataLoaderDyn(ShenzhenBaseDataLoaderDyn):
    def __init__(self, cfg, logger, debug=False, keep_meta=False):
        super().__init__(cfg, logger, seed=0, debug=debug, keep_meta=keep_meta, split=cfg.eval.split or "TEST")

    def _get_transforms(self):
        image_key = ['image']
        roi_keys = ['roi_a', 'roi_p', 'roi_d']
        mask_key = ['mask']
        crop_roi_key = ['crop_roi'] if self.cfg.preprocess.crop_roi else []

        transforms = [
            # DEBUGGING: Log image path
            t.LogFileNamed(keys=image_key, name=self.logger.name, prefix='Loading Image') if self.debug else None,
            t.DefaultInitTransformsd(
                keys=image_key + roi_keys + crop_roi_key,
                label_keys=roi_keys + crop_roi_key,
                spacing=self.cfg.preprocess.spacing,
                orientation=self.cfg.preprocess.orientation,
                missing_keys_handler=self._add_default_mask,
                resample_labels_to_match_images=True,
                image_only=not (self.debug or self.keep_meta),
                intensity_range=self.cfg.preprocess.intensity_range,
                zscore_normalize=self.cfg.preprocess.zscore_normalize,
                log_stats=self.logger.name if self.debug else False
            ),
            # DEBUGGING: Log image shape after loading
            t.LogShaped(keys=image_key, name=self.logger.name, prefix='Loaded Image') if self.debug else None,
            # Ensemble ROIs into a single mask
            t.StaticCompose([
                st.MultiLabelToBinaryMaskd(
                    keys=roi_keys,
                    name=mask_key[0],
                    valid_labels_key='valid_rois',
                    ensemble_method='average'
                ),
                mt.DeleteItemsd(keys=roi_keys),  # Memory cleanup
                # Make the binary mask discrete for segmentation task
                mt.AsDiscreted(keys=mask_key[0], threshold=0.5),
            ]),
            # Crop the non-empty part of the image
            mt.CropForegroundd(keys=image_key + mask_key + crop_roi_key, source_key=image_key[0], allow_smaller=True),
            # Crop the ROI (Pancreas and its surrounding area) if provided
            t.StaticCompose([
                mt.CropForegroundd(keys=image_key + mask_key, source_key=crop_roi_key[0],
                                   margin=self.cfg.preprocess.crop_roi_margin or 0, allow_smaller=True),
                mt.DeleteItemsd(keys=crop_roi_key),  # Memory cleanup
            ]) if self.cfg.preprocess.crop_roi else None,
            # Multiply 'mask' by 'category' to create a class-specific mask
            st.MultiplyMaskByCatd(mask_key=mask_key[0], category_key='category'),
            t.RenameItemsd(mappings={'category': 'label'}),
            # DEBUGGING: Save images and masks for debugging purposes
            t.SafeSaveImaged(
                keys=image_key + mask_key, output_dir=os.path.join(self.cfg.run_dir, "eval_saved_samples")
            ) if self.debug else None,
            t.DefaultFinalTransformsd(keys=image_key + mask_key + ['label'], cleanup_keys=not self.debug)
        ]
        return transforms


def test_ShenzhenDynamicDataLoader():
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
            "patch_size": (96, 96, 48),
            "patch_per_sample": 4,
            "patch_fg_num": 3,
            "patch_fg_threshold": 0.001,
        },
        "eval": {
            "binary_category": True,
            "num_workers": 0
        }
    }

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
