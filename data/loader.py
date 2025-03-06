import os
from typing import List

import monai.transforms as mt
import pandas as pd
from monai.data import Dataset, CacheDataset, DataLoader, partition_dataset

from utils import get_rank, get_world_size
from .transforms import DefaultInitTransformsd, DefaultFinalTransformsd, RandomPatchd, SafeSaveImaged


class PartitionedDataLoader(DataLoader):
    def __init__(self, cfg, data_list: List,
                 transforms: List[mt.Transform],
                 seed, logger, shuffle: bool, debug: bool):
        self.cfg = cfg
        self.logger = logger
        self.debug = debug
        self.transforms = [t for t in transforms if t is not None]
        data_partition = self.get_data_partition_for_current_process(data_list, shuffle, seed, False)
        if self.cfg.batch_size is None:
            self.cfg.batch_size = get_world_size()
        batch_size = self.get_batch_size_for_current_process(self.cfg.batch_size, True)
        if self.cfg.cache_rate:
            dataset = CacheDataset(
                data_partition,
                transform=self.transforms,
                cache_rate=self.cfg.cache_rate,
                num_workers=self.cfg.num_workers,
            )
        else:
            dataset = Dataset(data_partition, transform=self.transforms)
        logger.info(f"{self.__class__.__name__} (rank{get_rank()}):  "
                    f"Number of samples: {len(dataset)}  "
                    f"Batch Size: {batch_size}")
        super().__init__(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=self.cfg.num_workers,
            pin_memory=False
        )

    @classmethod
    def get_data_partition_for_current_process(cls, data_list, shuffle, seed, even_divisible):
        return partition_dataset(
            data=data_list,
            num_partitions=get_world_size(),
            shuffle=shuffle,
            seed=seed,
            drop_last=False,
            even_divisible=even_divisible
        )[get_rank()]

    @classmethod
    def get_batch_size_for_current_process(cls, batch_size, even_divisible):
        return len(
            partition_dataset(
                data=list(range(batch_size)),
                num_partitions=get_world_size(),
                shuffle=False,
                drop_last=False,
                even_divisible=even_divisible
            )[get_rank()]
        )


class TrainPartitionedDataLoader(PartitionedDataLoader):
    def __init__(self, cfg, logger, seed, debug=False):
        self.data_dir = cfg.dataset.data_dir
        self.metadata_path = cfg.dataset.metadata_path
        self.eval_fold = cfg.eval.fold
        self.keys = ['image', 'label']
        transforms = [
            DefaultInitTransformsd(
                keys=self.keys,
                label_keys='label',
                spacing=cfg.preprocess.spacing,
                orientation=cfg.preprocess.orientation,
                image_only=not debug
            ),
            RandomPatchd(
                keys=self.keys,
                image_key='image',
                mask_key='label',
                patch_size=cfg.train.patch_size,
                pos_ratio=cfg.train.pos_ratio,
                patch_per_sample=cfg.train.patch_per_sample,
            ),
            SafeSaveImaged(
                keys=self.keys,
                output_dir=os.path.join(cfg.run_dir, f"train_saved_samples")
            ) if debug else None,
            DefaultFinalTransformsd(keys=self.keys, cleanup_keys=not debug)
        ]
        data_list = _read_data_list(
            self.data_dir, self.metadata_path, self.eval_fold, "TRAIN")
        super().__init__(
            cfg.train,
            data_list=data_list,
            transforms=transforms,
            seed=seed,
            logger=logger,
            shuffle=True,
            debug=debug
        )


class EvalPartitionedDataLoader(PartitionedDataLoader):
    def __init__(self, cfg, logger, debug=False):
        self.data_dir = cfg.dataset.data_dir
        self.metadata_path = cfg.dataset.metadata_path
        self.eval_fold = cfg.eval.fold
        self.keys = ['image', 'label']
        transforms = [
            DefaultInitTransformsd(
                keys=self.keys,
                label_keys='label',
                spacing=cfg.preprocess.spacing,
                orientation=cfg.preprocess.orientation,
                image_only=not debug
            ),
            SafeSaveImaged(
                keys=self.keys,
                output_dir=os.path.join(cfg.run_dir, f"eval_saved_samples")
            ) if debug else None,
            DefaultFinalTransformsd(keys=self.keys, cleanup_keys=not debug)
        ]
        data_list = _read_data_list(
            self.data_dir, self.metadata_path, self.eval_fold, "EVAL")
        super().__init__(
            cfg.eval,
            data_list=data_list,
            transforms=transforms,
            seed=0,
            logger=logger,
            shuffle=False,
            debug=debug
        )


def _read_data_list(data_dir, metadata_path, eval_fold, split) -> List:
    data_df = pd.read_csv(metadata_path)
    data_df = data_df[data_df['fold'] != eval_fold] if split == "TRAIN" else \
              data_df[data_df['fold'] == eval_fold]
    data = [
        {
            "image": os.path.join(data_dir, "image", image_info["filename"]),
            "label": os.path.join(data_dir, "label", image_info["filename"]),
        }
        for _, image_info in data_df.iterrows()
    ]
    return data
