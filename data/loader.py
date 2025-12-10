import os
from abc import abstractmethod, ABC
from typing import List

import monai.transforms as mt
import pandas as pd
from monai.data import Dataset, CacheDataset, DataLoader, partition_dataset, PersistentDataset, SmartCacheDataset

import data.transforms as t
from data.persist import CompressedPersistentDataset
from data.sampler import BalancedBatchSampler
from utils import get_rank, get_world_size, Config, is_main_process


class PartitionedDataLoader(DataLoader, ABC):
    def __init__(self, cfg, split, seed, logger, debug: bool):
        self.cfg = Config(cfg)
        self.split_config = Config(self.cfg[split])
        self.logger = logger
        self.debug = debug
        if self.split_config.split is None:
            self.split_config.split = "TRAIN" if split == "train" else "TEST"
            logger.warning(f"{self.__class__.__name__}: Data split has not been specified in the config, "
                           f"the data split '{self.split_config.split}' has been selected for '{split}'!")
        if self.split_config.shuffle is None:
            self.split_config.shuffle = split.startswith("train")
            if self.split_config.shuffle:
                logger.warning(f"{self.__class__.__name__}: Enable shuffling data for '{split}', "
                               f"although not specified explicitly in the config!")
        self.category_names = self._get_category_names()
        data_list = self._read_data_list()
        data_stats = self._format_stats_for_log(data_list)
        if data_stats:
            logger.info(f"{self.__class__.__name__}:  {data_stats}")
        data_partition = self._get_data_partition_for_current_process(
            data_list, self.split_config.shuffle, seed, False)
        if self.split_config.batch_size is None:
            self.split_config.batch_size = get_world_size()
        batch_size = self.split_config.batch_size // get_world_size()
        self.transforms = self._get_transforms()
        self.transforms = [t for t in self.transforms if t is not None]
        compose_transform = mt.Compose(
            self.transforms,
            # log_stats=logger.name if debug else False,
            lazy=False  # make sure transforms are not applied lazily, as it causes issues
        )
        if self.split_config.cache_data:
            if isinstance(self.split_config.cache_data, float):
                cache_rate = self.split_config.cache_data
                cache_num_workers = self.split_config.num_workers
                smart_cache_num = None
            else:
                cache_rate = self.split_config.cache_data.rate
                cache_num_workers = self.split_config.cache_data.num_workers or self.split_config.num_workers
                smart_cache_num = self.split_config.cache_data.smart_cache_num
                replace_rate = self.split_config.cache_data.replace_rate or 0.1
                num_init_workers = cache_num_workers // 2
                num_replace_workers = cache_num_workers - num_init_workers
            if not smart_cache_num:
                logger.info(f"{self.__class__.__name__}:  "
                            f"Caching dataset (rate={cache_rate}, num_workers={cache_num_workers}) ...")
                dataset = CacheDataset(
                    data_partition,
                    transform=compose_transform,
                    cache_rate=cache_rate,
                    num_workers=cache_num_workers,
                    progress=is_main_process()
                )
            else:
                logger.info(f"{self.__class__.__name__}:  "
                            f"Smart Caching dataset (rate={cache_rate}, "
                            f"cache_num={smart_cache_num}, replace_rate={replace_rate}, "
                            f"num_init_workers={num_init_workers}, "
                            f"num_replace_workers={num_replace_workers}) ...")
                dataset = SmartCacheDataset(
                    data_partition,
                    transform=compose_transform,
                    cache_rate=cache_rate,
                    cache_num=smart_cache_num,
                    replace_rate=replace_rate,
                    num_init_workers=num_init_workers,
                    num_replace_workers=num_replace_workers,
                    seed=seed,
                    shuffle=self.split_config.shuffle,
                    progress=is_main_process(),
                )
        elif self.split_config.persist_data:
            if isinstance(self.split_config.persist_data, str):
                cache_dir = os.path.join(self.cfg.dataset.data_dir, self.split_config.persist_data)
                compress_level = 0
            else:
                cache_dir = os.path.join(self.cfg.dataset.data_dir, self.split_config.persist_data.dir)
                compress_level = self.split_config.persist_data.compress_level
            if not compress_level:
                logger.info(f"{self.__class__.__name__}:  "
                            f"Persistent dataset (dir='{cache_dir}')")
                dataset = PersistentDataset(
                    data_partition,
                    transform=compose_transform,
                    cache_dir=cache_dir
                )
            else:
                logger.info(f"{self.__class__.__name__}:  "
                            f"Persistent dataset (dir='{cache_dir}', compress_level={compress_level})")
                dataset = CompressedPersistentDataset(
                    data_partition,
                    transform=compose_transform,
                    cache_dir=cache_dir,
                    compression_level=compress_level
                )
        else:
            dataset = Dataset(data_partition, transform=compose_transform)

        # Decide on balanced batch sampling
        batch_sampler = None
        sampler_cfg = self.split_config.sampler
        if sampler_cfg and sampler_cfg.type == "balanced":
            label_key = sampler_cfg.label_key
            pos_fraction = sampler_cfg.pos_fraction
            # Extract binary labels from the partition's raw items (pre-transform)
            labels = []
            for item in data_partition:
                v = item.get(label_key, 0)
                # Accept 0/1, bool, or truthy values; clamp to {0,1}
                lbl = int(bool(v))
                labels.append(1 if lbl == 1 else 0)
            # may drop the last batch to keep the pos_fraction consistent
            batch_sampler = BalancedBatchSampler(
                labels=labels,
                batch_size=batch_size,
                pos_fraction=pos_fraction,
                seed=seed,
            )
            logger.info(f"{self.__class__.__name__}:  Balanced sampling enabled "
                        f"(label_key='{label_key}', pos_fraction={pos_fraction}, "
                        f"num_batches={batch_sampler.num_batches}, "
                        f"pos_per_batch={batch_sampler.pos_per_batch}, "
                        f"dropping_last_batch={batch_sampler.drop_last}).")
            if batch_sampler.pos_per_batch == 0:
                logger.warning(f"{self.__class__.__name__}:  "
                               "Balanced sampling will not sample any positive examples!")
            if batch_sampler.neg_per_batch == 0:
                logger.warning(f"{self.__class__.__name__}:  "
                               "Balanced sampling will not sample any negative examples!")

        logger.info(f"{self.__class__.__name__}:  "
                    f"Number of samples: {len(dataset)}  "
                    f"Batch Size: {batch_size}")

        # Initialize DataLoader with or without batch_sampler
        if batch_sampler is not None:
            super().__init__(
                dataset=dataset,
                batch_sampler=batch_sampler,
                num_workers=self.split_config.num_workers,
                pin_memory=True,
                persistent_workers=True
            )
        else:
            super().__init__(
                dataset=dataset,
                batch_size=batch_size,
                shuffle=self.split_config.shuffle,
                num_workers=self.split_config.num_workers,
                pin_memory=True,
                persistent_workers=True
            )

    @classmethod
    def _get_data_partition_for_current_process(cls, data_list, shuffle, seed, even_divisible):
        return partition_dataset(
            data=data_list,
            num_partitions=get_world_size(),
            shuffle=shuffle,
            seed=seed,
            drop_last=False,
            even_divisible=even_divisible
        )[get_rank()]

    @abstractmethod
    def _get_category_names(self):
        raise NotImplementedError("Subclasses must implement this method")

    @abstractmethod
    def _get_transforms(self) -> List:
        raise NotImplementedError("Subclasses must implement this method")

    @abstractmethod
    def _read_data_list(self) -> List:
        raise NotImplementedError("Subclasses must implement this method")

    def _format_stats_for_log(self, data_list):
        category_stats = {category: 0 for category in self.category_names["CLS"]}
        for data_item in data_list:
            category_stats[self.category_names["CLS"][data_item["category"]]] += 1
        return \
            f"Category Stats (" + \
            ", ".join(f"{category}: {count}" for category, count in category_stats.items()) + ")"



class GenericBaseDataLoader(PartitionedDataLoader, ABC):
    def __init__(self, cfg, logger, seed, debug, split):
        super().__init__(
            cfg=cfg,
            split=split,
            data_list=self._read_data_list(),
            seed=seed,
            logger=logger,
            debug=debug
        )

    def _get_category_names(self):
        return { "CLS": self.cfg.dataset.categories }

    def _read_data_list(self):
        data_dir = self.cfg.dataset.data_dir
        metadata_path = self.cfg.dataset.metadata_path
        data_df = pd.read_csv(metadata_path)
        if self.split_config.fold is not None:
            data_df = data_df[data_df['fold'] in self.split_config.fold]
        data = [
            {
                "image": os.path.join(data_dir, "image", image_info["filename"]),
                "label": os.path.join(data_dir, "label", image_info["filename"]),
            }
            for _, image_info in data_df.iterrows()
        ]
        return data


class GenericTrainDataLoader(GenericBaseDataLoader):
    def __init__(self, cfg, logger, seed, debug=False, split="train"):
        super().__init__(cfg, logger, seed, debug, split=split)

    def _get_transforms(self):
        keys = ['image', 'label']
        transforms = [
            t.DefaultInitTransformsd(
                keys=keys,
                label_keys='label',
                spacing=self.cfg.preprocess.spacing,
                orientation=self.cfg.preprocess.orientation,
                image_only=not self.debug,
                log_stats=self.logger.name if self.debug else False
            ),
            t.RandomPatchd(
                keys=keys,
                image_key='image',
                mask_key='label',
                patch_size=self.cfg.train.patch_size,
                patch_per_sample=self.cfg.train.patch_per_sample,
                patch_fg_num=self.cfg.train.patch_fg_num,
            ),
            t.SafeSaveImaged(
                keys=keys, output_dir=os.path.join(self.cfg.run_dir, f"train_saved_samples")
            ) if self.debug else None,
            t.DefaultFinalTransformsd(keys=keys, cleanup_keys=not self.debug)
        ]
        return transforms


class GenericEvalDataLoader(GenericBaseDataLoader):
    def __init__(self, cfg, logger, debug=False, split="eval"):
        super().__init__(cfg, logger, seed=0, debug=debug, split=split)

    def _get_transforms(self):
        keys = ['image', 'label']
        transforms = [
            t.DefaultInitTransformsd(
                keys=keys,
                label_keys='label',
                spacing=self.cfg.preprocess.spacing,
                orientation=self.cfg.preprocess.orientation,
                image_only=not self.debug,
                log_stats=self.logger.name if self.debug else False
            ),
            t.SafeSaveImaged(
                keys=keys, output_dir=os.path.join(self.cfg.run_dir, f"eval_saved_samples")
            ) if self.debug else None,
            t.DefaultFinalTransformsd(keys=keys, cleanup_keys=not self.debug)
        ]
        return transforms
