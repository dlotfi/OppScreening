from typing import List, Sequence, Iterator
import numpy as np
from torch.utils.data import Sampler


class BalancedBatchSampler(Sampler[List[int]]):
    """
    Yield batches with a fixed positive fraction for a binary label.
    - Keeps epoch length ~ len(dataset)//batch_size (does not make epochs longer).
    - If a class is the minority, samples it with replacement as needed.
    - Works on a single partition (rank-local dataset).

    Args:
        labels: sequence of 0/1 per index of the dataset.
        batch_size: per-rank batch size.
        pos_fraction: desired fraction of positives per batch (0.0..1.0).
        seed: base seed for shuffling.
    """
    def __init__(self, labels: Sequence[int], batch_size: int, pos_fraction: float = 0.5, seed: int = 0):
        super().__init__()
        assert 0.0 <= pos_fraction <= 1.0, "pos_fraction must be in [0,1]"
        self.labels = np.asarray(labels, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.pos_fraction = float(pos_fraction)
        total = len(self.labels)
        self.num_batches = max(1, total // self.batch_size)
        self.drop_last = (self.num_batches * self.batch_size < total)
        self.seed = int(seed)
        self.epoch = 0

        self.pos_indices = np.flatnonzero(self.labels == 1)
        self.neg_indices = np.flatnonzero(self.labels == 0)

        # Compute class counts per batch with simple guards
        pos_per = int(round(self.batch_size * self.pos_fraction))
        pos_per = max(0, min(self.batch_size, pos_per))
        neg_per = self.batch_size - pos_per
        # If a class is entirely missing, fall back to the other class
        if len(self.pos_indices) == 0:
            pos_per, neg_per = 0, self.batch_size
        if len(self.neg_indices) == 0:
            pos_per, neg_per = self.batch_size, 0
        self.pos_per_batch = pos_per
        self.neg_per_batch = neg_per

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)

        for _ in range(self.num_batches):
            idxs: list[int] = []

            if self.pos_per_batch > 0:
                replace_pos = len(self.pos_indices) < self.pos_per_batch
                pos_pick = rng.choice(self.pos_indices, size=self.pos_per_batch, replace=replace_pos)
                idxs.extend(pos_pick.tolist())

            if self.neg_per_batch > 0:
                replace_neg = len(self.neg_indices) < self.neg_per_batch
                neg_pick = rng.choice(self.neg_indices, size=self.neg_per_batch, replace=replace_neg)
                idxs.extend(neg_pick.tolist())

            # Shuffle within the batch for randomness
            rng.shuffle(idxs)
            yield idxs
