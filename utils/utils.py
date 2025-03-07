import os
from datetime import datetime
from typing import Tuple, Callable

import torch
from monai.data import dense_patch_slices
from monai.utils import set_determinism

from .comm import get_rank


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def set_deterministic(seed, deterministic_algorithms, logger=None):
    """
    Set the random seed for the RNG in torch, numpy and python.

    Args:
        seed (int): if None, will use a strong random seed.
        deterministic_algorithms (bool): whether to use deterministic algorithms.
        logger (logging.Logger): logger to print the generated random seed.
    """
    if seed is None:
        seed = (
            os.getpid()
            + int(datetime.now().strftime("%S%f"))
            + int.from_bytes(os.urandom(2), "big")
        )
        if logger is not None:
            logger.info("Using a generated random seed {}".format(seed))
    set_determinism(
        seed=seed + get_rank(),
        use_deterministic_algorithms=deterministic_algorithms,
    )
    # torch.backends.cudnn.benchmark = True
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic_algorithms:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def sliding_patch_inference(
    inputs: torch.Tensor,
    roi_size: Tuple[int, int, int],
    overlap: float,
    sw_batch_size: int,
    predictor: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    """
    Extract overlapping patches from a 5D tensor and apply a predictor function.

    Parameters:
    - inputs (torch.Tensor): The input tensor of shape (B, C, H, W, D).
    - roi_size (tuple): The desired spatial size of each patch, e.g. (h, w, d).
    - overlap (float): Overlap fraction in each dimension (0.0 to 1.0).
    - sw_batch_size (int): The number of patches to process in each mini-batch.
    - predictor (callable): A function taking a patch (torch.Tensor) as input
      and returning a result for that patch.

    Returns:
    torch.Tensor: A stacked tensor of shape (num_patches, ...) containing
    the outputs from each overlapping patch.
    """
    # Convert overlap fraction to number of overlapping pixels
    overlap_pixels = [int(o * r) for o, r in zip([overlap]*3, roi_size)]

    # Generate overlapping patch slices
    patch_slices = dense_patch_slices(inputs.shape[2:], roi_size, overlap_pixels)
    patch_outputs = []

    # Extract each patch and apply the predictor in mini-batches
    for i in range(0, len(patch_slices), sw_batch_size):
        batch_slices = patch_slices[i : i + sw_batch_size]
        batch_patches = [inputs[..., s[0], s[1], s[2]] for s in batch_slices]
        batch_patches = torch.cat(batch_patches, dim=0)  # shape: (B, C, h, w, d)
        batch_out = predictor(batch_patches)
        patch_outputs.extend(torch.split(batch_out, 1, dim=0))

    # Stack all patch outputs into a single tensor
    return torch.stack(patch_outputs, dim=0)


class TraceObjectsOnly:
    def __init__(self, objects):
        self.objects = objects

    def __call__(self, frame):
        self_obj = frame.f_locals.get("self", None)
        return frame.f_code.co_name == "__call__" and self_obj in self.objects
