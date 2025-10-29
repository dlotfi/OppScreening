import os
from dataclasses import dataclass
from datetime import datetime
from typing import Tuple, Callable, Sequence, Dict, Any, Mapping, Hashable, Generator

import torch
from monai.data import dense_patch_slices
from monai.utils import set_determinism, ImageMetaKey

from .comm import get_rank, is_main_process


def average_stats(stats_list: Sequence[Tuple[Dict, int]]) -> Dict:
    """
    Average the statistics in the list.
    args:
        stats_list: list of (stats, count) pairs.
    """
    def _recursive_update(avg_stats, stats, count):
        for key, value in stats.items():
            if isinstance(value, dict):
                if key not in avg_stats:
                    avg_stats[key] = {}
                _recursive_update(avg_stats[key], value, count)
            elif isinstance(value, (int, float)):
                if key not in avg_stats:
                    avg_stats[key] = 0
                avg_stats[key] += value * count
            else:
                raise ValueError(f"Unsupported value type for key '{key}': {type(value)}")

    def _recursive_divide(avg_stats, total_count):
        for key, value in avg_stats.items():
            if isinstance(value, dict):
                _recursive_divide(value, total_count)
            else:
                avg_stats[key] /= total_count

    total_count = sum(count for _, count in stats_list)
    avg_stats = {}

    for stats, count in stats_list:
        _recursive_update(avg_stats, stats, count)

    _recursive_divide(avg_stats, total_count)

    return avg_stats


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
    os.environ["PYTHONHASHSEED"] = str(seed)
    seed = seed + get_rank()
    set_determinism(
        seed=seed,
        use_deterministic_algorithms=deterministic_algorithms,
    )
    torch.cuda.manual_seed_all(seed)
    # torch.backends.cudnn.benchmark = True
    if deterministic_algorithms:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    return seed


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
    torch.Tensor: A tensor of shape (B, H_p, W_p, D_p, N) containing the outputs
    from each overlapping patch.
    """
    # Convert overlap fraction to step size in each dimension
    scan_intervals = [int((1 - o) * r) for o, r in zip([overlap] * 3, roi_size)]

    # Slices along the spatial dimensions only
    patch_slices = dense_patch_slices(inputs.shape[2:], roi_size, scan_intervals)
    total_spatial_patches = len(patch_slices)

    # Infer the number of patches in each dimension by grouping slices
    # (If each dimension has the same count of slices, group them appropriately)
    # For a simple approach, we gather all slices and factor total_patches into H_p, W_p, D_p.
    # This example looks for a perfect cuboid factorization:
    # If no perfect factor is found, additional logic is needed to match your slicing strategy.
    B = inputs.shape[0]

    # Example function to count how many distinct slices along each axis:
    def count_dim_slices(slices, axis):
        return len({(sl[axis].start, sl[axis].stop) for sl in slices})

    h_patches = count_dim_slices(patch_slices, 0)  # H_p
    w_patches = count_dim_slices(patch_slices, 1)  # W_p
    d_patches = count_dim_slices(patch_slices, 2)  # D_p
    assert h_patches * w_patches * d_patches == total_spatial_patches, \
        "Could not match the slice arrangement to H, W, D factors."

    outputs_list = []
    for i in range(0, total_spatial_patches, sw_batch_size):
        batch_slices = patch_slices[i: i + sw_batch_size]
        # Collect each patch from the batch dimension independently
        batch_patch_list = []
        for slice_idx in batch_slices:
            # Slicing: (B, C, h, w, d)
            batch_patch_list.append(inputs[..., slice_idx[0], slice_idx[1], slice_idx[2]])
        batch_patches = torch.cat(batch_patch_list, dim=0)  # (B*b, C, ..., ...), where b = sw_batch_size
        batch_out = predictor(batch_patches)  # (B*b, N)
        outputs_list.append(batch_out)

    # Concatenate all patch results (B*P, N), where P = total_spatial_patches
    patch_outputs = torch.cat(outputs_list, dim=0)

    # Reshape to (B, P, N)
    patch_outputs = patch_outputs.view(B, total_spatial_patches, -1)

    # Finally reshape to (B, H_p, W_p, D_p, N)
    patch_outputs = patch_outputs.view(B, h_patches, w_patches, d_patches, -1)
    return patch_outputs


class TraceObjectsOnly:
    def __init__(self, objects):
        self.objects = objects

    def __call__(self, frame):
        self_obj = frame.f_locals.get("self", None)
        return frame.f_code.co_name == "__call__" and self_obj in self.objects


def get_filename_from_meta(metadict: Dict) -> str:
    """
    Get the filename from the metadata dictionary.
    """
    return metadict[ImageMetaKey.FILENAME_OR_OBJ]


def to_tensor(data, dtype=None, device=None):
    """
    Convert data to a torch tensor with specified dtype and device.
    """
    if data is None:
        return None
    if isinstance(data, torch.Tensor):
        return data.to(dtype=dtype, device=device)
    return torch.tensor(data, dtype=dtype, device=device)


def ensure_sequence(data):
    """
    Ensure the input data is a sequence (list or tuple).
    If it's not, wrap it in a list.
    """
    if isinstance(data, (list, tuple)):
        return data
    if data is None:
        return []
    return [data]


def key_iterator(
        keys, *dicts: Mapping[Hashable, Any] | Any,
        include_key: bool = False,
        only_shared_keys: bool = False
    ) -> Generator:
    """
    Iterate over multiple dictionaries and yield tuples of (value1, value2, ...).
    If `include_key` is True, yield (key, value1, value2, ...).

    Args:
        keys: An iterable of keys to look for in the dictionaries. If None, yields once all values.
        *dicts: Multiple dictionaries to extract values from.
        include_key: Whether to include the key in the yielded tuple.
        only_shared_keys: If True, only yield keys that are present in all dictionaries.
    """
    if not keys:
        yield (None, *dicts) if include_key else tuple(dicts) if len(dicts) > 1 else dicts[0]
        return
    for k in keys:
        vals = tuple(None if d is None else
                     d if isinstance(d, (int, float, str)) else
                     d.get(k, None) for d in dicts)
        if all(v is None for v in vals):
            continue
        if only_shared_keys and any(v is None for v in vals):
            continue
        if include_key:
            yield k, *vals
        else:
            yield vals[0] if len(vals) == 1 else vals


def name_with_key_formatter(metadict: dict, *args):
    subject = get_filename_from_meta(metadict)
    key_name = metadict.get("key", None)
    return {"subject": f"{subject}", "idx": key_name}


def set_requires_grad(module: torch.nn.Module, flag: bool):
    for p in module.parameters():
        p.requires_grad_(flag)


@dataclass(frozen=True)
class NameValuePair:
    name: str
    value: Any


class PBar:
    """
    Wrapper around tqdm progress bar that:
    - Can wrap an iterable and be used directly in a for-loop (like tqdm).
    - Is a no-op on non-main processes, when tqdm is unavailable, or when suppressed.
    - Exposes update and close methods.
    - Can be used as a context manager to auto-close on exit.
    """
    def __init__(self, iterable=None, total: int | None = None, desc: str = "", leave: bool = False, suppressed: bool = False):
        self._iterable = iterable
        self._pbar = None
        if not is_main_process() or suppressed:
            return
        try:
            from tqdm.auto import tqdm
            if iterable is not None:
                # tqdm will auto-update per iteration
                self._pbar = tqdm(iterable, total=total, desc=desc, leave=leave)
            else:
                self._pbar = tqdm(total=total, desc=desc, leave=leave)
        except Exception:
            self._pbar = None

    def __iter__(self):
        # If tqdm wrapped an iterable, delegate to it
        if self._pbar is not None and self._iterable is not None:
            return iter(self._pbar)
        # If no tqdm but we have an iterable, just yield it as-is (no progress shown)
        if self._iterable is not None:
            return iter(self._iterable)
        # No iterable provided; return an empty iterator to avoid crashes
        return iter(())

    def update(self, n: int = 1):
        if self._pbar is not None:
            try:
                self._pbar.update(n)
            except Exception:
                pass
        return self

    def close(self):
        if self._pbar is not None:
            try:
                self._pbar.close()
            except Exception as ex:
                pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __bool__(self):
        return self._pbar is not None
