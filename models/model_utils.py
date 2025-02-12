from torch.nn.parallel import DistributedDataParallel

from utils import get_world_size, get_local_rank


def create_ddp_model(model, **kwargs):
    """
    Create a DistributedDataParallel model if there are >1 processes.

    Args:
        model: a torch.nn.Module
        kwargs: other arguments of :module:`torch.nn.parallel.DistributedDataParallel`.
    """  # noqa
    if get_world_size() == 1:
        return model
    if "device_ids" not in kwargs:
        kwargs["device_ids"] = [get_local_rank()]
    ddp = DistributedDataParallel(model, **kwargs)
    return ddp
