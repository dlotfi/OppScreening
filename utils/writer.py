from torch.utils.tensorboard import SummaryWriter

from utils.comm import get_rank


class TensorboardWriter:
    def __init__(self, output):
        distributed_rank = get_rank()
        self.writer = SummaryWriter(log_dir=output) if distributed_rank == 0 else None

    def add_scalar(self, tag, scalar_value, global_step=None, walltime=None):
        if self.writer is not None:
            self.writer.add_scalar(tag, scalar_value, global_step, walltime)

    def add_scalars(self, main_tag, tag_scalar_dict, global_step=None, walltime=None):
        if self.writer is not None:
            self.writer.add_scalars(main_tag, tag_scalar_dict, global_step, walltime)

    def close(self):
        if self.writer is not None:
            self.writer.close()

    def flush(self):
        if self.writer is not None:
            self.writer.flush()
