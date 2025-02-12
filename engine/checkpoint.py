import os

import torch

from utils import get_rank


class CheckpointSaver:
    def __init__(self, cfg, logger):
        self.cfg = cfg
        self.distributed_rank = get_rank()
        self.checkpoint_dir = os.path.join(self.cfg.run_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.logger = logger

    def save(self, model, optimizer, epoch, metrics_data,
             best_metric=None, best_epoch=None, tag=None):
        if self.distributed_rank != 0:
            return
        tag = "" if not tag else f"_{tag}"
        checkpoint_path = os.path.join(self.checkpoint_dir, f"ckpt_{epoch:05d}{tag}.pth")
        state = {
            'config': self.cfg.__dict__,
            'state_dict': model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
            'epoch': epoch,
            'optimizer': optimizer.state_dict(),
            'metrics': metrics_data
        }
        if best_metric is not None:
            state['best_metric'] = best_metric,
            state['best_epoch'] = best_epoch
        torch.save(state, checkpoint_path)
        self.logger.info(f"Checkpoint was saved to '{checkpoint_path}'")

    def load(self, checkpoint_path, model, optimizer=None):
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))
        just_model_weights = 'state_dict' not in checkpoint
        model_state = checkpoint if just_model_weights else checkpoint.pop('state_dict')
        if hasattr(model, 'module'):
            model.module.load_state_dict(model_state)
        else:
            model.load_state_dict(model_state)
        if just_model_weights:
            self.logger.info(f"Model weights were loaded from '{checkpoint_path}'")
            return
        optimizer_state = checkpoint.pop('optimizer')
        if optimizer is not None:
            optimizer.load_state_dict(optimizer_state)
        extra_info = {
            'config': checkpoint.pop('config'),
            'epoch': checkpoint.pop('epoch'),
            'best_metric': checkpoint.pop('best_metric', None),
            'best_epoch': checkpoint.pop('best_epoch', None),
            **checkpoint
        }
        self.logger.info(f"Checkpoint was loaded from '{checkpoint_path}'")
        return extra_info
