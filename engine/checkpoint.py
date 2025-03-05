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

    def save(self, model, optimizer, epoch, metrics_data, tag,
             best_metric=None, best_epoch=None):
        if self.distributed_rank != 0:
            return
        checkpoint_path = os.path.join(self.checkpoint_dir, f"checkpoint_{tag}.pth")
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

    def _load_state_dict(self, model, state_dict):
        if hasattr(model, 'module'):
            model = model.module
        # Remove 'module.' prefix from state_dict keys if exists
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('module.'):
                new_state_dict[k[7:]] = v
            else:
                new_state_dict[k] = v
        state_dict = new_state_dict
        try:
            model.load_state_dict(state_dict)
        except RuntimeError:
            missing_keys = \
                set(model.state_dict().keys()) - set(state_dict.keys())
            self.logger.warn("Could not load model in strict mode. Trying non-strict." +
                             (f" Missing keys: {missing_keys}" if missing_keys else ""))
            model.load_state_dict(state_dict, strict=False)

    def load(self, checkpoint_path, model, optimizer=None):
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))
        just_model_weights = 'state_dict' not in checkpoint or set(checkpoint.keys()) == {'state_dict'}
        model_state = checkpoint.pop('state_dict', checkpoint)
        self._load_state_dict(model, model_state)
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
