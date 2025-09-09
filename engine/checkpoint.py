import os
import inspect

import torch

from utils import get_rank, NameValuePair


class CheckpointSaver:
    def __init__(self, cfg, logger):
        self.cfg = cfg
        self.distributed_rank = get_rank()
        self.checkpoint_dir = os.path.join(self.cfg.run_dir, "checkpoints")
        self.logger = logger

    def save(self, model, optimizer, epoch: int, metrics_data, postfix: str,
             best_metric: NameValuePair = None, best_epoch: int = None):
        if self.distributed_rank != 0:
            return
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(self.checkpoint_dir, f"checkpoint_{postfix}.pth")
        state = {
            'config': self.cfg.to_dict(),
            'state_dict': model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
            'epoch': epoch,
            'optimizer': optimizer.state_dict(),
            'metrics': metrics_data
        }
        if best_metric is not None:
            state['best_metric'] = {best_metric.name: best_metric.value},
            state['best_epoch'] = best_epoch
        torch.save(state, checkpoint_path)
        self.logger.info(f"Checkpoint was saved to '{checkpoint_path}'")

    def _load_state_dict(self, model, checkpoint):
        if hasattr(model, 'module'):
            model = model.module
        if hasattr(model, 'load_from'):
            self.logger.info("Using custom load_from method for model.")
            # Check if 'logger' is an argument of load_from
            sig = inspect.signature(model.load_from)
            if 'logger' in sig.parameters:
                model.load_from(checkpoint, logger=self.logger)
            else:
                model.load_from(checkpoint)
            checkpoint.pop('state_dict', None)
            return
        # Remove 'module.' prefix from state_dict keys if exists
        state_dict = checkpoint.pop('state_dict', checkpoint)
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

    def load(self, checkpoint_path, model, optimizer=None, just_model_state=False):
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'), weights_only=False)
        self._load_state_dict(model, checkpoint)
        if just_model_state:
            self.logger.info(f"Model state was loaded from '{checkpoint_path}'")
            return
        optimizer_state = checkpoint.pop('optimizer')
        if optimizer is not None:
            optimizer.load_state_dict(optimizer_state)
        self.logger.info(f"Checkpoint was loaded from '{checkpoint_path}'")
        if 'best_metric' in checkpoint:
            # {METRIC_NAME: METRIC_VALUE} -> NameValuePair(METRIC_NAME, METRIC_VALUE)
            checkpoint['best_metric'] = NameValuePair(
                *next(iter(checkpoint['best_metric'].items())))
        return checkpoint
