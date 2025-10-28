import os
import inspect

import torch

from utils import get_rank, NameValuePair, Config


class CheckpointSaver:
    def __init__(self, cfg, logger):
        self.cfg = Config(cfg)
        self.distributed_rank = get_rank()
        self.checkpoint_dir = os.path.join(self.cfg.run_dir, "checkpoints")
        self.logger = logger

    def save(self, model, optimizer, lr_scheduler, epoch: int, metrics_data, postfix: str,
             best_metric: NameValuePair = None, best_epoch: int = None):
        if self.distributed_rank != 0:
            return
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(self.checkpoint_dir, f"checkpoint_{postfix}.pth")
        state = {
            'config': self.cfg.to_dict(),
            'state_dict': model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
            'epoch': epoch,
            'optimizer': optimizer.state_dict() if optimizer is not None else None,
            'lr_scheduler': lr_scheduler.state_dict() if lr_scheduler is not None else None,
            'metrics': metrics_data
        }
        if best_metric is not None:
            state['best_metric'] = {best_metric.name: best_metric.value}
            state['best_epoch'] = best_epoch
        torch.save(state, checkpoint_path)
        self.logger.info(f"Checkpoint was saved to '{checkpoint_path}'")

    def _load_state_dict(self, model, checkpoint):
        if hasattr(model, 'module'):
            model = model.module
        if hasattr(model, 'load_weights'):
            self.logger.info(f"Using custom load_weights method of model '{model.__class__.__name__}'.")
            # Check if 'logger' is an argument of load_weights
            sig = inspect.signature(model.load_weights)
            if 'logger' in sig.parameters:
                model.load_weights(checkpoint, logger=self.logger)
            else:
                model.load_weights(checkpoint)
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
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
            self.logger.warn("Could not load model in strict mode. Trying non-strict." +
                             f" Missing keys: {missing_keys}" if missing_keys else "" +
                             f" Unexpected keys: {unexpected_keys}" if unexpected_keys else "")


    def load(self, checkpoint_path, model, optimizer=None, lr_scheduler=None, just_model_state=False):
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'), weights_only=False)
        self._load_state_dict(model, checkpoint)
        if just_model_state:
            self.logger.info(f"Model state was loaded from '{checkpoint_path}'")
            return
        optimizer_state = checkpoint.pop('optimizer')
        if optimizer is not None:
            if optimizer_state is None:
                self.logger.warn("No optimizer state found in checkpoint.")
            else:
                optimizer.load_state_dict(optimizer_state)
        lr_scheduler_state = checkpoint.pop('lr_scheduler', None)
        if lr_scheduler is not None:
            if lr_scheduler_state is None:
                self.logger.warn("No lr_scheduler state found in checkpoint.")
                lr_scheduler.last_epoch = checkpoint.get("epoch", 0) - 1
            else:
                lr_scheduler.load_state_dict(lr_scheduler_state)
        self.logger.info(f"Checkpoint was loaded from '{checkpoint_path}'")
        if 'best_metric' in checkpoint:
            # {METRIC_NAME: METRIC_VALUE} -> NameValuePair(METRIC_NAME, METRIC_VALUE)
            checkpoint['best_metric'] = NameValuePair(
                *next(iter(checkpoint['best_metric'].items())))
        return checkpoint
