import os
import time
from datetime import datetime
from typing import List

from monai.metrics import LossMetric

import torch

from data import EvalPartitionedDataLoader
from models import build_model, create_ddp_model
from utils import get_torch_device, setup_logger, set_deterministic
from .checkpoint import CheckpointSaver
from .losses import build_loss
from .metric import MetricBase, CumulativeMetricWrapper


class DefaultEvaluator:
    def __init__(self, cfg, debug, **kwargs):
        self.cfg = cfg
        self.debug = debug
        # Populate all the attributes with the provided kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)
        # Initialize those not provided
        if not hasattr(self, "logger"):
            self.logger = self.build_logger(self.cfg)
        if not hasattr(self, "seed"):
            self.seed = set_deterministic(
                self.cfg.seed, self.cfg.deterministic_algorithms, self.logger)
        if not hasattr(self, "device"):
            self.device = get_torch_device()
        if not hasattr(self, "eval_loader"):
            self.eval_loader = self.build_eval_loader(
                self.cfg, self.logger, self.debug)
        if not hasattr(self, "model"):
            self.model = self.build_model(self.cfg).to(self.device)
            self.model = create_ddp_model(self.model)
            checkpoint_saver = self.build_checkpoint_saver(self.cfg, self.logger)
            ckpt_path = kwargs.get("ckpt_path", None) or self.model.weights_path
            if ckpt_path:
                checkpoint_saver.load(ckpt_path, self.model, just_model_state=True)
            else:
                raise ValueError("No checkpoint path provided")
        if not hasattr(self, "metrics"):
            self.metrics = self.build_metrics(self.cfg)

    @classmethod
    def build_logger(cls, cfg):
        return setup_logger(cfg.run_dir)

    @classmethod
    def build_checkpoint_saver(cls, cfg, logger):
        return CheckpointSaver(cfg, logger)

    @classmethod
    def build_eval_loader(cls, cfg, logger, debug):
        return EvalPartitionedDataLoader(cfg, logger, debug)

    @classmethod
    def build_model(cls, cfg):
        return build_model(cfg.model, cfg.dataset.num_classes, cfg.deterministic_algorithms)

    @classmethod
    def build_loss(cls, cfg):
        return build_loss(cfg.loss, cfg.model.deep_supervision)

    @classmethod
    def build_metrics(cls, cfg) -> List[MetricBase]:
        return [
            CumulativeMetricWrapper(LossMetric(cls.build_loss(cfg)), name="Loss")
        ]

    @torch.no_grad()
    def evaluate_batch(self, batch_data):
        images = batch_data['image'].to(self.device)
        labels = batch_data['label'].to(self.device)
        with torch.amp.autocast(self.device.type):
            prediction = self.model(images)
            for metric in self.metrics:
                if metric.require_binarized_pred:
                    prediction = torch.sigmoid(prediction) > 0.5
                metric.accumulate(prediction, labels)

    @torch.no_grad()
    def evaluate(self, log_results=False):
        self.logger.info(f"Start Evaluation at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self.model.eval()
        start = time.time()
        for batch_data in self.eval_loader:
            self.evaluate_batch(batch_data)
        metrics_data = {}
        for metric in self.metrics:
            metrics_data[metric.name] = metric.aggregate()
            metric.reset()

        eval_time = time.time() - start
        if log_results:
            # --------- logging evaluation result ----------
            metrics_str = "\n".join(m.format_for_log(metrics_data[m.name]) for m in self.metrics)
            self.logger.info(
                f"Evaluation-Time {eval_time:.3f}\n" +
                metrics_str
            )

        return metrics_data, eval_time
