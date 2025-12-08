import time
from typing import List

from monai.metrics import LossMetric

import torch

from data import get_eval_loader
from models import build_model, create_ddp_model
from losses import build_loss
from metrics import MetricBase, CumulativeIterationMetricWrapper
from utils import get_torch_device, setup_logger, set_deterministic, NameValuePair, Config, PBar, key_iterator
from .checkpoint import CheckpointSaver


class DefaultEvaluator:
    def __init__(self, cfg, **kwargs):
        self.cfg = Config(cfg)
        # Populate all the attributes with the provided kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)
        # Initialize those not provided
        if not hasattr(self, "keys"):
            self.keys = []
        if not hasattr(self, "debug"):
            self.debug = False
        if not hasattr(self, "output_results"):
            self.output_results = False
        if not hasattr(self, "no_progress"):
            self.no_progress = False
        if not hasattr(self, "logger"):
            self.logger = self._build_logger(self.cfg)
        if not hasattr(self, "seed"):
            self.seed = set_deterministic(
                self.cfg.seed, self.cfg.deterministic_algorithms, self.logger)
        if not hasattr(self, "device"):
            self.device = get_torch_device()
        if not hasattr(self, "eval_loader"):
            self.eval_loader = self._build_eval_loader(
                self.cfg, self.logger, self.device, self.debug)
        if not hasattr(self, "model"):
            self.model = self._build_model(self.cfg)
            for key, m in self._key_iterator(self.model, include_key=True):
                if key is not None:
                    self.model[key] = create_ddp_model(m.to(self.device))
                else:
                    self.model = create_ddp_model(m.to(self.device))
            checkpoint_saver = self._build_checkpoint_saver(self.cfg, self.logger)
            ckpt_path = kwargs.get("ckpt_path", None) or self.cfg.model.weights_path
            if not ckpt_path:
                raise ValueError("No checkpoint path provided")
            for model, ckpt_path in self._key_iterator(self.model, ckpt_path):
                checkpoint_saver.load(ckpt_path, model, just_model_state=True)
        if not hasattr(self, "metrics"):
            self.metrics = self._build_metrics(self.cfg, self._eval_loader().category_names)

    @classmethod
    def _build_logger(cls, cfg):
        return setup_logger(cfg.run_dir, name="Evaluate")

    @classmethod
    def _build_checkpoint_saver(cls, cfg, logger):
        return CheckpointSaver(cfg, logger)

    @classmethod
    def _build_eval_loader(cls, cfg, logger, device, debug):
        return get_eval_loader(cfg, logger, device, debug, keep_meta=True)

    @classmethod
    def _build_model(cls, cfg):
        return build_model(cfg.model, cfg.deterministic_algorithms)

    @classmethod
    def _build_metrics(cls, cfg, category_names) -> List[MetricBase]:
        loss = build_loss(cfg.eval.loss, cfg.deterministic_algorithms)
        return [CumulativeIterationMetricWrapper(LossMetric(loss), name="Loss")]

    def _key_iterator(self, *args, include_key: bool = False, only_shared_keys: bool = False):
        return key_iterator(self.keys, *args, include_key=include_key, only_shared_keys=only_shared_keys)

    def _get_main_metric_name_value(self, metrics_data) -> NameValuePair:
        main_metric = self.metrics[0]
        return main_metric.get_name_value(metrics_data[main_metric.name])

    @torch.no_grad()
    def _evaluate_batch(self, batch_data):
        self.model.eval()
        images = batch_data['image'].to(self.device)
        labels = batch_data['label'].to(self.device)
        with torch.amp.autocast(self.device.type):
            prediction = self.model(images)
            for metric in self.metrics:
                if metric.require_binarized_pred:
                    prediction = torch.sigmoid(prediction) > 0.5
                metric.accumulate(prediction, labels)

    def _eval_loader(self, pbar: str | bool = False):
        desc = pbar if isinstance(pbar, str) else "Evaluate"
        return PBar(self.eval_loader, desc=desc) if pbar else self.eval_loader

    @torch.no_grad()
    def evaluate(self):
        self.logger.info(f"Start Evaluation ...")
        start = time.time()
        for batch_data in self._eval_loader(pbar=not self.no_progress):
            self._evaluate_batch(batch_data)
        metrics_data = {}
        for metric in self.metrics:
            metrics_data[metric.name] = metric.aggregate()
            metric.reset()

        eval_time = time.time() - start
        if self.output_results:
            # --------- logging evaluation result ----------
            metrics_str = "\n".join(m.format_for_log(metrics_data[m.name]) for m in self.metrics)
            self.logger.info(
                f"Evaluation-Time {eval_time:.3f}\n" +
                metrics_str
            )

        return metrics_data, eval_time
