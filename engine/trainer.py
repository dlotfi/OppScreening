import os
import time
from datetime import datetime
from typing import List

from monai.metrics import LossMetric

import torch

from data import TrainPartitionedDataLoader, EvalPartitionedDataLoader
from models import build_model, create_ddp_model
from utils import is_main_process, get_torch_device, setup_logger, log_config, \
    set_deterministic, AverageMeter, TensorboardWriter
from .checkpoint import CheckpointSaver
from .evaluator import DefaultEvaluator
from .losses import build_loss
from .metric import MetricBase, CumulativeMetricWrapper
from .optimizers import build_optimizer
from .schedulers import build_scheduler


class DefaultTrainer:
    def __init__(self, cfg, debug, **kwargs):
        self.cfg = cfg
        self.debug = debug
        if is_main_process():
            os.makedirs(self.cfg.run_dir, exist_ok=True)
        # Populate all the attributes with the provided kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)
        # Initialize those not provided
        if not hasattr(self, "writer"):
            self.writer = self.build_writer(self.cfg)
        if not hasattr(self, "logger"):
            self.logger = self.build_logger(self.cfg)
        if not hasattr(self, "seed"):
            self.seed = set_deterministic(
                self.cfg.seed, self.cfg.deterministic_algorithms, self.logger)
        if not hasattr(self, "checkpoint_saver"):
            self.checkpoint_saver = self.build_checkpoint_saver(self.cfg, self.logger)
        if not hasattr(self, "device"):
            self.device = get_torch_device()
        if not hasattr(self, "scaler"):
            self.scaler = torch.amp.GradScaler(self.device.type)
        if not hasattr(self, "train_loader"):
            self.train_loader = self.build_train_loader(
                self.cfg, self.logger, self.seed, self.debug)
        if not hasattr(self, "model"):
            self.model = self.build_model(self.cfg).to(self.device)
            self.model = create_ddp_model(self.model)
        if not hasattr(self, "criterion"):
            self.criterion = self.build_loss(self.cfg).to(self.device)
        if not hasattr(self, "optimizer"):
            self.optimizer = self.build_optimizer(self.cfg, self.model)
        if not hasattr(self, "lr_scheduler"):
            self.lr_scheduler = self.build_scheduler(self.cfg, self.optimizer)
        if not hasattr(self, "metrics"):
            self.metrics = self.build_metrics(self.cfg)
        if not hasattr(self, "evaluator"):
            self.evaluator = self.build_evaluator(
                self.cfg, self.debug, self.logger, self.seed,
                self.device, self.model, self.metrics)
        self.start_epoch = 1
        self.best_metric = -1
        self.main_metric = self.metrics[0]  # Always assume the first metric is the main
        self.best_epoch = -1

    @classmethod
    def build_writer(cls, cfg):
        return TensorboardWriter(cfg.run_dir)

    @classmethod
    def build_logger(cls, cfg):
        return setup_logger(cfg.run_dir)

    @classmethod
    def build_checkpoint_saver(cls, cfg, logger):
        return CheckpointSaver(cfg, logger)

    @classmethod
    def build_train_loader(cls, cfg, logger, seed, debug):
        return TrainPartitionedDataLoader(cfg, logger, seed, debug)

    @classmethod
    def build_eval_loader(cls, cfg, logger, debug):
        return EvalPartitionedDataLoader(cfg, logger, debug)

    @classmethod
    def build_model(cls, cfg):
        return build_model(cfg.model, cfg.dataset.num_classes, cfg.deterministic_algorithms)

    @classmethod
    def build_loss(cls, cfg):
        return build_loss(cfg.train.loss, cfg.model.deep_supervision)

    @classmethod
    def build_optimizer(cls, cfg, model):
        return build_optimizer(cfg.train.optimizer, model.parameters())

    @classmethod
    def build_scheduler(cls, cfg, optimizer):
        return build_scheduler(cfg.train.scheduler, optimizer, cfg.train.max_epochs)

    @classmethod
    def build_metrics(cls, cfg) -> List[MetricBase]:
        return [
            CumulativeMetricWrapper(LossMetric(cls.build_loss(cfg)), name="Loss")
        ]

    @classmethod
    def build_evaluator(cls, cfg, debug, logger, seed, device, model, metrics):
        eval_loader = cls.build_eval_loader(cfg, logger, debug)
        return DefaultEvaluator(cfg, debug, logger=logger, seed=seed, device=device,
                                eval_loader=eval_loader, model=model, metrics=metrics)

    def resume_or_load(self, resume=True):
        """
        If `resume==True` and `cfg.train.resume_path` provides a checkpoint path,
        resume from the file. Resuming means loading all available states (eg. optimizer and
        scheduler) and update epoch counter from the checkpoint. ``cfg.model.weights_path``
        will not be used.

        Otherwise, this is considered as an independent training. The method will load model
        weights from the file `cfg.model.weights_path` (but will not load other states) and start
        from epoch 0.

        Args:
            resume (bool): whether to do resume or not
        """
        if resume and self.cfg.train.resume_path:
            extra_info = self.checkpoint_saver.load(
                self.cfg.train.resume_path, self.model, self.optimizer)
            self.start_epoch = extra_info["epoch"] + 1
            if extra_info["best_metric"] is not None:
                main_metric_name, self.best_metric = \
                    list(extra_info["best_metric"].items())[0]
                self.main_metric = next(m for m in self.metrics if m.name == main_metric_name)
                self.best_epoch = extra_info["best_epoch"]
            self.logger.info(f"Resume training from epoch {self.start_epoch}...")
        elif self.cfg.model.weights_path:
            self.checkpoint_saver.load(self.cfg.model.weights_path, self.model)

    def train_batch(self, batch_data):
        self.model.train()

        start = time.time()
        self.optimizer.zero_grad()
        images = batch_data['image'].to(self.device)
        labels = batch_data['label'].to(self.device)
        with torch.amp.autocast(self.device.type):
            prediction = self.model(images)
            loss = self.criterion(prediction, labels)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        lr = self.optimizer.param_groups[0]['lr']
        return loss.item(), lr, time.time() - start

    def train(self):
        self.logger.info(f"Start Training at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        log_config(self.cfg, True, self.logger)
        # ---------------- training loop -----------------
        data_time = AverageMeter()
        batch_time = AverageMeter()
        loss_meter = AverageMeter()
        log_per_epoch = self.cfg.train.log_freq is None
        log_freq = self.cfg.train.log_freq if not log_per_epoch else len(self.train_loader)
        for epoch in range(self.start_epoch, self.cfg.train.max_epochs + 1):
            start_time_epoch = time.time()
            start_data = time.time()
            for step, batch_data in enumerate(self.train_loader, start=1):
                num_samples = batch_data['image'].size(0)
                data_time.update(time.time() - start_data, num_samples)
                loss, lr, train_batch_time = self.train_batch(batch_data)
                loss_meter.update(loss, num_samples)
                batch_time.update(train_batch_time, num_samples)
                # ------------- logging train status ------------
                if step % log_freq == 0:
                    self.logger.info(
                        f"Train [{epoch}/{self.cfg.train.max_epochs}] " +
                        (f"Step [{step}/{len(self.train_loader)}]\t" if not log_per_epoch else "") +
                        f"Data-Time {data_time.avg:.3f} " +
                        f"Batch-Time {batch_time.avg:.3f} " +
                        f"Loss {loss_meter.avg:.5f} " +
                        f"Learning-Rate {lr:.6f}"
                    )
                    current_step = ((epoch - 1) * len(self.train_loader) + step) if not log_per_epoch else epoch
                    self.writer.add_scalar("train/loss", loss_meter.avg, current_step)
                    self.writer.add_scalar("train/learning_rate", lr, current_step)
                    batch_time.reset()
                    data_time.reset()
                    loss_meter.reset()
                start_data = time.time()
            self.lr_scheduler.step()
            # -------------- validating model ---------------
            metrics_data, val_total_time = self.evaluator.evaluate()
            # --------- logging validation result ----------
            metrics_str = "\n".join(m.format_for_log(metrics_data[m.name]) for m in self.metrics)
            self.logger.info(
                f"Validation [{epoch}/{self.cfg.train.max_epochs}]\t" +
                f"Validation-Time {val_total_time:.3f}\n" +
                metrics_str
            )
            for m in self.metrics:
                for k, v in m.get_values_to_write(metrics_data[m.name]):
                    self.writer.add_scalar(f"valid/{k}", v, epoch)

            main_metric_value = self.main_metric.get_value(metrics_data[self.main_metric.name])
            if main_metric_value > self.best_metric:
                self.best_metric = main_metric_value
                self.best_epoch = epoch
                self.checkpoint_saver.save(
                    self.model, self.optimizer, epoch, metrics_data, "best",
                    {self.main_metric.name: self.best_metric}, self.best_epoch)

            self.logger.info(
                f"End of Epoch {epoch}, Total-Time (Train + Val): '{time.time() - start_time_epoch:.2f}' "
                f"Best {self.main_metric.name} {self.best_metric:.4f} @ epoch '{self.best_epoch}'."
            )
            self.checkpoint_saver.save(
                self.model, self.optimizer, epoch, metrics_data, "final",
                {self.main_metric.name: self.best_metric}, self.best_epoch)

            self.logger.info("-" * 40)
