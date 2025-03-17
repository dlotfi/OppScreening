import time
from typing import List

from monai.metrics import LossMetric

import torch

from data import TrainPartitionedDataLoader, EvalPartitionedDataLoader
from models import build_model, create_ddp_model
from utils import get_torch_device, setup_logger, set_deterministic, average_stats, TensorboardWriter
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
        return setup_logger(cfg.run_dir, name="Train")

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
        return build_model(cfg.model, cfg.deterministic_algorithms)

    @classmethod
    def build_loss(cls, cfg):
        return build_loss(cfg.train.loss)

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
        return DefaultEvaluator(cfg, debug, output_results=False, logger=logger, seed=seed, device=device,
                                eval_loader=eval_loader, model=model, metrics=metrics)

    def resume_or_load(self, ckpt_path=None, resume=False):
        """
        If `resume==True` and  `ckpt_path` provides a checkpoint path, resume from the file. Resuming means
        loading all available states (e.g. optimizer and scheduler) and update epoch counter
        from the checkpoint. ``cfg.model.weights_path`` will not be used.

        Otherwise, this is considered as an independent training. The method will load model
        weights from the file `ckpt_path` or `cfg.model.weights_path` (but will not load other states).

        Args:
            resume (bool): whether to do resume or not.
            ckpt_path (str): path to the checkpoint file to resume or just load the weights from.
        """
        if resume and ckpt_path:
            extra_info = self.checkpoint_saver.load(ckpt_path, self.model, self.optimizer)
            self.start_epoch = extra_info["epoch"] + 1
            if extra_info["best_metric"] is not None:
                main_metric_name, best_metric = \
                    list(extra_info["best_metric"].items())[0]
                if self.main_metric.fullname == main_metric_name:
                    self.best_metric = best_metric
                    self.best_epoch = extra_info["best_epoch"]
                else:
                    self.logger.warning(
                        f"Main metric name '{self.main_metric.fullname}' does not "
                        f"match the one in the checkpoint '{main_metric_name}'. ")
            self.logger.info(f"Resume training from epoch {self.start_epoch}...")
        elif ckpt_path or self.cfg.model.weights_path:
            self.checkpoint_saver.load(
                ckpt_path or self.cfg.model.weights_path, self.model, just_model_state=True)

    def get_train_batch_stats(self, batch_data):
        lr = self.optimizer.param_groups[0]['lr']
        return {
            "learning_rate": lr,
        }

    @classmethod
    def format_stats_for_log(cls, stats_list):
        stats = average_stats(stats_list)
        return \
            f"Data-Time: {stats['data_time']:.3f} " + \
            f"Batch-Time: {stats['batch_time']:.3f} " + \
            f"Loss: {stats['loss']:.5f} " + \
            f"Learning-Rate: {stats['learning_rate']:.6f}"

    @classmethod
    def get_stats_to_write(cls, stats_list):
        stats = average_stats(stats_list)
        return [
            ("loss", stats['loss']),
            ("learning_rate", stats['learning_rate'])
        ]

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
        stats = self.get_train_batch_stats(batch_data)
        stats['batch_time'] = time.time() - start
        return loss.item(), stats

    def train(self):
        self.logger.info(f"Start Training ...")
        # ---------------- training loop -----------------
        stats_list = []
        log_per_epoch = self.cfg.train.log_freq is None
        log_freq = self.cfg.train.log_freq if not log_per_epoch else len(self.train_loader)
        for epoch in range(self.start_epoch, self.cfg.train.max_epochs + 1):
            start_time_epoch = time.time()
            start_data = time.time()
            for step, batch_data in enumerate(self.train_loader, start=1):
                num_samples = batch_data['image'].size(0)
                data_time = time.time() - start_data
                loss, train_batch_stats = self.train_batch(batch_data)
                stats_list.append(({
                    "data_time": data_time,
                    "loss": loss,
                    **train_batch_stats
                }, num_samples))
                # ------------- logging train status ------------
                if step % log_freq == 0:
                    stats_str = self.format_stats_for_log(stats_list)
                    self.logger.info(
                        f"Train [{epoch}/{self.cfg.train.max_epochs}] " +
                        (f"Step [{step}/{len(self.train_loader)}] " if not log_per_epoch else "") +
                        stats_str
                    )
                    current_step = ((epoch - 1) * len(self.train_loader) + step) if not log_per_epoch else epoch
                    for k, v in self.get_stats_to_write(stats_list):
                        self.writer.add_scalar(f"train/{k}", v, current_step)
                    stats_list = []
                start_data = time.time()
            self.lr_scheduler.step()
            # -------------- validating model ---------------
            metrics_data, val_total_time = self.evaluator.evaluate()
            # --------- logging validation result ----------
            metrics_str = "\n".join(m.format_for_log(metrics_data[m.name]) for m in self.metrics)
            self.logger.info(
                f"Validation [{epoch}/{self.cfg.train.max_epochs}] " +
                f"Validation-Time {val_total_time:.3f}\n" +
                metrics_str
            )
            for m in self.metrics:
                for k, v in m.get_values_to_write(metrics_data[m.name]):
                    self.writer.add_scalar(f"valid/{k}", v, epoch)

            main_metric_value = self.main_metric.get_main_value(metrics_data[self.main_metric.name])
            if main_metric_value > self.best_metric:
                self.best_metric = main_metric_value
                self.best_epoch = epoch
                self.checkpoint_saver.save(
                    self.model, self.optimizer, epoch, metrics_data, "best",
                    {self.main_metric.fullname: self.best_metric}, self.best_epoch)

            self.checkpoint_saver.save(
                self.model, self.optimizer, epoch, metrics_data, "final",
                {self.main_metric.fullname: self.best_metric}, self.best_epoch)

            self.logger.info(
                f"End of Epoch {epoch}, Total-Time (Train + Val): '{time.time() - start_time_epoch:.2f}' "
                f"Best {self.main_metric.fullname} {self.best_metric:.4f} @ epoch '{self.best_epoch}'."
            )

            self.logger.info("-" * 40)
