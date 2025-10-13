import time
from typing import Sequence

import torch
from torch.nn import Module
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from data import get_train_loader, get_eval_loader
from losses import build_loss
from models import build_model, create_ddp_model
from utils import get_torch_device, setup_logger, set_deterministic, average_stats, TensorboardWriter, NameValuePair, \
    ensure_sequence, Config, PBar
from .checkpoint import CheckpointSaver
from .evaluator import DefaultEvaluator
from .optimizers import build_optimizer
from .schedulers import build_scheduler


class DefaultTrainer:
    def __init__(self, cfg, **kwargs):
        self.cfg = Config(cfg)
        # Populate all the attributes with the provided kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)
        # Initialize those not provided
        if not hasattr(self, "debug"):
            self.debug = False
        if not hasattr(self, "no_progress"):
            self.no_progress = False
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
                self.cfg, self.logger, self.seed, self.device, self.debug)
        if not hasattr(self, "model"):
            self.model = self.build_model(self.cfg).to(self.device)
            self.model = create_ddp_model(self.model)
        if not hasattr(self, "criterion"):
            self.criterion = self.build_loss(self.cfg).to(self.device)
        if not hasattr(self, "optimizer"):
            self.optimizer = self.build_optimizer(self.cfg, self.model)
        if not hasattr(self, "lr_scheduler"):
            self.lr_scheduler = self.build_scheduler(self.cfg, self.optimizer)
        if not hasattr(self, "evaluator"):
            self.evaluator = self.build_evaluator(
                self.cfg, logger=self.logger, debug=self.debug, seed=self.seed,
                device=self.device, model=self.model, no_progress=self.no_progress)
        if not hasattr(self, "label_key"):
            self.label_key = 'label'
        self.start_epoch = 1
        self.best_metric = NameValuePair('', float('-inf'))
        self.best_epoch = -1
        self.from_scratch = True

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
    def build_train_loader(cls, cfg, logger, seed, device, debug):
        return get_train_loader(cfg, logger, seed, device, debug)

    @classmethod
    def build_eval_loader(cls, cfg, logger, device, debug):
        return get_eval_loader(cfg, logger, device, debug)

    @classmethod
    def build_model(cls, cfg):
        return build_model(cfg.model, cfg.deterministic_algorithms)

    @classmethod
    def build_loss(cls, cfg):
        return build_loss(cfg.train.loss, cfg.deterministic_algorithms)

    @classmethod
    def build_optimizer(cls, cfg, model):
        return build_optimizer(cfg.train.optimizer, model.parameters())

    @classmethod
    def build_scheduler(cls, cfg, optimizer):
        return build_scheduler(cfg.train.scheduler, optimizer, cfg.train.max_epochs)

    @classmethod
    def build_evaluator(cls, cfg, logger, device, debug, **kwargs):
        eval_loader = cls.build_eval_loader(cfg, logger, device, debug)
        return DefaultEvaluator(cfg, logger=logger, debug=debug, output_results=False, eval_loader=eval_loader, **kwargs)

    def resume_or_load(
            self,
            ckpt_path: str | Sequence[str] = None,
            model: Module | Sequence[Module] = None,
            optimizer: Optimizer | Sequence[Optimizer] = None,
            lr_scheduler: LRScheduler | Sequence[LRScheduler] = None,
            resume=False
    ):
        """
        If `resume==True` and  `ckpt_path` provides a checkpoint path, resume from the file. Resuming means
        loading all available states (e.g. optimizer and scheduler) and update epoch counter
        from the checkpoint. ``cfg.model.weights_path`` will not be used.

        Otherwise, this is considered as an independent training. The method will load model
        weights from the file `ckpt_path` or `cfg.model.weights_path` (but will not load other states).

        Args:
            resume (bool): whether to do resume or not.
            ckpt_path (str or sequence of str): path to the checkpoint file to resume or just load the weights from.
            model (Module or sequence of Module): model(s) to load the weights into. Default to self.model.
            optimizer (Optimizer or sequence of Optimizer): optimizer(s) to load the state into. Default to self.optimizer.
            lr_scheduler (LRScheduler or sequence of LRScheduler): lr_scheduler(s) to load the state into. Default to self.lr_scheduler.
        """
        weights_path = self.cfg.model.weights_path
        if ckpt_path:
            ckpt_paths = ensure_sequence(ckpt_path)
            weights_paths = [None] * len(ckpt_paths)
        elif weights_path:
            weights_paths = ensure_sequence(weights_path)
            ckpt_paths = [None] * len(weights_paths)
        else:
            return  # Nothing to load
        models = ensure_sequence(model) or [self.model]
        optimizers = ensure_sequence(optimizer) or [self.optimizer]
        lr_schedulers = ensure_sequence(lr_scheduler) or [self.lr_scheduler]

        for model, optimizer, lr_scheduler, ckpt_path, weights_path in \
            zip(models, optimizers, lr_schedulers, ckpt_paths, weights_paths):
            if resume and ckpt_path:
                extra_info = self.checkpoint_saver.load(ckpt_path, model, optimizer, lr_scheduler)
                self.start_epoch = extra_info.get("epoch", 0) + 1
                self.logger.info(f"Resume training from epoch {self.start_epoch}...")
                if "best_metric" in extra_info and "best_epoch" in extra_info:
                    self.best_metric = extra_info["best_metric"]
                    self.best_epoch = extra_info["best_epoch"]
                    self.logger.info(
                        f"Best {self.best_metric.name} {self.best_metric.value:.4f} @ epoch '{self.best_epoch}'.")
                self.from_scratch = False
            elif ckpt_path or weights_path:
                self.checkpoint_saver.load(
                    ckpt_path or weights_path, model, just_model_state=True)
                self.from_scratch = False

    def get_train_batch_stats(self, batch_data):
        lr = self.optimizer.param_groups[0]['lr']
        return {
            "lr": lr,
        }

    @classmethod
    def format_stats_for_log(cls, stats_list):
        stats = average_stats(stats_list)
        return \
            f"Data-Time: {stats['data_time']:.3f} " + \
            f"Batch-Time: {stats['batch_time']:.3f} " + \
            f"Loss: {stats['loss']:.5f} " + \
            f"LR: {stats['lr']:.6f}"

    @classmethod
    def get_stats_to_write(cls, stats_list):
        stats = average_stats(stats_list)
        return [
            ("loss", stats['loss']),
            ("lr", stats['lr'])
        ]

    def train_batch(self, batch_data):
        self.model.train()

        start = time.time()
        self.optimizer.zero_grad()
        images = batch_data['image'].to(self.device)
        labels = batch_data[self.label_key].to(self.device)
        with torch.amp.autocast(self.device.type):
            prediction = self.model(images)
            loss = self.criterion(prediction, labels)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        stats = self.get_train_batch_stats(batch_data)
        stats['batch_time'] = time.time() - start
        return loss.item(), stats

    def save_checkpoint(self, epoch, metrics_data, postfix):
        self.checkpoint_saver.save(
            self.model, self.optimizer, self.lr_scheduler,
            epoch, metrics_data, postfix,
            self.best_metric, self.best_epoch
        )

    def step_scheduler(self, epoch):
        self.lr_scheduler.step()

    def _log_train(self, stats_list, epoch, step=None):
        stats_str = self.format_stats_for_log(stats_list)
        self.logger.info(
            f"Train [{epoch}/{self.cfg.train.max_epochs}] " +
            (f"Step [{step}/{len(self.train_loader)}] " if step is not None else "") +
            stats_str
        )
        current_step = ((epoch - 1) * len(self.train_loader) + step) if step is not None else epoch
        for k, v in self.get_stats_to_write(stats_list):
            self.writer.add_scalar(f"train/{k}", v, current_step)

    def _log_validation(self, metrics_data, epoch, val_total_time):
        metrics_str = "\n".join(m.format_for_log(metrics_data[m.name]) for m in self.evaluator.metrics)
        self.logger.info(
            f"Validation [{epoch}/{self.cfg.train.max_epochs}] " +
            f"Validation-Time {val_total_time:.3f}\n" +
            metrics_str
        )
        for m in self.evaluator.metrics:
            for k, v in m.get_values_to_write(metrics_data[m.name]):
                self.writer.add_scalar(f"valid/{k}", v, epoch)

    def train(self):
        if not self.from_scratch:
            self.logger.info(f"Initial Evaluation of the Model")
            metrics_data, val_total_time = self.evaluator.evaluate()
            metrics_str = "\n".join(m.format_for_log(metrics_data[m.name]) for m in self.evaluator.metrics)
            self.logger.info(
                f"Evaluation Time {val_total_time:.3f}\n" +
                metrics_str
            )
            main_metric = self.evaluator.get_main_metric_name_value(metrics_data)
            if not self.best_metric.name and self.best_epoch == -1:  # best metric not set yet
                self.best_metric = main_metric
                self.best_epoch = 0

        self.logger.info(f"Start Training ...")

        # ---------------- training loop -----------------
        log_per_epoch = self.cfg.train.log_freq is None
        for epoch in range(self.start_epoch, self.cfg.train.max_epochs + 1):
            start_time_epoch = time.time()
            start_data = time.time()
            step = 1
            stats_list = []
            for batch_data in PBar(
                self.train_loader,
                desc=f"Train [{epoch}/{self.cfg.train.max_epochs}]",
                suppressed=self.no_progress or not log_per_epoch
            ):
                num_samples = batch_data['image'].size(0)
                data_time = time.time() - start_data
                loss, train_batch_stats = self.train_batch(batch_data)
                train_batch_stats.update({"data_time": data_time, "loss": loss})
                stats_list.append((train_batch_stats, num_samples))
                # ------------- logging train status ------------
                if not log_per_epoch and step % self.cfg.train.log_freq == 0:
                    self._log_train(stats_list, epoch, step)
                    stats_list = []
                start_data = time.time()
                step += 1
            if log_per_epoch:
                self._log_train(stats_list, epoch)
            self.step_scheduler(epoch)

            # -------------- validating model ---------------
            metrics_data, val_total_time = self.evaluator.evaluate()
            self._log_validation(metrics_data, epoch, val_total_time)

            # -------------- saving checkpoints -------------
            main_metric = self.evaluator.get_main_metric_name_value(metrics_data)
            if main_metric.name != self.best_metric.name and self.best_epoch != -1:
                self.best_metric = NameValuePair(main_metric.name, float('-inf'))
                self.best_epoch = -1
                self.logger.warning(
                    f"Main metric has been changed from '{self.best_metric.name}' to '{main_metric.name}'. "
                    f"Resetting the best metric value and epoch counter."
                )
            if main_metric.value > self.best_metric.value:
                self.best_metric = main_metric
                self.best_epoch = epoch
                self.save_checkpoint(epoch, metrics_data, "best")
            self.save_checkpoint(epoch, metrics_data, "final")

            self.logger.info(
                f"End of Epoch {epoch}, Total-Time (Train + Val): '{time.time() - start_time_epoch:.2f}' "
                f"Best {self.best_metric.name} {self.best_metric.value:.4f} @ epoch '{self.best_epoch}'."
            )
            self.logger.info("-" * 40)
