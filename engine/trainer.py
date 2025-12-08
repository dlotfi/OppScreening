import time
from typing import Dict

import torch
from monai.metrics import LossMetric

from data import get_train_loader, get_eval_loader
from losses import build_loss
from metrics import CumulativeIterationMetricWrapper
from models import build_model, create_ddp_model
from utils import get_torch_device, setup_logger, set_deterministic, average_stats, TensorboardWriter, \
    NameValuePair, Config, PBar, key_iterator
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
        if not hasattr(self, "keys"):
            self.keys = []
        if not hasattr(self, "debug"):
            self.debug = False
        if not hasattr(self, "no_progress"):
            self.no_progress = False
        if not hasattr(self, "writer"):
            self.writer = self._build_writer(self.cfg)
        if not hasattr(self, "logger"):
            self.logger = self._build_logger(self.cfg)
        if not hasattr(self, "seed"):
            self.seed = set_deterministic(
                self.cfg.seed, self.cfg.deterministic_algorithms, self.logger)
        if not hasattr(self, "checkpoint_saver"):
            self.checkpoint_saver = self._build_checkpoint_saver(self.cfg, self.logger)
        if not hasattr(self, "device"):
            self.device = get_torch_device()
        if not hasattr(self, "scaler"):
            self.scaler = torch.amp.GradScaler(self.device.type)
        if not hasattr(self, "train_loader"):
            self.train_loader = self._build_train_loader(
                self.cfg, self.logger, self.seed, self.device, self.debug)
        if not hasattr(self, "model"):
            self.model = self._build_model(self.cfg)
            for key, m in self._key_iterator(self.model, include_key=True):
                if key is not None:
                    self.model[key] = create_ddp_model(m.to(self.device))
                else:
                    self.model = create_ddp_model(m.to(self.device))
        if not hasattr(self, "criterion"):
            self.criterion = self._build_loss(self.cfg)
            for key, c in self._key_iterator(self.criterion, include_key=True):
                if key is not None:
                    self.criterion[key] = c.to(self.device)
                else:
                    self.criterion = c.to(self.device)
        if not hasattr(self, "optimizer"):
            self.optimizer = self._build_optimizer(self.cfg, self.model)
        if not hasattr(self, "lr_scheduler"):
            self.lr_scheduler = self._build_scheduler(self.cfg, self.optimizer)
        if not hasattr(self, "evaluator"):
            self.evaluator = self._build_evaluator(
                self.cfg, logger=self.logger, debug=self.debug, seed=self.seed,
                device=self.device, model=self.model, no_progress=self.no_progress)
        if not hasattr(self, "label_key"):
            self.label_key = 'label'
        self.start_epoch = 1
        self.best_metric = NameValuePair('', float('-inf'))
        self.best_epoch = -1
        self.from_scratch = True

    @classmethod
    def _build_writer(cls, cfg):
        return TensorboardWriter(cfg.run_dir)

    @classmethod
    def _build_logger(cls, cfg):
        return setup_logger(cfg.run_dir, name="Train")

    @classmethod
    def _build_checkpoint_saver(cls, cfg, logger):
        return CheckpointSaver(cfg, logger)

    @classmethod
    def _build_train_loader(cls, cfg, logger, seed, device, debug):
        return get_train_loader(cfg, logger, seed, device, debug)

    @classmethod
    def _build_eval_loader(cls, cfg, logger, device, debug):
        return get_eval_loader(cfg, logger, device, debug)

    @classmethod
    def _build_model(cls, cfg):
        return build_model(cfg.model, cfg.deterministic_algorithms)

    @classmethod
    def _build_loss(cls, cfg):
        return build_loss(cfg.train.loss, cfg.deterministic_algorithms)

    @classmethod
    def _build_optimizer(cls, cfg, model):
        return build_optimizer(cfg.train.optimizer, model.parameters())

    @classmethod
    def _build_scheduler(cls, cfg, optimizer):
        return build_scheduler(cfg.train.scheduler, optimizer, cfg.train.max_epochs)

    @classmethod
    def _build_evaluator(cls, cfg, logger, debug, seed, device, model, no_progress):
        eval_loader = cls._build_eval_loader(cfg, logger, device, debug)
        loss = build_loss(cfg.train.loss, cfg.deterministic_algorithms)
        metrics = [CumulativeIterationMetricWrapper(LossMetric(loss), name="Loss")]
        return DefaultEvaluator(
            cfg, logger=logger, debug=debug, seed=seed, device=device, model=model, no_progress=no_progress,
            output_results=False, eval_loader=eval_loader, metrics=metrics)

    def _key_iterator(self, *args, include_key: bool = False, only_shared_keys: bool = False):
        return key_iterator(self.keys, *args, include_key=include_key, only_shared_keys=only_shared_keys)

    def _get_train_batch_stats(self, batch_data):
        return {
            (f'lr_{key}' if key else 'lr'): optimizer.param_groups[0]['lr']
            for key, optimizer in self._key_iterator(self.optimizer, include_key=True)
        }

    def _format_stats_for_log(self, stats_list):
        stats = average_stats(stats_list)
        loss_stats = {f'Loss-{k[5:]}': v for k, v in stats.items() if k.startswith('loss_')} or {'Loss': stats['loss']}
        lr_stats = {f'LR-{k[3:]}': v for k, v in stats.items() if k.startswith('lr_')} or {'LR': stats['lr']}
        return \
            f"Data-Time: {stats['data_time']:.3f} " + \
            f"Batch-Time: {stats['batch_time']:.3f} " + \
            " ".join(f"{k}: {v:.5f}" for k, v in loss_stats.items()) + " " + \
            " ".join(f"{k}: {v:.6f}" for k, v in lr_stats.items())

    def _get_stats_to_write(self, stats_list):
        stats = average_stats(stats_list)
        return [(k, v) for k, v in stats.items() if \
                k.startswith(('loss_', 'lr_')) or k in ('loss', 'lr')]

    def _save_checkpoint(self, epoch, metrics_data, postfix):
        for key, model, optimizer, lr_scheduler in \
            self._key_iterator(self.model, self.optimizer, self.lr_scheduler, include_key=True):
            self.checkpoint_saver.save(
                model, optimizer, lr_scheduler,
                epoch, metrics_data, f"{key}_{postfix}" if key else postfix,
                self.best_metric, self.best_epoch
            )

    def _step_scheduler(self, epoch):
        for lr_scheduler in self._key_iterator(self.lr_scheduler):
            lr_scheduler.step()

    def _train_batch(self, batch_data):
        train_batch_stats = {}
        total_loss = 0.0
        for key, model, criterion, optimizer in \
            self._key_iterator(self.model, self.criterion, self.optimizer, include_key=True, only_shared_keys=True):
            model.train()
            optimizer.zero_grad()
            images = batch_data['image'].to(self.device)
            labels = batch_data[self.label_key].to(self.device)
            with torch.amp.autocast(self.device.type):
                prediction = model(images)
                loss = criterion(prediction, labels)
            self.scaler.scale(loss).backward()
            self.scaler.step(optimizer)
            self.scaler.update()
            train_batch_stats[f"loss_{key}" if key else "loss"] = loss.item()
            total_loss += loss
        return total_loss, train_batch_stats

    def _train_loader(self, pbar: str | bool = False):
        desc = pbar if isinstance(pbar, str) else "Train"
        return PBar(self.train_loader, desc=desc) if pbar else self.train_loader

    def _set_sampler_epoch(self, epoch: int) -> None:
        sampler = getattr(self._train_loader(), "sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)

    def _log_train(self, stats_list, epoch, step=None):
        stats_str = self._format_stats_for_log(stats_list)
        self.logger.info(
            f"Train [{epoch}/{self.cfg.train.max_epochs}] " +
            (f"Step [{step}/{len(self._train_loader())}] " if step is not None else "") +
            stats_str
        )
        current_step = ((epoch - 1) * len(self._train_loader()) + step) if step is not None else epoch
        for k, v in self._get_stats_to_write(stats_list):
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

    def _initial_evaluation(self):
        self.logger.info(f"Initial Evaluation of the Model")
        metrics_data, eval_total_time = self.evaluator.evaluate()
        metrics_str = "\n".join(m.format_for_log(metrics_data[m.name]) for m in self.evaluator.metrics)
        self.logger.info(
            f"Evaluation-Time {eval_total_time:.3f}\n" +
            metrics_str
        )
        main_metric = self.evaluator._get_main_metric_name_value(metrics_data)
        if not self.best_metric.name and self.best_epoch == -1:  # best metric not set yet
            self.best_metric = main_metric
            self.best_epoch = 0

    def resume_or_load(self, ckpt_path: str | Dict[str, str] = None, resume=False):
        """
        If `resume==True` and  `ckpt_path` provides a checkpoint path, resume from the file. Resuming means
        loading all available states (e.g. optimizer and scheduler) and update epoch counter
        from the checkpoint. ``cfg.model.weights_path`` will not be used.

        Otherwise, this is considered as an independent training. The method will load model
        weights from the file `ckpt_path` or `cfg.model.weights_path` (but will not load other states).

        Args:
            resume (bool): whether to do resume or not.
            ckpt_path (str or dict): checkpoint path to load. If a dict is provided, it should map
                the model/optimizer/scheduler names to their corresponding checkpoint paths. Default to None.
        """
        weights_path = self.cfg.model.weights_path
        if not (ckpt_path or weights_path):
            return  # Nothing to load

        for model, optimizer, lr_scheduler, ckpt, weights in \
            self._key_iterator(self.model, self.optimizer, self.lr_scheduler, ckpt_path, weights_path):
            if resume and ckpt:
                extra_info = self.checkpoint_saver.load(ckpt, model, optimizer, lr_scheduler)
                self.start_epoch = extra_info.get("epoch", 0) + 1
                self.logger.info(f"Resume training from epoch {self.start_epoch}...")
                if "best_metric" in extra_info and "best_epoch" in extra_info:
                    self.best_metric = extra_info["best_metric"]
                    self.best_epoch = extra_info["best_epoch"]
                    self.logger.info(
                        f"Best {self.best_metric.name} {self.best_metric.value:.4f} @ epoch '{self.best_epoch}'.")
                self.from_scratch = False
            elif ckpt or weights:
                self.checkpoint_saver.load(
                    ckpt or weights, model, just_model_state=True)
                self.from_scratch = False

    def train_epoch(self, epoch):
        log_per_epoch = self.cfg.train.log_freq is None
        start_data = start = time.time()
        step = 1
        stats_list = []
        self._set_sampler_epoch(epoch - 1)
        pbar_desc = f"Train [{epoch}/{self.cfg.train.max_epochs}]" \
            if not self.no_progress and log_per_epoch else None
        for batch_data in self._train_loader(pbar=pbar_desc):
            num_samples = batch_data['image'].size(0)
            train_batch_stats = self._get_train_batch_stats(batch_data)
            train_batch_stats['data_time'] = time.time() - start_data
            start_batch = time.time()
            _, batch_stats = self._train_batch(batch_data)
            train_batch_stats['batch_time'] = time.time() - start_batch
            train_batch_stats.update(batch_stats)
            stats_list.append((train_batch_stats, num_samples))
            # ------------- logging train status ------------
            if not log_per_epoch and step % self.cfg.train.log_freq == 0:
                self._log_train(stats_list, epoch, step)
                stats_list = []
            start_data = time.time()
            step += 1
        train_total_time = time.time() - start
        if log_per_epoch:
            self._log_train(stats_list, epoch)
        return stats_list, train_total_time

    def validate_epoch(self, epoch):
        metrics_data, val_total_time = self.evaluator.evaluate()
        self._log_validation(metrics_data, epoch, val_total_time)
        # -------------- saving checkpoints -------------
        main_metric = self.evaluator._get_main_metric_name_value(metrics_data)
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
            self._save_checkpoint(epoch, metrics_data, "best")
        self._save_checkpoint(epoch, metrics_data, "final")
        return metrics_data, val_total_time

    def train(self):
        if not self.from_scratch:
            self._initial_evaluation()
        self.logger.info(f"Start Training ...")
        for epoch in range(self.start_epoch, self.cfg.train.max_epochs + 1):
            start_time_epoch = time.time()
            self.train_epoch(epoch)
            # torch.cuda.empty_cache()
            self._step_scheduler(epoch)
            self.validate_epoch(epoch)
            # torch.cuda.empty_cache()
            self.logger.info(
                f"End of Epoch {epoch}, Total-Time (Train + Val): '{time.time() - start_time_epoch:.2f}' "
                f"Best {self.best_metric.name} {self.best_metric.value:.4f} @ epoch '{self.best_epoch}'."
            )
            self.logger.info("-" * 40)
