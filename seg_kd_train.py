import _suppress_warnings
import time
from copy import deepcopy

import torch

from engine import parse_args_and_launch
from models import build_model
from seg_train import SegTrainer
from engine.losses import build_loss
from data import get_train_loader
from utils import average_stats, load_config


class SegKDTrainer(SegTrainer):
    def __init__(self, cfg, debug, **kwargs):
        super().__init__(cfg, debug, **kwargs)
        self.teacher_model = self.build_teacher_model(cfg).to(self.device)
        self.kd_criterion = KDLosses(cfg, self.device)
        # Load teacher model weights
        self.checkpoint_saver.load(cfg.teacher.weights_path, self.teacher_model, just_model_state=True)
        self.teacher_model.eval()

    @classmethod
    def build_train_loader(cls, cfg, logger, seed, debug):
        kd_cfg = deepcopy(cfg)
        kd_cfg.dataset.ct_dir = cfg.teacher.ct_dir
        kd_cfg.dataset.image_postfix = cfg.teacher.image_postfix
        return get_train_loader(kd_cfg, logger, seed, debug)

    @classmethod
    def build_teacher_model(cls, cfg):
        teacher_model_cfg = deepcopy(cfg.model)
        teacher_model_cfg.in_channels = cfg.teacher.in_channels
        return build_model(teacher_model_cfg, cfg.deterministic_algorithms)

    @classmethod
    def format_stats_for_log(cls, stats_list):
        stats = average_stats(stats_list)
        stats_log = super().format_stats_for_log(stats_list)
        for stat_name, stat_val in stats.items():
            if stat_name.startswith('loss_'):
                stats_log += f" {stat_name}: {stat_val:.5f}"
        return stats_log

    @classmethod
    def get_stats_to_write(cls, stats_list):
        stats = average_stats(stats_list)
        stats_to_write = super().get_stats_to_write(stats_list)
        stats_to_write.extend(
            (stat_name, stat_val) for stat_name, stat_val in stats.items() if stat_name.startswith('loss_')
        )
        return stats_to_write

    def train_batch(self, batch_data):
        self.model.train()

        start = time.time()

        self.optimizer.zero_grad()
        teacher_images = batch_data[self.image_key].to(self.device)
        labels = batch_data[self.label_key].to(self.device)
        images = teacher_images[:, :1, ...]  # Use only the first channel for student model
        with (torch.amp.autocast(self.device.type)):
            student_preds, student_feats = self.model(images, return_features=True)
            with torch.no_grad():
                teacher_preds, teacher_feats = self.teacher_model(teacher_images, return_features=True)
            loss_seg = self.criterion(student_preds, labels)
            losses_kd, total_loss_kd = self.kd_criterion(
                student_preds, teacher_preds, student_feats, teacher_feats, labels)
            loss = loss_seg + total_loss_kd
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()

        stats = self.get_train_batch_stats(batch_data)
        stats['batch_time'] = time.time() - start
        stats['loss_seg'] = loss_seg.item()
        stats.update(KDLosses.get_stats(losses_kd))
        return loss.item(), stats


class KDLosses:
    def __init__(self, cfg, device):
        kd_loss_cfgs = cfg.train.kd_loss if isinstance(cfg.train.kd_loss, list) else [cfg.train.kd_loss]
        self.kd_losses = [
            (loss_cfg.name, build_loss(loss_cfg, cfg.deterministic_algorithms).to(device), loss_cfg.alpha)
            for loss_cfg in kd_loss_cfgs
        ]

    def __call__(self, student_preds, teacher_preds, student_feats, teacher_feats, labels):
        losses = []
        total_loss = 0.0
        for loss_name, criterion, alpha in self.kd_losses:
            loss_val = criterion(
                student_output=student_preds,
                teacher_output=teacher_preds,
                student_feature=student_feats,
                teacher_feature=teacher_feats,
                labels=labels
            )
            total_loss += loss_val * alpha
            losses.append((loss_name, loss_val))
        return losses, total_loss

    @staticmethod
    def get_stats(losses):
        stats = {}
        for loss_name, loss_val in losses:
            stats[f'loss_{loss_name.lower()}'] = loss_val.item()
        return stats


def main(args):
    cfg = load_config(args.config_file, args.opts)
    trainer = SegKDTrainer(cfg, args.debug)
    trainer.logger.log_params(cfg, args)
    trainer.resume_or_load(ckpt_path=args.ckpt_path, resume=args.resume)
    trainer.train()


if __name__ == "__main__":
    parse_args_and_launch(main)  # pragma: no cover
