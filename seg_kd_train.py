import time
from copy import deepcopy

import torch

from engine import default_argument_parser, launch
from models import build_model
from seg_train import SegTrainer
from engine.losses import build_loss
from data import get_train_loader, get_eval_loader
from utils import average_stats, load_config


class SegKDTrainer(SegTrainer):
    def __init__(self, cfg, debug, **kwargs):
        super().__init__(cfg, debug, **kwargs)
        self.teacher_model = self.build_teacher_model(cfg).to(self.device)
        self.kd_criterion = self.build_kd_loss(cfg).to(self.device)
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
        stats_log += f"Loss Seg: {stats['loss_seg']:.5f} Loss KD: {stats['loss_kd']:.5f} "
        return stats_log

    @classmethod
    def get_stats_to_write(cls, stats_list):
        stats = average_stats(stats_list)
        stats_to_write = super().get_stats_to_write(stats_list)
        stats_to_write.extend([
            ("loss_seg", stats['loss_seg']),
            ("loss_kd", stats['loss_kd'])
        ])
        return stats_to_write

    @classmethod
    def build_kd_loss(cls, cfg):
        return build_loss(cfg.train.kd_loss, cfg.deterministic_algorithms)

    def train_batch(self, batch_data):
        self.model.train()

        start = time.time()

        self.optimizer.zero_grad()
        teacher_images = batch_data[self.image_key].to(self.device)
        labels = batch_data[self.label_key].to(self.device)
        images = teacher_images[:, :1, ...]  # Use only the first channel for student model
        with torch.amp.autocast(self.device.type):
            student_preds = self.model(images)
            with torch.no_grad():
                teacher_preds = self.teacher_model(teacher_images)
            loss_seg = self.criterion(student_preds, labels)
            loss_kd = self.kd_criterion(student_preds, teacher_preds)
            loss = loss_seg + self.kd_criterion.alpha * loss_kd
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()

        stats = self.get_train_batch_stats(batch_data)
        stats['batch_time'] = time.time() - start
        stats['loss_kd'] = loss_kd.item()
        stats['loss_seg'] = loss_seg.item()
        return loss.item(), stats


def main(args):
    cfg = load_config(args.config_file, args.opts)

    if args.eval_only:
        raise NotImplementedError("Evaluation is not implemented for SegKDTrainer. Use SegTrainer instead.")

    trainer = SegKDTrainer(cfg, args.debug)
    trainer.logger.log_params(cfg, args)
    trainer.resume_or_load(ckpt_path=args.ckpt_path, resume=args.resume)
    trainer.train()


def invoke_main() -> None:
    args = default_argument_parser().parse_args()
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )


if __name__ == "__main__":
    invoke_main()  # pragma: no cover