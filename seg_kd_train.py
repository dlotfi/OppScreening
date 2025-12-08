import _suppress_warnings
from copy import deepcopy

import torch

from engine import parse_args_and_launch
from losses import build_loss, MultiLossValue
from models import build_model
from seg_train import SegTrainer
from data import get_train_loader
from utils import load_config


class SegKDTrainer(SegTrainer):
    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        self.teacher_model = self.build_teacher_model(cfg).to(self.device)
        self.kd_criterion = build_loss(cfg.train.kd_loss, cfg.deterministic_algorithms)
        # Load teacher model weights
        self.checkpoint_saver.load(cfg.teacher.weights_path, self.teacher_model, just_model_state=True)
        self.teacher_model.eval()

    @classmethod
    def _build_train_loader(cls, cfg, logger, seed, device, debug):
        kd_cfg = deepcopy(cfg)
        kd_cfg.dataset.ct_dir = cfg.teacher.ct_dir
        kd_cfg.dataset.image_postfix = cfg.teacher.image_postfix
        return get_train_loader(kd_cfg, logger, seed, device, debug)

    @classmethod
    def build_teacher_model(cls, cfg):
        teacher_model_cfg = deepcopy(cfg.model)
        teacher_model_cfg.in_channels = cfg.teacher.in_channels
        return build_model(teacher_model_cfg, cfg.deterministic_algorithms)

    def _train_batch(self, batch_data):
        self.model.train()

        self.optimizer.zero_grad()
        teacher_images = batch_data['image'].to(self.device)
        labels = batch_data[self.label_key].to(self.device)
        images = teacher_images[:, :1, ...]  # Use only the first channel for student model
        with (torch.amp.autocast(self.device.type)):
            student_preds, student_feats = self.model(images, return_features=True)
            with torch.no_grad():
                teacher_preds, teacher_feats = self.teacher_model(teacher_images, return_features=True)
            loss_seg = self.criterion(student_preds, labels)
            loss_kd = self.kd_criterion(
                student_output=student_preds,
                teacher_output=teacher_preds,
                student_feature=student_feats,
                teacher_feature=teacher_feats,
                labels=labels
            )
            if isinstance(loss_kd, MultiLossValue):
                loss_kd_stat = {f"loss_{name}": val.item() for name, val in loss_kd}
                loss_kd = loss_kd.total_loss
            else:
                loss_kd_stat = {'loss_KD': loss_kd.item()}
            loss = loss_seg + loss_kd
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()

        loss_seg_stats = {'loss_Seg': loss_seg.item()}

        return loss.item(), loss_seg_stats | loss_kd_stat


def main(args):
    cfg = load_config(args.config_file, args.opts)
    trainer = SegKDTrainer(cfg, debug=args.debug, no_progress=args.no_progress)
    trainer.logger.log_params(cfg, args)
    trainer.resume_or_load(ckpt_path=args.ckpt_path, resume=args.resume)
    trainer.train()


if __name__ == "__main__":
    parse_args_and_launch(main)  # pragma: no cover
