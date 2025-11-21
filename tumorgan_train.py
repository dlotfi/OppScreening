import _suppress_warnings
from typing import Dict

import torch

from engine import DefaultTrainer, build_optimizer, build_scheduler, parse_args_and_launch
from models import build_model
from tumorgan_eval import TumorGANEvaluator
from tumorgan import TGAN
from utils import load_config, average_stats


class TumorGANTrainer(DefaultTrainer):
    def __init__(self, cfg, **kwargs):
        # Initialize with generator as the main model
        super().__init__(cfg, keys=["Gen", "Disc", "Seg"], **kwargs)
        assert len(self.cfg.model.Gen.organs) == self.cfg.model.Gen.num_classes, \
            "The number of generator's output channels must match the number of target organs."
        self.tgan = TGAN(
            cfg,
            netG=self.model["Gen"],
            netD=self.model["Disc"],
            netSeg=self.model["Seg"],
            logger=self.logger,
            mask_mapping=self.cfg.dataset.tgan_mapping,
            seg_mapping=self.cfg.model.Seg.tgan_mapping,
            seg_multi_label=self.cfg.model.Seg.multi_label,
            gen_organs=self.cfg.model.Gen.organs,
        ).to(self.device)

    @classmethod
    def build_model(cls, cfg):
        return {
            'Gen': build_model(cfg.model.Gen, cfg.deterministic_algorithms),
            'Disc': build_model(cfg.model.Disc, cfg.deterministic_algorithms),
            'Seg': build_model(cfg.model.Seg, cfg.deterministic_algorithms)
        }

    @classmethod
    def build_optimizer(cls, cfg, model):
        return {
            'Gen': build_optimizer(cfg.train.optimizer, model['Gen'].parameters()),
            'Disc': build_optimizer(cfg.train.optimizer, model['Disc'].parameters())
        }

    @classmethod
    def build_scheduler(cls, cfg, optimizer):
        return {
            'Gen': build_scheduler(cfg.train.scheduler, optimizer['Gen'], cfg.train.max_epochs),
            'Disc': build_scheduler(cfg.train.scheduler, optimizer['Disc'], cfg.train.max_epochs)
        }

    @classmethod
    def build_loss(cls, cfg):
        return None  # Losses are handled inside TGAN

    @classmethod
    def build_evaluator(cls, cfg, logger, debug, seed, device, model, no_progress):
        eval_loader = cls.build_eval_loader(cfg, logger, device, debug)
        return TumorGANEvaluator(
            cfg, logger=logger, debug=debug, seed=seed, device=device, model=model, no_progress=no_progress,
            output_results=False, eval_loader=eval_loader)

    @classmethod
    def format_stats_for_log(cls, stats_list):
        stats_str = super().format_stats_for_log(stats_list)
        stats = average_stats(stats_list)
        stats_str += f" Segmenter-Dice: {stats['seg_dice']:.3f}" + \
            f" QC-Proportion: {stats['qc_proportion']:.3f}"
        return stats_str

    @classmethod
    def get_stats_to_write(cls, stats_list):
        stats_to_write = super().get_stats_to_write(stats_list)
        stats = average_stats(stats_list)
        stats_to_write.extend([
            ('seg_dice', stats['seg_dice']),
            ('qc_proportion', stats['qc_proportion'])
        ])
        return stats_to_write

    def resume_or_load(self, ckpt_path: str | Dict[str, str] = None, resume=False):
        weights_path = self.cfg.model.weights_path
        load_path = ckpt_path if isinstance(ckpt_path, str) else \
                weights_path if isinstance(weights_path, str) else None
        if load_path is not None and not resume:
            # handle loading from pretrained weights
            self.checkpoint_saver.load(
                load_path, self.tgan, just_model_state=True)
            self.from_scratch = False
        else:
            super().resume_or_load(ckpt_path, resume)

    def train_batch(self, batch_data):
        image = batch_data["image"].to(self.device)
        mask = batch_data["mask"].to(self.device)

        for param in self.tgan.parameters():
            param.grad = None
        # Equivalent to:
        # self.optimizer["Gen"].zero_grad(set_to_none=True)
        # self.optimizer["Disc"].zero_grad(set_to_none=True)

        # --- generator update ---#
        with torch.amp.autocast(self.device.type):
            fake_loss, seg_loss, dice_acc, proportion = self.tgan(image, mask, mode='losses_G')
            lossG = fake_loss * 0.1 + seg_loss

        self.scaler.scale(lossG).backward()
        self.scaler.step(self.optimizer["Gen"])
        self.scaler.update()

        g_loss_stats = {
            'loss_Gen_Seg': seg_loss.item(),
            'loss_Gen_Adv': fake_loss.item(),
            'loss_Gen': lossG.item(),
            'seg_dice': dice_acc.item(),
            'qc_proportion': proportion.item()
        }

        # --- discriminator update ---#
        with torch.amp.autocast(self.device.type):
            lossD = self.tgan(image, mask, mode='losses_D')

        self.scaler.scale(lossD).backward()
        self.scaler.step(self.optimizer["Disc"])
        self.scaler.update()

        d_loss_stats = {'loss_Disc': lossD.item()}

        return lossG.item() + lossD.item(), g_loss_stats | d_loss_stats


def main(args):
    cfg = load_config(args.config_file, args.opts)
    trainer = TumorGANTrainer(cfg, debug=args.debug, no_progress=args.no_progress)
    trainer.logger.log_params(cfg, args)
    trainer.resume_or_load(ckpt_path=args.ckpt_path, resume=args.resume)
    trainer.train()


if __name__ == "__main__":
    parse_args_and_launch(main)  # pragma: no cover
