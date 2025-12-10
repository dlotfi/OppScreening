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
        keys = kwargs.pop("keys", ['Gen', 'Disc', 'Seg_Disc'])
        super().__init__(cfg, keys=keys, **kwargs)
        assert len(self.cfg.model.Gen.organs) == self.cfg.model.Gen.num_classes, \
            "The number of generator's output channels must match the number of target organs."
        self.tgan = TGAN(
            cfg=self.cfg,
            netG=self.model['Gen'],
            netD=self.model['Disc'],
            netSeg=self.model['Seg_Disc'],
            logger=self.logger,
            mask_mapping=self.cfg.dataset.tgan_mapping,
            seg_mapping=self.cfg.model.Seg_Disc.tgan_mapping,
            seg_multi_label=self.cfg.model.Seg_Disc.multi_label,
            gen_organs=self.cfg.model.Gen.organs,
            qc_threshold=self.cfg.train.qc_threshold or 0.7,
            seg_disc_loss=self.cfg.train.seg_disc_loss or 'L1'
        ).to(self.device)
        self.lambda_cls_disc = self.cfg.train.lambda_cls_disc or 0.1

    @classmethod
    def _build_model(cls, cfg):
        return {
            'Gen': build_model(cfg.model.Gen, cfg.deterministic_algorithms),
            'Disc': build_model(cfg.model.Disc, cfg.deterministic_algorithms),
            'Seg_Disc': build_model(cfg.model.Seg_Disc, cfg.deterministic_algorithms)
        }

    @classmethod
    def _build_optimizer(cls, cfg, model):
        return {
            'Gen': build_optimizer(cfg.train.optimizer.Gen or cfg.train.optimizer, model['Gen'].parameters()),
            'Disc': build_optimizer(cfg.train.optimizer.Disc or cfg.train.optimizer, model['Disc'].parameters())
        }

    @classmethod
    def _build_scheduler(cls, cfg, optimizer):
        return {
            'Gen': build_scheduler(cfg.train.scheduler, optimizer['Gen'], cfg.train.max_epochs),
            'Disc': build_scheduler(cfg.train.scheduler, optimizer['Disc'], cfg.train.max_epochs)
        }

    @classmethod
    def _build_loss(cls, cfg):
        return None  # Losses are handled inside TGAN

    @classmethod
    def _build_evaluator(cls, cfg, logger, debug, seed, device, model, no_progress):
        eval_loader = cls._build_eval_loader(cfg, logger, device, debug)
        return TumorGANEvaluator(
            cfg, logger=logger, debug=debug, seed=seed, device=device, model=model, no_progress=no_progress,
            output_results=False, eval_loader=eval_loader)

    def _format_stats_for_log(self, stats_list):
        stats_str = super()._format_stats_for_log(stats_list)
        stats = average_stats(stats_list)
        stats_str += f" Dice-Seg-Discriminator: {stats['dice_Seg_Disc']:.3f}" + \
            f" QC-Proportion: {stats['qc_proportion']:.3f}"
        return stats_str

    def _get_stats_to_write(self, stats_list):
        stats_to_write = super()._get_stats_to_write(stats_list)
        stats = average_stats(stats_list)
        stats_to_write.extend([
            ('dice_Seg_Disc', stats['dice_Seg_Disc']),
            ('qc_proportion', stats['qc_proportion'])
        ])
        return stats_to_write

    def resume_or_load(self, ckpt_path: str | Dict[str, str] = None, resume=False):
        # Normalize inputs to dictionaries
        ckpt_dict = ckpt_path if isinstance(ckpt_path, dict) else {'TGAN': ckpt_path}
        weights_dict = self.cfg.model.weights_path if isinstance(self.cfg.model.weights_path, dict) else \
            {'TGAN': self.cfg.model.weights_path}
        # Extract TGAN-specific paths
        tgan_ckpt = ckpt_dict.pop('TGAN', None)
        tgan_weights = weights_dict.pop('TGAN', None)
        tgan_load_path = tgan_ckpt or tgan_weights

        if tgan_load_path is not None and not resume:
            # handle loading from pretrained TGAN weights
            self.checkpoint_saver.load(
                tgan_load_path, self.tgan, just_model_state=True)
            # Load remaining model weights if any
            remaining_paths = ckpt_dict or weights_dict
            if remaining_paths:
                super().resume_or_load(remaining_paths, resume=False)
            self.from_scratch = False
        else:
            super().resume_or_load(ckpt_path, resume)

    def _train_batch(self, batch_data):
        image = batch_data["image"].to(self.device)
        mask = batch_data["mask"].to(self.device)

        for param in self.tgan.parameters():
            param.grad = None
        # Equivalent to:
        # self.optimizer["Gen"].zero_grad(set_to_none=True)
        # self.optimizer["Disc"].zero_grad(set_to_none=True)

        # --- generator update ---#
        with torch.amp.autocast(self.device.type):
            fake_loss, seg_loss, dices_acc, proportions = self.tgan(image, mask, mode='losses_G')
            lossG = fake_loss * self.lambda_cls_disc + seg_loss
            dice_acc = dices_acc.mean()
            proportion = proportions.mean()

        self.scaler.scale(lossG).backward()
        self.scaler.step(self.optimizer["Gen"])
        self.scaler.update()

        g_loss_stats = {
            'loss_Gen_Seg': seg_loss.item(),
            'loss_Gen_Adv': fake_loss.item(),
            'loss_Gen': lossG.item(),
            'dice_Seg_Disc': dice_acc.item(),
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
