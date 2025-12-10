import _suppress_warnings
import time
from typing import Dict
from copy import deepcopy

import torch

from data import get_train_loader
from engine import build_optimizer, build_scheduler, parse_args_and_launch
from models import build_model
from seg_train import SegTrainer
from tumorgan import mixup
from tumorgan_train import TumorGANTrainer
from utils import load_config, PBar, average_stats


class SynthMetaSegTrainer(TumorGANTrainer, SegTrainer):
    """
    Alternating Joint Optimization Trainer for Synthetic Meta-Optimized Segmentation

    Stage 1: Segmentation Update using quality-controlled synthetic lesions on train data
    Stage 2: Generator/Discriminator Update via meta-validation feedback on meta_val data
    """
    def __init__(self, cfg, **kwargs):
        cfg.model.Seg_Disc = deepcopy(cfg.model.Seg)
        if cfg.train_gan is not None:
            cfg.train.seg_disc_loss = cfg.train_gan.seg_disc_loss
            cfg.train.lambda_cls_disc = cfg.train_gan.lambda_cls_disc
        super().__init__(cfg, keys=['Gen', 'Disc', 'Seg', 'Seg_Disc'], **kwargs)
        self.current_stage = "seg"
        if self.cfg.train_gan is None:
            self.logger.warning("No GAN training configuration specified, "
                                "only segmentation model will be updated.")

    @classmethod
    def _build_train_loader(cls, cfg, logger, seed, device, debug):
        # create both train and meta-validation loaders
        seg_train_loader = get_train_loader(cfg, logger, seed, device, debug, split="train")
        if cfg.train_gan is None:
            return {'seg': seg_train_loader}
        # Create GAN train loader for meta-validation
        gan_train_loader = get_train_loader(cfg, logger, seed, device, debug, split="train_gan")
        return {'seg': seg_train_loader, 'gan': gan_train_loader}

    @classmethod
    def _build_model(cls, cfg):
        return {
            'Seg': build_model(cfg.model.Seg, cfg.deterministic_algorithms),
            'Gen': build_model(cfg.model.Gen, cfg.deterministic_algorithms),
            'Disc': build_model(cfg.model.Disc, cfg.deterministic_algorithms),
            'Seg_Disc': build_model(cfg.model.Seg_Disc, cfg.deterministic_algorithms)
        }

    @classmethod
    def _build_optimizer(cls, cfg, model):
        optimizers = {
            'Seg': build_optimizer(cfg.train.optimizer, model['Seg'].parameters()),
        }
        if cfg.train_gan is not None:
            gan_optimizer_cfg = cfg.train_gan.optimizer or cfg.train.optimizer
            optimizers.update({
                'Gen': build_optimizer(gan_optimizer_cfg.Gen or gan_optimizer_cfg, model['Gen'].parameters()),
                'Disc': build_optimizer(gan_optimizer_cfg.Disc or gan_optimizer_cfg, model['Disc'].parameters())
            })
        return optimizers

    @classmethod
    def _build_scheduler(cls, cfg, optimizer):
        schedulers = {
            'Seg': build_scheduler(cfg.train.scheduler, optimizer['Seg'], cfg.train.max_epochs),
        }
        if cfg.train_gan is not None:
            gan_scheduler_cfg = cfg.train_gan.scheduler or cfg.train.scheduler
            schedulers.update({
                'Gen': build_scheduler(gan_scheduler_cfg, optimizer['Gen'], cfg.train.max_epochs),
                'Disc': build_scheduler(gan_scheduler_cfg, optimizer['Disc'], cfg.train.max_epochs)
            })
        return schedulers

    @classmethod
    def _build_loss(cls, cfg):
        return {
            "Seg": SegTrainer._build_loss(cfg)
        }

    @classmethod
    def _build_evaluator(cls, cfg, logger, debug, seed, device, model, no_progress):
        return SegTrainer._build_evaluator(cfg, logger, debug, seed, device, model['Seg'], no_progress)

    def resume_or_load(self, ckpt_path: str | Dict[str, str] = None, resume=False):
        super().resume_or_load(ckpt_path, resume)
        # Initialize Seg_Disc model
        self.model['Seg_Disc'].load_state_dict(self.model['Seg'].state_dict())

    def _train_batch(self, batch_data):
        if self.current_stage == "seg":
            return self._train_batch_seg(batch_data)
        else:  # self.current_stage == "gan"
            return self._train_batch_gan(batch_data)

    def _save_batch_debug(self, x_orig: torch.Tensor, x_syn: torch.Tensor, y_syn: torch.Tensor, qc_passed=None):
        """
        Save original and synthetic images and tumor masks for debugging.

        Args:
            x_orig: Original images of shape (b, 1, ...)
            x_syn: Synthetic images of shape (b, 1, ...)
            y_syn: Synthetic masks of shape (b, num_classes, ...)
        """
        import nibabel as nib
        import os
        from utils import is_main_process

        if not is_main_process():
            return

        self.batch_id = self.batch_id + 1 if hasattr(self, 'batch_id') else 0
        debug_dir = os.path.join(self.cfg.run_dir, 'synthetic_debug', f'batch_{self.batch_id}')
        os.makedirs(debug_dir, exist_ok=True)
        tumor_channel = 18  # Assuming channel 18 corresponds to pancreas tumor class

        for i in range(x_syn.size(0)):
            passed = '_failed' if qc_passed is not None and not qc_passed[i] else ''
            # Save original image
            img_data = x_orig[i, 0].cpu().numpy()
            img_nifti = nib.Nifti1Image(img_data, affine=torch.eye(4).numpy())
            nib.save(img_nifti, os.path.join(debug_dir, f'x_orig_{i}.nii.gz'))
            # Save synthetic tumor image
            img_data = x_syn[i, 0].cpu().numpy()
            img_nifti = nib.Nifti1Image(img_data, affine=torch.eye(4).numpy())
            nib.save(img_nifti, os.path.join(debug_dir, f'x_syn_{i}{passed}.nii.gz'))
            # Save synthetic tumor mask
            mask_data = y_syn[i, tumor_channel].cpu().numpy()
            mask_nifti = nib.Nifti1Image(mask_data, affine=torch.eye(4).numpy())
            nib.save(mask_nifti, os.path.join(debug_dir, f'y_syn_{i}{passed}.nii.gz'))

    def _train_batch_seg(self, batch_data):
        image = batch_data["image"].to(self.device)
        mask = batch_data["mask"].to(self.device)
        has_tumor = batch_data["label"].to(self.device, dtype=torch.bool)

        self.model["Seg"].train()
        # TGAN handles putting 'Gen' model in eval mode during generation

        # Separate tumor and non-tumor images and masks
        x_tumor = image[has_tumor]
        y_tumor = mask[has_tumor]
        x_no_tumor = image[~has_tumor]
        y_no_tumor = mask[~has_tumor]

        x_syn = torch.empty(0)
        y_syn = torch.empty(0)
        dice_acc = proportion = qc_keep_rate = 0.0
        if x_no_tumor.size(0) > 0:
            # Generate synthetic tumors with quality control via Turing Test
            # TGAN's generate mode with Turing test returns original images for failed QC items.
            _, _, x_syn, y_syn, dices_acc, proportions, qc_passed = \
                self.tgan(x_no_tumor, y_no_tumor, mode='generate')
            # The synthetic tumor masks contain only the tumor regions and should be combined with the original
            # masks to include the non-tumor regions.
            y_syn = self.tgan.combine_synthetic_mask(syn_mask=y_syn, mask=y_no_tumor)

            dice_acc = dices_acc.mean().item()
            proportion = proportions.mean().item()
            qc_keep_rate = qc_passed.float().mean().item()

            # self._save_batch_debug(x_no_tumor, x_syn, y_syn, qc_passed)

        # Construct mixed batch
        x_mix = torch.cat([x_tumor, x_syn], dim=0)
        y_mix = torch.cat([y_tumor, y_syn], dim=0)

        if self.cfg.train.mixup:
            x_mix, y_mix = mixup([x_mix, y_mix])

        # x_mix_orig = torch.cat([x_tumor, x_no_tumor], dim=0)
        # self._save_batch_debug(x_mix_orig, x_mix, y_mix)

        # Segmentation update
        self.optimizer["Seg"].zero_grad(set_to_none=True)

        with torch.amp.autocast(self.device.type):
            prediction = self.model["Seg"](x_mix)
            loss = self.criterion["Seg"](prediction, y_mix)

        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer["Seg"])
        self.scaler.update()

        stats = {
            'loss': loss.item(),
            'dice_Seg_Disc': dice_acc,
            'qc_proportion': proportion,
            'qc_keep_rate': qc_keep_rate
        }
        return loss.item(), stats

    def _train_batch_gan(self, batch_data):
        # TGAN handles putting 'Gen' and 'Disc' models in train/eval modes as needed
        # 'Seg' model is not used and 'Seg_Disc' is always in eval mode
        return TumorGANTrainer._train_batch(self, batch_data)

    def _train_loader(self, pbar: str | bool = False):
        stage = self.current_stage
        train_loader = self.train_loader[stage]
        desc = pbar.replace("Train", f"Train {stage.upper()}") if isinstance(pbar, str) else "Train"
        return PBar(train_loader, desc=desc) if pbar else train_loader

    def _format_stats_for_log(self, stats_list):
        stats_str = TumorGANTrainer._format_stats_for_log(self, stats_list)
        if self.current_stage == "seg":
            stats = average_stats(stats_list)
            stats_str += f" QC-Keep-Rate: {stats['qc_keep_rate']:.3f}"
        return stats_str

    def _get_stats_to_write(self, stats_list):
        stats_to_write = TumorGANTrainer._get_stats_to_write(self, stats_list)
        if self.current_stage == "seg":
            stats = average_stats(stats_list)
            stats_to_write.extend([
                ('qc_keep_rate', stats['qc_keep_rate'])
            ])
        return stats_to_write

    def _log_train(self, stats_list, epoch, step=None):
        stage = self.current_stage
        stats_str = self._format_stats_for_log(stats_list)
        self.logger.info(
            f"Train {stage.upper()} [{epoch}/{self.cfg.train.max_epochs}] " +
            (f"Step [{step}/{len(self._train_loader())}] " if step is not None else "") +
            stats_str
        )
        current_step = ((epoch - 1) * len(self._train_loader()) + step) if step is not None else epoch
        for k, v in self._get_stats_to_write(stats_list):
            self.writer.add_scalar(f"train-{stage}/{k}", v, current_step)

    def _update_seg_disc_model(self):
        update_method = self.cfg.train.seg_disc_update
        if update_method == 'copy':
            # Copy segmentation model to Seg_Disc for GAN stage
            self.model['Seg_Disc'].load_state_dict(self.model['Seg'].state_dict())
        else:
            raise ValueError(f"Unknown Seg_Disc update method: {update_method}")

    def train(self):
        if not self.from_scratch:
            self._initial_evaluation()
        self.logger.info(f"Start Training ...")
        for epoch in range(self.start_epoch, self.cfg.train.max_epochs + 1):
            start_time_epoch = time.time()

            # Stage 1: Segmentation Update
            self.current_stage = "seg"
            self.train_epoch(epoch)
            # Update Seg_Disc model if specified
            if self.cfg.train.seg_disc_update:
                self._update_seg_disc_model()
            # Stage 2: Generator/Discriminator Update
            if self.cfg.train_gan is not None:
                self.current_stage = "gan"
                self.train_epoch(epoch)

            self._step_scheduler(epoch)
            self.validate_epoch(epoch)

            self.logger.info(
                f"End of Epoch {epoch}, Total-Time (Train + Val): '{time.time() - start_time_epoch:.2f}' "
                f"Best {self.best_metric.name} {self.best_metric.value:.4f} @ epoch '{self.best_epoch}'."
            )
            self.logger.info("-" * 40)


def main(args):
    cfg = load_config(args.config_file, args.opts)
    trainer = SynthMetaSegTrainer(cfg, debug=args.debug, no_progress=args.no_progress)
    trainer.logger.log_params(cfg, args)
    trainer.resume_or_load(ckpt_path=args.ckpt_path, resume=args.resume)
    trainer.train()


if __name__ == "__main__":
    parse_args_and_launch(main)  # pragma: no cover
