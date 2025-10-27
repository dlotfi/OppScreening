import _suppress_warnings
import torch

from engine import DefaultTrainer, build_optimizer, build_scheduler, parse_args_and_launch
from pix2pix_eval import Pix2PixEvaluator
from losses import build_loss, MultiLossValue
from models import build_model
from utils import load_config


class Pix2PixTrainer(DefaultTrainer):
    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, keys=["Gen", "Disc"], **kwargs)

    @classmethod
    def build_model(cls, cfg):
        return {
            'Gen': build_model(cfg.model.generator, cfg.deterministic_algorithms),
            'Disc': build_model(cfg.model.discriminator, cfg.deterministic_algorithms)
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
        losses = {
            'Gen': build_loss(cfg.train.loss.generator, cfg.deterministic_algorithms),
            'Disc': build_loss(cfg.train.loss.discriminator, cfg.deterministic_algorithms)
        }
        # Gradient penalty for discriminator (if specified)
        gp_alpha = cfg.train.discriminator_loss.gp_alpha or 0
        if gp_alpha > 0:
            losses['Disc_GP'] = build_loss(
                {'name': 'gradient_penalty'}, cfg.deterministic_algorithms)
        return losses

    @classmethod
    def build_evaluator(cls, cfg, logger, debug, seed, device, model, no_progress):
        eval_loader = cls.build_eval_loader(cfg, logger, device, debug)
        return Pix2PixEvaluator(
            cfg, logger=logger, debug=debug, seed=seed, device=device, model=model["Gen"], no_progress=no_progress,
            output_results=False, eval_loader=eval_loader)

    def train_batch(self, batch_data):
        real_images = batch_data['image'].to(self.device)  # Target images
        masks = batch_data['mask'].to(self.device, dtype=real_images.dtype)  # Input masks

        # Train discriminator
        d_loss, d_loss_stats = self._train_discriminator_step(masks, real_images)
        # Train generator
        g_loss, g_loss_stats = self._train_generator_step(masks, real_images)

        return g_loss + d_loss, d_loss_stats | g_loss_stats

    def _train_discriminator_step(self, masks, real_images):
        """Train discriminator for one step"""
        self.model["Disc"].train()
        self.model["Gen"].eval()  # We won't update generator

        # Zero discriminator gradients
        self.optimizer["Disc"].zero_grad()

        with torch.amp.autocast(self.device.type):
            # Generate fake images
            with torch.no_grad():
                fake_images = self.model["Gen"](masks)

            # Create the combined inputs for real and fake data
            real_combined = torch.cat([masks, real_images], dim=1)
            fake_combined = torch.cat([masks, fake_images.detach()], dim=1)

            # Combine them into a single batch for one forward pass
            # This doubles the batch size seen by the discriminator
            combined_inputs = torch.cat([real_combined, fake_combined], dim=0)
            combined_preds = self.model["Disc"](combined_inputs)

            # Split the predictions back into real and fake parts
            pred_real, pred_fake = torch.chunk(combined_preds, 2, dim=0)

            # Real & fake data loss
            loss_real = self.criterion["Disc"](prediction=pred_real, target_is_real=True)
            loss_fake = self.criterion["Disc"](prediction=pred_fake, target_is_real=False)

            # Total discriminator loss
            d_loss = (loss_real + loss_fake) * 0.5

            d_loss_stats = {}
            if "Disc_GP" in self.criterion:
                gp_alpha = self.cfg.train.discriminator_loss.gp_alpha
                loss_gp = self.criterion["Disc_GP"](self.model["Disc"], real_combined, fake_combined)
                d_loss_stats = {'loss_Disc_GAN': d_loss.item(), 'loss_Disc_GP': loss_gp.item()}
                # Add gradient penalty to total loss
                d_loss = d_loss + gp_alpha * loss_gp
            d_loss_stats.update({'loss_Disc': d_loss.item()})

        # Backward pass
        self.scaler.scale(d_loss).backward()
        self.scaler.step(self.optimizer["Disc"])
        self.scaler.update()

        return d_loss.item(), d_loss_stats

    def _train_generator_step(self, masks, real_images):
        """Train generator for one step"""
        self.model["Gen"].train()
        self.model["Disc"].eval()  # We won't update discriminator, although its gradients are calculated

        # Zero generator gradients
        self.optimizer.zero_grad()

        with torch.amp.autocast(self.device.type):
            # Generate fake images
            fake_images = self.model["Gen"](masks)

            # Adversarial loss (fool discriminator)
            fake_combined = torch.cat([masks, fake_images], dim=1)
            pred_fake = self.model["Disc"](fake_combined)

            # Calculate generator loss using the combined loss
            g_loss = self.criterion["Gen"](
                prediction=pred_fake,
                target_is_real=True,
                fake_image=fake_images,
                real_image=real_images
            )

            g_loss_stats = {}
            if isinstance(g_loss, MultiLossValue):
                g_loss_stats = {f"loss_Gen_{name}": val.item() for name, val in g_loss}
                g_loss = g_loss.total_loss
            g_loss_stats.update({'loss_Gen': g_loss.item()})

        # Backward pass
        self.scaler.scale(g_loss).backward()
        self.scaler.step(self.optimizer["Gen"])
        self.scaler.update()

        return g_loss.item(), g_loss_stats


def main(args):
    cfg = load_config(args.config_file, args.opts)
    trainer = Pix2PixTrainer(cfg, debug=args.debug, no_progress=args.no_progress)
    trainer.logger.log_params(cfg, args)
    trainer.resume_or_load(ckpt_path=args.ckpt_path, resume=args.resume)
    trainer.train()


if __name__ == "__main__":
    parse_args_and_launch(main)  # pragma: no cover
