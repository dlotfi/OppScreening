import _suppress_warnings
import time
import torch

from engine import DefaultTrainer, build_optimizer, build_scheduler, parse_args_and_launch
from gan_eval import GANEvaluator
from losses import build_loss, MultiLossValue
from models import build_model, create_ddp_model
from utils import average_stats, load_config


class GANTrainer(DefaultTrainer):
    def __init__(self, cfg, debug, **kwargs):
        # Initialize with generator as the main model
        super().__init__(cfg, debug, **kwargs)
        assert cfg.task == "GAN", f"Task should be 'GAN', got '{cfg.task}'"

        # Build discriminator and its components
        self.discriminator = build_model(
            cfg.discriminator, cfg.deterministic_algorithms).to(self.device)
        self.discriminator = create_ddp_model(self.discriminator)
        self.discriminator_criterion = build_loss(
            cfg.train.discriminator_loss, cfg.deterministic_algorithms).to(self.device)
        self.discriminator_optimizer = build_optimizer(
            cfg.train.optimizer, self.discriminator.parameters())
        self.lr_discriminator_scheduler = build_scheduler(
            cfg.train.scheduler, self.discriminator_optimizer, cfg.train.max_epochs)
        # Gradient penalty for discriminator (if specified)
        self.gp_alpha = cfg.train.discriminator_loss.gp_alpha or 0
        if self.gp_alpha > 0:
            self.gp_loss = build_loss(
                {'name': 'gradient_penalty'}, cfg.deterministic_algorithms).to(self.device)

        # Track losses separately
        self.generator = self.model  # Alias for clarity

    @classmethod
    def build_evaluator(cls, cfg, debug, logger, seed, device, model):
        eval_loader = cls.build_eval_loader(cfg, logger, debug)
        return GANEvaluator(
            cfg, debug, output_results=False,
            logger=logger, seed=seed, device=device,
            eval_loader=eval_loader, model=model
        )

    def get_train_batch_stats(self, batch_data):
        stats = super().get_train_batch_stats(batch_data)
        stats['d_lr'] = self.discriminator_optimizer.param_groups[0]['lr']
        return stats

    @classmethod
    def format_stats_for_log(cls, stats_list):
        stats = average_stats(stats_list)
        stats_log = \
            f"Data-Time: {stats['data_time']:.3f} " + \
            f"Batch-Time: {stats['batch_time']:.3f} " + \
            f"G-Loss: {stats['g_loss']:.5f} " + \
            f"D-Loss: {stats['d_loss']:.5f} " + \
            f"G-LR: {stats['lr']:.6f} " + \
            f"D-LR: {stats['d_lr']:.6f}"
        for stat_name, stat_val in stats.items():
            if stat_name.startswith('g_loss_') or stat_name.startswith('d_loss_'):
                stats_log += f" {stat_name}: {stat_val:.5f}"
        return stats_log

    @classmethod
    def get_stats_to_write(cls, stats_list):
        stats = average_stats(stats_list)
        stats_to_write = [
            ("g_loss", stats['g_loss']),
            ("d_loss", stats['d_loss']),
            ("g_lr", stats['lr']),
            ("d_lr", stats['d_lr'])
        ]
        stats_to_write.extend(
            (stat_name, stat_val) for stat_name, stat_val in stats.items() \
            if stat_name.startswith('g_loss_') or stat_name.startswith('d_loss_')
        )
        return stats_to_write

    def step_scheduler(self, epoch):
        super().step_scheduler(epoch)
        self.lr_discriminator_scheduler.step()

    def train_batch(self, batch_data):
        start = time.time()

        real_images = batch_data['image'].to(self.device)  # Target images
        masks = batch_data['mask'].to(self.device, dtype=real_images.dtype)  # Input masks

        # Train discriminator
        d_loss, d_loss_stats = self._train_discriminator_step(masks, real_images)

        # Train generator
        g_loss, g_loss_stats = self._train_generator_step(masks, real_images)

        total_loss = g_loss + d_loss

        stats = self.get_train_batch_stats(batch_data)
        stats['batch_time'] = time.time() - start
        stats.update(d_loss_stats)
        stats.update(g_loss_stats)
        return total_loss, stats

    def _train_discriminator_step(self, masks, real_images):
        """Train discriminator for one step"""
        self.discriminator.train()
        self.generator.eval()  # Don't update generator

        # Zero discriminator gradients
        self.discriminator_optimizer.zero_grad()

        with torch.amp.autocast(self.device.type):
            # Generate fake images
            with torch.no_grad():
                fake_images = self.generator(masks)

            # Create the combined inputs for real and fake data
            real_combined = torch.cat([masks, real_images], dim=1)
            fake_combined = torch.cat([masks, fake_images.detach()], dim=1)

            # Combine them into a single batch for one forward pass
            # This doubles the batch size seen by the discriminator
            combined_inputs = torch.cat([real_combined, fake_combined], dim=0)
            combined_preds = self.discriminator(combined_inputs)

            # Split the predictions back into real and fake parts
            pred_real, pred_fake = torch.chunk(combined_preds, 2, dim=0)

            # Real & fake data loss
            loss_real = self.discriminator_criterion(prediction=pred_real, target_is_real=True)
            loss_fake = self.discriminator_criterion(prediction=pred_fake, target_is_real=False)

            # Total discriminator loss
            d_loss = (loss_real + loss_fake) * 0.5

            d_loss_stats = {}
            if self.gp_alpha > 0:
                loss_gp = self.gp_loss(self.discriminator, real_combined, fake_combined)
                d_loss_stats = {'d_loss_gan': d_loss.item(), 'd_loss_gp': loss_gp.item()}
                # Add gradient penalty to total loss
                d_loss = d_loss + self.gp_alpha * loss_gp
            d_loss_stats.update({'d_loss': d_loss.item()})

        # Backward pass
        self.scaler.scale(d_loss).backward()
        self.scaler.step(self.discriminator_optimizer)
        self.scaler.update()

        return d_loss.item(), d_loss_stats

    def _train_generator_step(self, masks, real_images):
        """Train generator for one step"""
        self.generator.train()
        self.discriminator.eval()  # Don't update discriminator

        # Zero generator gradients
        self.optimizer.zero_grad()

        with torch.amp.autocast(self.device.type):
            # Generate fake images
            fake_images = self.generator(masks)

            # Adversarial loss (fool discriminator)
            fake_combined = torch.cat([masks, fake_images], dim=1)
            pred_fake = self.discriminator(fake_combined)

            # Calculate generator loss using the combined loss
            g_loss = self.criterion(
                prediction=pred_fake,
                target_is_real=True,
                fake_image=fake_images,
                real_image=real_images
            )

            g_loss_stats = {}
            if isinstance(g_loss, MultiLossValue):
                g_loss_stats = {f"g_loss_{name.lower()}": val.item() for name, val in g_loss}
                g_loss = g_loss.total_loss
            g_loss_stats.update({'g_loss': g_loss.item()})

        # Backward pass
        self.scaler.scale(g_loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()

        return g_loss.item(), g_loss_stats

    def save_checkpoint(self, epoch, metrics_data, postfix):
        models = [self.generator, self.discriminator]
        optimizers = [self.optimizer, self.discriminator_optimizer]
        lr_schedulers = [self.lr_scheduler, self.lr_discriminator_scheduler]
        names = ['generator', 'discriminator']
        for model, optimizer, lr_scheduler, name in zip(models, optimizers, lr_schedulers, names):
            self.checkpoint_saver.save(model, optimizer, lr_scheduler, epoch,
                metrics_data, f"{name}_{postfix}", self.best_metric, self.best_epoch)

    def resume_or_load(self, ckpt_path=None, model=None, optimizer=None, lr_scheduler=None, resume=False):
        models = model or [self.generator, self.discriminator]
        optimizers = optimizer or [self.optimizer, self.discriminator_optimizer]
        lr_schedulers = lr_scheduler or [self.lr_scheduler, self.lr_discriminator_scheduler]
        super().resume_or_load(ckpt_path, models, optimizers, lr_schedulers, resume)


def main(args):
    cfg = load_config(args.config_file, args.opts)
    trainer = GANTrainer(cfg, args.debug)
    trainer.logger.log_params(cfg, args)
    trainer.resume_or_load(ckpt_path=args.ckpt_path, resume=args.resume)
    trainer.train()


if __name__ == "__main__":
    parse_args_and_launch(main)  # pragma: no cover
