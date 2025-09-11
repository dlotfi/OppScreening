import torch
import torch.nn as nn
from torch.nn.modules.loss import _Loss


class GANLoss(_Loss):
    """
    Standard GAN loss with options for LSGAN, vanilla GAN, etc.
    """

    def __init__(self, gan_mode: str = "lsgan",
                 target_real_label: float = 1.0,
                 target_fake_label: float = 0.0):
        """
        Args:
            gan_mode: Type of GAN loss ('lsgan', 'vanilla', 'wgangp')
            target_real_label: Label for real samples
            target_fake_label: Label for fake samples
        """
        super().__init__()
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        self.gan_mode = gan_mode

        if gan_mode == 'lsgan':
            self.loss = nn.MSELoss()
        elif gan_mode == 'vanilla':
            self.loss = nn.BCEWithLogitsLoss()
        elif gan_mode == 'wgangp':
            self.loss = None
        else:
            raise NotImplementedError(f'GAN mode {gan_mode} not implemented')

    def _get_target(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        """Create a tensor with target labels."""
        label = self.real_label if target_is_real else self.fake_label
        return label.expand_as(prediction)

    def forward(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        """
        Calculate loss given Discriminator's output and ground truth labels.

        Args:
            prediction: Discriminator's output
            target_is_real: Whether the input is real or fake
        """

        if self.gan_mode in ("lsgan", "vanilla"):
            target = self._get_target(prediction, target_is_real)
            return self.loss(prediction, target)
        # wgangp
        return -prediction.mean() if target_is_real else prediction.mean()


class GradientPenaltyLoss(_Loss):
    """
    Gradient penalty for WGAN-GP.
    """
    def forward(self, discriminator: nn.Module,
                real_data: torch.Tensor, fake_data: torch.Tensor) -> torch.Tensor:
        """
        Calculate gradient penalty.

        Args:
            discriminator: Discriminator network
            real_data: Real samples
            fake_data: Generated samples
        """
        batch_size = real_data.size(0)
        device = real_data.device

        # Random interpolation between real and fake samples
        alpha = torch.rand(batch_size, 1, 1, 1, 1, device=device)
        interpolated = alpha * real_data + (1 - alpha) * fake_data
        interpolated.requires_grad_(True)

        # Get discriminator output for interpolated samples
        pred = discriminator(interpolated)

        # Calculate gradients
        gradients = torch.autograd.grad(
            outputs=pred,
            inputs=interpolated,
            grad_outputs=torch.ones_like(pred),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]

        # Calculate gradient penalty
        gradients = gradients.view(batch_size, -1)
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()

        return gradient_penalty
