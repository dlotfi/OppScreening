import torch
import torch.nn.functional as F
from monai.losses import FocalLoss, DiceCELoss
from torch import nn

from utils import to_tensor


def build_loss(loss_cfg, deterministic_algorithms):
    loss_name = loss_cfg.name.lower()
    if loss_name == 'crossentropy':
        loss_class = DeterministicCrossEntropyLoss if deterministic_algorithms else nn.CrossEntropyLoss
        loss = loss_class(
            weight=to_tensor(loss_cfg.weight),
        )
    elif loss_name == 'focal':
        loss = FocalLoss(
            gamma=loss_cfg.gamma or 2.0,
            weight=to_tensor(loss_cfg.weight),
            use_softmax=True,
            to_onehot_y=True
        )
    elif loss_name == 'crossentropy+dice':
        loss_class = DeterministicDiceCELoss if deterministic_algorithms else DiceCELoss
        loss = loss_class(
            include_background=loss_cfg.include_background,
            to_onehot_y=True,
            softmax=True,
            weight=to_tensor(loss_cfg.weight)
        )
    elif loss_name == 'kdloss':
        loss = KDLoss(
            temperature=loss_cfg.temperature,
            alpha=loss_cfg.alpha,
            weight=to_tensor(loss_cfg.weight)
        )
    else:
        raise ValueError(f"Loss {loss_cfg.name} not supported")
    return loss


class KDLoss(nn.Module):
    """
    Knowledge Distillation Loss.
    """
    def __init__(self, temperature, alpha, weight=None):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.weight = weight
        self.kd_loss = nn.KLDivLoss(reduction='none')

    def forward(self, student_output, teacher_output):
        """
        Args:
            student_output: a tensor of shape (B, C, D, H, W)
            teacher_output: a tensor of shape (B, C, D, H, W)
        """
        soft_teacher_output = F.softmax(teacher_output / self.temperature, dim=1)
        soft_student_output = F.log_softmax(student_output / self.temperature, dim=1)
        loss = self.kd_loss(soft_student_output, soft_teacher_output)

        if self.weight is not None:
            loss = loss.sum(dim=1)  # Sum over channel dimension
            with torch.no_grad():
                teacher_pred = teacher_output.argmax(dim=1)
            # Move weights to the correct device
            self.weight = self.weight.to(teacher_pred.device)
            # Create weight map by indexing with teacher predictions
            weight = self.weight[teacher_pred]
            loss = loss * weight

        loss = loss.mean()  # Average over batch and spatial dimensions
        return loss


class DeterministicCrossEntropyLoss(nn.Module):
    def __init__(self, weight=None, reduction='mean', label_smoothing=0.0):
        super().__init__()
        self.weight = weight
        self.reduction = reduction
        self.label_smoothing = label_smoothing
        # Standard CrossEntropyLoss is deterministic for 2D inputs
        self.default_ce = nn.CrossEntropyLoss(
            weight=self.weight,
            reduction=self.reduction,
            label_smoothing=self.label_smoothing
        )

    def forward(self, input, target):
        # Use default CE for 2D inputs, which is deterministic
        if input.dim() == 2:
            return self.default_ce(input, target)

        num_classes = input.shape[1]
        # Reshape to 2D for CrossEntropy
        # (B, C, D, H, W) -> (B*D*H*W, C)
        input_2d = input.permute(0, *range(2, input.dim()), 1).reshape(-1, num_classes)
        # (B, 1, D, H, W) -> (B*D*H*W)
        target_2d = target.view(-1)

        # Handle one-hot encoded targets
        if input_2d.shape == target_2d.shape:
            _, target_2d = target_2d.max(dim=1)

        log_probs = F.log_softmax(input_2d, dim=1)

        # Note: label_smoothing is not implemented for the manual path for simplicity
        return F.nll_loss(
            log_probs,
            target_2d,
            weight=self.weight,
            reduction=self.reduction,
        )

class DeterministicDiceCELoss(DiceCELoss):
    """
    A version of DiceCELoss that uses a deterministic implementation of CrossEntropyLoss.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Override the cross_entropy component with the deterministic version
        self.cross_entropy = DeterministicCrossEntropyLoss(
            weight=kwargs.get("weight"),
            reduction=kwargs.get("reduction", "mean")
        )
