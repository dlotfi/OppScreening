import torch
import torch.nn.functional as F
from monai.losses import FocalLoss, DiceCELoss

from utils import to_tensor


class KDLoss(torch.nn.Module):
    """
    Knowledge Distillation Loss.
    """
    def __init__(self, temperature, alpha, weight=None):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.weight = weight
        self.kd_loss = torch.nn.KLDivLoss(reduction='none' if self.weight is not None else 'batchmean')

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

            loss = (loss * weight).mean()

        return loss


def build_loss(loss_cfg):
    loss_name = loss_cfg.name.lower()
    if loss_name == 'crossentropy':
        loss = torch.nn.CrossEntropyLoss(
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
        loss = DiceCELoss(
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
