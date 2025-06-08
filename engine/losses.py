import torch
from monai.losses import FocalLoss, DiceCELoss

from utils import to_tensor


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
    else:
        raise ValueError(f"Loss {loss_cfg.name} not supported")
    return loss
