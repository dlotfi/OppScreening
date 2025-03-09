from monai.losses import FocalLoss
from torch import nn


def build_loss(loss_cfg):
    loss_name = loss_cfg.name.lower()
    if loss_name == 'crossentropy':
        loss = nn.CrossEntropyLoss(
            weight=loss_cfg.class_weights,
        )
    elif loss_name == 'focal':
        loss = FocalLoss(
            gamma=loss_cfg.gamma or 2.0,
            weight=loss_cfg.class_weights,
            use_softmax=True,
            to_onehot_y=True
        )
    else:
        raise ValueError(f"Loss {loss_cfg.name} not supported")
    return loss
