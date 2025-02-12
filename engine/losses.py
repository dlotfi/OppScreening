from monai.losses import DeepSupervisionLoss
from torch import nn


def build_loss(loss_cfg, deep_supervision=False):
    loss_name = loss_cfg.name.lower()
    if loss_name == 'crossentropy':
        loss = nn.CrossEntropyLoss()
    else:
        raise ValueError(f"Loss {loss_cfg.name} not supported")
    if deep_supervision:
        loss = DeepSupervisionLoss(loss)
    return loss
