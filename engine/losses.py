import torch
from monai.losses import FocalLoss


def build_loss(loss_cfg):
    loss_name = loss_cfg.name.lower()
    if loss_name == 'crossentropy':
        loss = torch.nn.CrossEntropyLoss(
            weight=torch.tensor(loss_cfg.weight) if loss_cfg.weight is not None else None,
        )
    elif loss_name == 'focal':
        loss = FocalLoss(
            gamma=loss_cfg.gamma or 2.0,
            weight=loss_cfg.weight,
            use_softmax=True,
            to_onehot_y=True
        )
    else:
        raise ValueError(f"Loss {loss_cfg.name} not supported")
    return loss
