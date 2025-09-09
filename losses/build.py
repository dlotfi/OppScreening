from monai.losses import FocalLoss, DiceCELoss
from torch import nn

from utils import to_tensor
from .deterministic_losses import DeterministicCrossEntropyLoss, DeterministicDiceCELoss
from .kd_losses import KDLoss, ProtoLoss


def build_loss(loss_cfg, deterministic_algorithms):
    loss_name = loss_cfg.name.lower()
    if loss_name == 'crossentropy':
        if loss_cfg.bce:
            # BCEWithLogitsLoss supports deterministic
            loss = nn.BCEWithLogitsLoss(pos_weight=to_tensor(loss_cfg.weight))
        else:
            loss_class = DeterministicCrossEntropyLoss if deterministic_algorithms else nn.CrossEntropyLoss
            loss = loss_class(
                weight=to_tensor(loss_cfg.weight),
            )
    elif loss_name == 'focal':
        loss = FocalLoss(
            gamma=loss_cfg.gamma or 2.0,
            weight=to_tensor(loss_cfg.weight),
            use_softmax=not loss_cfg.bce,
            to_onehot_y=not loss_cfg.bce
        )
    elif loss_name == 'crossentropy+dice':
        # MONAI DiceCELoss uses CrossEntropyLoss or BCEWithLogitsLoss based on the input dimensions
        loss_class = DeterministicDiceCELoss if deterministic_algorithms and not loss_cfg.bce else DiceCELoss
        loss = loss_class(
            include_background=loss_cfg.include_background or bool(loss_cfg.bce),
            to_onehot_y=not loss_cfg.bce,
            sigmoid=bool(loss_cfg.bce),
            softmax=not loss_cfg.bce,
            weight=to_tensor(loss_cfg.weight)
        )
    elif loss_name == 'kd':
        loss = KDLoss(
            temperature=loss_cfg.temperature,
            weight=to_tensor(loss_cfg.weight),
            multi_label=bool(loss_cfg.bce)
        )
    elif loss_name == 'proto':
        loss = ProtoLoss(
            weight=to_tensor(loss_cfg.weight),
            multi_label=bool(loss_cfg.bce)
        )
    else:
        raise ValueError(f"Loss {loss_cfg.name} not supported")
    return loss






