from torch import nn


def build_loss(loss_cfg):
    loss_name = loss_cfg.name.lower()
    if loss_name == 'crossentropy':
        loss = nn.CrossEntropyLoss()
    else:
        raise ValueError(f"Loss {loss_cfg.name} not supported")
    return loss
