from typing import List, Dict, Tuple

import torch
from monai.losses import FocalLoss, DiceCELoss
from torch import nn

from utils import to_tensor
from .deterministic_losses import DeterministicCrossEntropyLoss, DeterministicDiceCELoss
from .kd_losses import KDLoss, ProtoLoss


def build_loss(loss_cfg, deterministic_algorithms) -> nn.Module:
    loss_name = loss_cfg.name.lower()
    if isinstance(loss_cfg, list):
        loss = MultiLoss(loss_cfg, deterministic_algorithms)
    elif loss_name == 'crossentropy':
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


class MultiLoss(nn.Module):
    def __init__(self, loss_cfgs: List, deterministic_algorithms: bool = False):
        super().__init__()
        for cfg in loss_cfgs:
            assert cfg.alpha is not None, f"alpha must be specified for loss `{cfg.name}`"
        self.names = [cfg.name for cfg in loss_cfgs]
        self.criteria = nn.ModuleList([
            build_loss(cfg, deterministic_algorithms) for cfg in loss_cfgs
        ])
        alphas = torch.tensor([float(cfg.alpha) for cfg in loss_cfgs], dtype=torch.float32)
        self.register_buffer('alphas', alphas)

    def forward(self, **kwargs):
        losses = []
        total_loss = None
        for name, alpha, criterion in zip(self.names, self.alphas, self.criteria):
            loss_val = criterion(**kwargs)
            weighted = loss_val * alpha
            total_loss = weighted if total_loss is None else (total_loss + weighted)
            losses.append((name, loss_val))
        if total_loss is None:
            total_loss = torch.tensor(0.0, device=self.alphas.device)
        return MultiLossValue(losses, total_loss)


class MultiLossValue:
    """
    Container for detailed losses and their total.

    - losses: list of (name, tensor) pairs
    - total_loss: scalar tensor
    """
    def __init__(self, losses: List[Tuple[str, torch.Tensor]], total_loss: torch.Tensor):
        self.losses: List[Tuple[str, torch.Tensor]] = list(losses)
        self.total_loss: torch.Tensor = total_loss

    def __iter__(self):
        return iter(self.losses)

    def __len__(self) -> int:
        return len(self.losses)

    def __getitem__(self, idx: int) -> Tuple[str, torch.Tensor]:
        return self.losses[idx]

    def __repr__(self) -> str:
        parts = ", ".join([f"{n}={v.item():.6f}" for n, v in self.losses])
        return f"MultiLossValue(total={self.total_loss.item():.6f}, details=[{parts}])"
