from typing import List, Dict, Tuple

import torch
from monai.losses import FocalLoss, DiceCELoss
from torch import nn
from torch.nn.modules.loss import _Loss

from utils import to_tensor, Config
from .deterministic_losses import DeterministicCrossEntropyLoss, DeterministicDiceCELoss
from .gan_losses import GANLoss, GradientPenaltyLoss
from .kd_losses import KDLoss, ProtoLoss


def build_loss(loss_cfg, deterministic_algorithms) -> _Loss:
    if isinstance(loss_cfg, (list, tuple)):
        loss = MultiLoss(loss_cfg, deterministic_algorithms)
        return loss

    loss_cfg = Config(loss_cfg)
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
    elif loss_name == 'l1':
        loss = nn.L1Loss()
    elif loss_name == 'gan':
        loss = GANLoss(
            gan_mode=loss_cfg.mode or 'lsgan',
            target_real_label=loss_cfg.target_real_label or 1.0,
            target_fake_label=loss_cfg.target_fake_label or 0.0
        )
    elif loss_name == 'gradient_penalty':
        loss = GradientPenaltyLoss()
    else:
        raise ValueError(f"Loss {loss_cfg.name} not supported")
    if loss_cfg.params is not None:
        loss = ParameterMappedLoss(loss, loss_cfg.params.to_dict())
    return loss


class ParameterMappedLoss(_Loss):
    """
    Wraps a loss function to map input keyword arguments to the expected parameters of the loss.

    Example:
        If the underlying loss expects `input` and `target`, but your training loop provides
        `predictions` and `labels`, you can use this wrapper to map them accordingly.

    Args:
        loss: The loss function to wrap.
        params: A dictionary mapping expected parameter names to actual argument names.
                For example, {'input': 'predictions', 'target': None}.
    """
    def __init__(self, loss: _Loss, params: Dict[str, str]):
        super().__init__()
        self.loss = loss
        self.params = params

    def forward(self, **kwargs) -> torch.Tensor:
        mapped_kwargs = {}
        for param, arg in self.params.items():
            arg = arg or param  # No renaming if arg is None or empty
            if arg in kwargs:
                mapped_kwargs[param] = kwargs[arg]
        return self.loss(**mapped_kwargs)


class MultiLoss(_Loss):
    def __init__(self, loss_cfgs: List, deterministic_algorithms: bool = False):
        super().__init__()
        loss_cfgs = [Config(cfg) for cfg in loss_cfgs]
        for cfg in loss_cfgs:
            assert cfg.alpha is not None, f"alpha must be specified for loss `{cfg.name}`"
        self.names = [cfg.name for cfg in loss_cfgs]
        self.losses = nn.ModuleList([
            build_loss(cfg, deterministic_algorithms) for cfg in loss_cfgs
        ])
        alphas = torch.tensor([float(cfg.alpha) for cfg in loss_cfgs], dtype=torch.float32)
        self.register_buffer('alphas', alphas)

    def forward(self, **kwargs):
        losses = []
        total_loss = None
        for name, alpha, loss in zip(self.names, self.alphas, self.losses):
            loss_val = loss(**kwargs)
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
