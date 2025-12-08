from torch.optim import Adam, SGD, AdamW

from utils import Config


def build_optimizer(optim_cfg, params):
    optim_cfg = Config(optim_cfg)
    optim_name = optim_cfg.name.lower()
    if optim_name == 'sgd':
        return SGD(
            params,
            lr=optim_cfg.lr,
            momentum=optim_cfg.momentum,
            nesterov=optim_cfg.nesterov,
            weight_decay=optim_cfg.weight_decay
        )
    elif optim_name == 'adam':
        return Adam(
            params,
            lr=optim_cfg.lr,
            weight_decay=optim_cfg.weight_decay or 0,
            betas=tuple(optim_cfg.betas) if optim_cfg.betas is not None else (0.9, 0.999)
        )
    elif optim_name == 'adamw':
        return AdamW(
            params,
            lr=optim_cfg.lr,
            weight_decay=optim_cfg.weight_decay or 0,
            betas=tuple(optim_cfg.betas) if optim_cfg.betas is not None else (0.9, 0.999),
            amsgrad=bool(optim_cfg.amsgrad)
        )
    else:
        raise ValueError(f'Optimizer {optim_cfg.name} not supported')
