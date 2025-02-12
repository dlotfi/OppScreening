from torch.optim.lr_scheduler import CosineAnnealingLR, PolynomialLR, LambdaLR


def build_scheduler(scheduler_cfg, optimizer, scheduler_steps):
    scheduler_name = scheduler_cfg.name.lower() if scheduler_cfg is not None else None
    if scheduler_name is None:
        return LambdaLR(optimizer, lr_lambda=lambda epoch: 1)
    elif scheduler_name == 'cosine':
        return CosineAnnealingLR(
            optimizer,
            T_max=scheduler_steps
        )
    elif scheduler_name == 'polylr':
        return PolynomialLR(
            optimizer,
            total_iters=scheduler_steps,
            power=0.9
        )
    else:
        raise ValueError(f"Scheduler {scheduler_cfg.name} not supported")
