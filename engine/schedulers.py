from itertools import accumulate

from torch.optim.lr_scheduler import CosineAnnealingLR, PolynomialLR, LambdaLR, LinearLR, SequentialLR

from utils import ensure_sequence, Config


def build_scheduler(scheduler_cfg, optimizer, scheduler_steps):
    """
    Build LR scheduler.

    Usage patterns:
      Single scheduler:
        scheduler_cfg = {name='polylr', power=...}
        -> occupies full scheduler_steps.

      Sequential schedulers (list / tuple):
        [
          {'name': 'linear_warmup', 'steps': 5},
          {'name': 'cosine'}  # last without 'steps' consumes remaining steps
        ]

        [
          {'name': 'constant', 'steps': 50},
          {'name': 'linear', 'end_factor': 0.0}  # consumes remaining
        ]

    Supported schedulers:
      constant          : keep LR
      cosine            : CosineAnnealingLR
      polylr            : Polynomial decay (power configurable, default 0.9)
      linear            : LinearLR (start_factor default 1.0, end_factor default 0.0)
      linear_warmup     : Linear warmup 0 -> 1 over its steps (pure scaling)

    Constraints:
      - steps must be positive ints for all segments except the last may omit steps.
      - If all segments specify steps, their sum must equal scheduler_steps.
      - If last omits steps, prior sum must be < scheduler_steps.
    """
    if scheduler_cfg is None:
        scheduler_cfg = {'name': 'constant'}
    scheduler_cfg = [Config(cfg) for cfg in ensure_sequence(scheduler_cfg)]

    if len(scheduler_cfg) == 0:
        raise ValueError("scheduler_cfg list is empty")

    # Derive steps per segment
    explicit_steps = []
    total_explicit = 0
    for i, cfg in enumerate(scheduler_cfg):
        steps = cfg.steps
        if steps is None:
            if i != len(scheduler_cfg) - 1:
                raise ValueError("Only the last scheduler segment may omit 'steps'")
            explicit_steps.append(None)
        else:
            if steps <= 0:
                raise ValueError(f"'steps' must be > 0 (segment {i})")
            explicit_steps.append(int(steps))
            total_explicit += int(steps)

    if explicit_steps[-1] is None:
        remaining = scheduler_steps - total_explicit
        if remaining <= 0:
            raise ValueError("No remaining steps for final segment (check specified steps vs scheduler_steps)")
        explicit_steps[-1] = remaining
    else:
        if total_explicit != scheduler_steps:
            raise ValueError(f"Sum of specified steps ({total_explicit}) != scheduler_steps ({scheduler_steps})")

    # Build each scheduler
    schedulers = []
    for cfg, seg_steps in zip(scheduler_cfg, explicit_steps):
        name = (cfg.name or 'constant').lower()
        if name in ('constant', 'none'):
            scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0)
        elif name == 'cosine':
            eta_min = cfg.eta_min or 0.0
            scheduler = CosineAnnealingLR(optimizer, T_max=seg_steps, eta_min=eta_min)
        elif name == 'polylr':
            power = cfg.power or 0.9
            scheduler = PolynomialLR(optimizer, total_iters=seg_steps, power=power)
        elif name == 'linear':
            start_factor = cfg.start_factor or 1.0
            end_factor = cfg.end_factor or 0.0
            scheduler = LinearLR(optimizer, start_factor=start_factor, end_factor=end_factor, total_iters=seg_steps)
        elif name in ('linear_warmup', 'warmup'):
            # linear scale ~0 -> 1 across seg_steps
            start_factor = 1e-6 if seg_steps > 1 else 1.0
            scheduler = LinearLR(optimizer, start_factor=start_factor, end_factor=1.0, total_iters=seg_steps)
        else:
            raise ValueError(f"Unsupported scheduler name: {name}")

        schedulers.append(scheduler)

    if len(schedulers) == 1:
        return schedulers[0]

    # Milestones: cumulative steps excluding last segment
    milestones = list(accumulate(explicit_steps))[:-1]
    chained = SequentialLR(optimizer, schedulers=schedulers, milestones=milestones)
    return chained
