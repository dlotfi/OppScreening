import torch.nn.functional as F
from monai.losses import DiceCELoss
from torch import nn


class DeterministicCrossEntropyLoss(nn.Module):
    def __init__(self, weight=None, reduction='mean', label_smoothing=0.0):
        super().__init__()
        self.weight = weight
        self.reduction = reduction
        self.label_smoothing = label_smoothing
        # Standard CrossEntropyLoss is deterministic for 2D inputs
        self.default_ce = nn.CrossEntropyLoss(
            weight=self.weight,
            reduction=self.reduction,
            label_smoothing=self.label_smoothing
        )

    def forward(self, input, target):
        # Use default CE for 2D inputs, which is deterministic
        if input.dim() == 2:
            return self.default_ce(input, target)

        num_classes = input.shape[1]
        # Reshape to 2D for CrossEntropy
        # (B, C, D, H, W) -> (B*D*H*W, C)
        input_2d = input.permute(0, *range(2, input.dim()), 1).reshape(-1, num_classes)
        # (B, 1, D, H, W) -> (B*D*H*W)
        target_2d = target.view(-1)

        # Handle one-hot encoded targets
        if input_2d.shape == target_2d.shape:
            _, target_2d = target_2d.max(dim=1)

        log_probs = F.log_softmax(input_2d, dim=1)

        # Note: label_smoothing is not implemented for the manual path for simplicity
        return F.nll_loss(
            log_probs,
            target_2d,
            weight=self.weight,
            reduction=self.reduction,
        )

class DeterministicDiceCELoss(DiceCELoss):
    """
    A version of DiceCELoss that uses a deterministic implementation of CrossEntropyLoss.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Override the cross_entropy component with the deterministic version
        self.cross_entropy = DeterministicCrossEntropyLoss(
            weight=kwargs.get("weight"),
            reduction=kwargs.get("reduction", "mean")
        )
