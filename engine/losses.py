import torch
import torch.nn.functional as F
from monai.losses import FocalLoss, DiceCELoss
from torch import nn

from utils import to_tensor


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


class KDLoss(nn.Module):
    """
    Knowledge Distillation Loss.
    - Multi-class (single-label): KLDiv between student log-probs and teacher probs at temperature T, with T^2 factor.
    - Multi-label: BCEWithLogits with sigmoid targets at T (optional), with T^2 factor if logits are divided by T.
    """
    def __init__(
            self,
            temperature: float = 1.0,
            weight: torch.Tensor | None = None,
            multi_label: bool = False
    ):
        super().__init__()
        self.temperature = float(temperature)
        self.register_buffer("class_weight", weight.clone() if weight is not None else None)
        self.multi_label = multi_label

    def forward(self, student_output: torch.Tensor, teacher_output: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Args:
            student_output: a tensor of shape (B, C, D, H, W)
            teacher_output: a tensor of shape (B, C, D, H, W)
        """
        T = self.temperature
        if self.multi_label:
            # Temperature scaling for multilabel is less standard; if dividing logits by T,
            # we should include T^2 to preserve gradient scale.
            s_logit = student_output / T
            t_prob = torch.sigmoid(teacher_output / T)

            loss = F.binary_cross_entropy_with_logits(s_logit, t_prob, reduction="none")  # shape (B, C, ...)

            if self.class_weight is not None:
                w = self.class_weight.to(loss.dtype).to(loss.device).view(1, -1, *([1] * (loss.ndim - 2)))
                loss = loss * w

            # batchmean-like normalization: average over batch, spatial, and classes equally
            loss = loss.mean()
        else:
            # Multi-class KD: KLDiv between log_softmax(student/T) and softmax(teacher/T)
            s_log_prob = F.log_softmax(student_output / T, dim=1)
            t_prob = F.softmax(teacher_output / T, dim=1)

            # Per-element KL with no reduction
            kl = F.kl_div(s_log_prob, t_prob, reduction="none")  # (B, C, ...)

            if self.class_weight is not None:
                w = self.class_weight.to(kl.dtype).to(kl.device).view(1, -1, *([1] * (kl.ndim - 2)))
                kl = kl * w

            # batchmean normalization: sum over non-batch dims, average over batch
            B = student_output.shape[0]
            loss = kl.sum(dim=tuple(range(1, kl.ndim))).sum() / B

        loss = loss * (T * T)
        return loss

class ProtoLoss(nn.Module):
    """
    Prototype Similarity Loss.

    For each class present in the batch, compute class prototypes for student/teacher
    as the masked average of features per-sample, then match their cosine similarity
    maps via MSE. Optionally weight classes via class_weight (shape [C]).
    """
    def __init__(
            self,
            weight: torch.Tensor | None = None,
            multi_label: bool = False
    ):
        super().__init__()
        self.register_buffer("class_weight", weight.clone() if weight is not None else None)
        self.multi_label = multi_label

    def forward(self, student_feature, teacher_feature, labels, **kwargs):
        """
        Args:
            student_feature: a tensor of shape (B, N, D, H, W)
            teacher_feature: a tensor of shape (B, N, D, H, W)
            labels: a tensor of shape (B, 1, D, H, W) with class indices for multi-class (single-label),
                    or (B, C, D, H, W) one-hot for multi-label.
        """
        eps = 1e-5
        spatial_dims = tuple(range(2, student_feature.ndim))

        if self.multi_label:
            # For multi-label, labels are one-hot (B, C, D, H, W)
            one_hot = labels.float()
            C = one_hot.shape[1]
        else:
            # For multi-class, labels are (B, 1, D, H, W) with indices
            idx = labels.squeeze(1).long()
            C = int(idx.max().item()) + 1
            one_hot = F.one_hot(idx, num_classes=C).movedim(-1, 1).float()

        total_loss = torch.tensor(0.0, device=student_feature.device)
        total_weight = torch.tensor(0.0, device=student_feature.device)

        for c in range(C):
            mask = one_hot[:, c:c+1, ...]  # (B,1,...), float
            # Identify samples having at least one voxel of class c
            samples_with_class = mask.flatten(1).sum(dim=1) > 0  # (B,)

            # Skip if no samples in the batch have this class
            if not samples_with_class.any():
                continue

            # Filter features and masks to only include relevant samples
            s_feature_filtered = student_feature[samples_with_class]  # (B', N, ...)
            t_feature_filtered = teacher_feature[samples_with_class]  # (B', N, ...)
            mask_filtered = mask[samples_with_class]               # (B', 1, ...)

            # Per-sample voxel counts for class c, keepdim for broadcasting
            counts = mask_filtered.sum(dim=spatial_dims, keepdim=True).clamp_min(1.0)  # (B',1,1,1,...) depending on dims

            # Prototypes per sample: masked average over spatial dims
            proto_s = (s_feature_filtered * mask_filtered).sum(dim=spatial_dims, keepdim=True) / (counts + eps)  # (B', N, 1, 1, ...)
            proto_t = (t_feature_filtered * mask_filtered).sum(dim=spatial_dims, keepdim=True) / (counts + eps)

            # Cosine similarity maps between features and their respective prototypes
            # Cosine along channel N
            sim_s = F.cosine_similarity(s_feature_filtered, proto_s, dim=1, eps=eps)  # (B', ...)
            sim_t = F.cosine_similarity(t_feature_filtered, proto_t, dim=1, eps=eps)  # (B', ...)

            # MSE over all voxels where class is present (or over all voxels; choose one)
            # Here: average over all voxels in the filtered subset
            class_loss = (sim_s - sim_t).pow(2).mean()

            if self.class_weight is not None:
                w = self.class_weight[c].to(class_loss.dtype).to(class_loss.device)
                total_loss += class_loss * w
                total_weight += w
            else:
                total_loss += class_loss
                total_weight += 1.0

        return total_loss / total_weight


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
