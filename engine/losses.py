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
            weight=to_tensor(loss_cfg.weight)
        )
    elif loss_name == 'proto':
        loss = ProtoLoss(
            weight=to_tensor(loss_cfg.weight)
        )
    else:
        raise ValueError(f"Loss {loss_cfg.name} not supported")
    return loss


class KDLoss(nn.Module):
    """
    Knowledge Distillation Loss.
    """
    def __init__(self, temperature, weight=None):
        super().__init__()
        self.temperature = temperature
        self.class_weight = weight
        self.kd_loss = nn.KLDivLoss(reduction='none')

    def forward(self, student_output, teacher_output, **kwargs):
        """
        Args:
            student_output: a tensor of shape (B, C, D, H, W)
            teacher_output: a tensor of shape (B, C, D, H, W)
        """
        soft_teacher_output = F.softmax(teacher_output / self.temperature, dim=1)
        soft_student_output = F.log_softmax(student_output / self.temperature, dim=1)
        loss = self.kd_loss(soft_student_output, soft_teacher_output)

        if self.class_weight is not None:
            loss = loss.sum(dim=1)  # Sum over channel dimension
            with torch.no_grad():
                teacher_pred = teacher_output.argmax(dim=1)
            # Move weights to the correct device
            self.class_weight = self.class_weight.to(teacher_pred.device)
            # Create weight map by indexing with teacher predictions
            weight = self.class_weight[teacher_pred]
            loss = loss * weight

        loss = loss.mean()  # Average over batch and spatial dimensions
        return loss

class ProtoLoss(nn.Module):
    """
    Prototype Similarity Loss.
    """
    def __init__(self, weight=None):
        super().__init__()
        self.class_weight = weight

    def forward(self, student_feature, teacher_feature, labels, **kwargs):
        """
        Args:
            student_feature: a tensor of shape (B, N, D, H, W)
            teacher_feature: a tensor of shape (B, N, D, H, W)
            labels: a tensor of shape (B, 1, D, H, W) with class indices
        """
        eps = 1e-5
        num_spatial_dims = student_feature.ndim - 2
        labels = labels[:, 0]  # (B, D, H, W)

        classes_in_batch = torch.unique(labels)
        if classes_in_batch.numel() == 0:
            return torch.tensor(0.0, device=student_feature.device)

        spatial_dims_for_sum = tuple(range(2, 2 + num_spatial_dims))
        # print("Student Feature Shape: ", student_feature.shape)
        # print("Labels Shape: ", labels.shape)

        total_loss = 0.0
        total_weight = 0.0
        for i in classes_in_batch:
            mask = (labels == i)
            # print("Mask Shape: ", mask.shape)
            samples_with_class = mask.view(mask.shape[0], -1).any(dim=1)
            # print("Samples w/ Classes Shape: ", samples_with_class.shape)

            if not samples_with_class.any():
                continue  # Skip if no samples with this class

            s_feature_filtered = student_feature[samples_with_class]
            t_feature_filtered = teacher_feature[samples_with_class]
            # print("Student Feature Filtered Shape: ", s_feature_filtered.shape)
            mask_filtered = mask[samples_with_class].unsqueeze(1)
            # print("Mask Filtered Shape: ", mask_filtered.shape)

            # Calculate prototypes for samples containing the class
            proto_s = (s_feature_filtered * mask_filtered).sum(dim=spatial_dims_for_sum, keepdim=True) / \
                      (mask_filtered.sum(dim=spatial_dims_for_sum, keepdim=True) + eps)
            proto_t = (t_feature_filtered * mask_filtered).sum(dim=spatial_dims_for_sum, keepdim=True) / \
                      (mask_filtered.sum(dim=spatial_dims_for_sum, keepdim=True) + eps)

            # Calculate similarity maps
            sim_map_s = F.cosine_similarity(s_feature_filtered, proto_s, dim=1, eps=eps)
            sim_map_t = F.cosine_similarity(t_feature_filtered, proto_t, dim=1, eps=eps)

            class_loss = torch.mean((sim_map_s - sim_map_t) ** 2)

            if self.class_weight is not None:
                self.class_weight = self.class_weight.to(student_feature.device)
                w = self.class_weight[i]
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
