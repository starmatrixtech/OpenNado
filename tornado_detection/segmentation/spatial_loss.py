"""
Spatial loss functions for V3 U-Net training.

Provides TV regularization, focal loss, and a mixed loss wrapper
combining MSE + Dice + TV + Focal for weighted continuous mask training.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def tv_loss(pred: torch.Tensor) -> torch.Tensor:
    """
    Total Variation loss — penalizes high-frequency noise in predictions.
    """
    prob = torch.sigmoid(pred)
    dx = torch.diff(prob, dim=3)
    dy = torch.diff(prob, dim=2)
    return (dx.abs().mean() + dy.abs().mean()) / 2


def anti_zero_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Penalize predictions close to 0 when target > 0.

    Prevents the model from collapsing to predicting all zeros by
    adding a penalty for low-confidence predictions on positive pixels.

    Args:
        pred: (B, 1, H, W) raw model output (pre-sigmoid)
        target: (B, 1, H, W) continuous weighted target

    Returns:
        Scalar anti-zero loss
    """
    prob = torch.sigmoid(pred)
    # Only penalize pixels where target > 0
    positive_mask = (target > 0.01).float()
    # Penalty: high when pred is 0 and target > 0
    penalty = ((1 - prob) ** 2) * positive_mask
    return penalty.mean()


def focal_loss(pred: torch.Tensor, target: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    """
    Focal loss for handling class imbalance.

    Down-weights easy examples (where prediction is confident and correct)
    and focuses training on hard-to-classify pixels.

    Args:
        pred: (B, 1, H, W) raw model output (pre-sigmoid)
        target: (B, 1, H, W) continuous weighted target (0-1 range)
        alpha: Weighting factor for positive class
        gamma: Focusing parameter (higher = more focus on hard examples)

    Returns:
        Scalar focal loss
    """
    prob = torch.sigmoid(pred)
    # Clip for numerical stability
    prob = torch.clamp(prob, 1e-6, 1 - 1e-6)

    # Binary cross-entropy per pixel
    bce = -(target * torch.log(prob) + (1 - target) * torch.log(1 - prob))

    # Focal weighting: down-weight easy examples
    # For positive pixels (target > 0): weight = (1 - prob)^gamma
    # For negative pixels (target ≈ 0): weight = prob^gamma
    pt = target * prob + (1 - target) * (1 - prob)
    focal_weight = (1 - pt) ** gamma

    # Alpha balancing
    alpha_t = target * alpha + (1 - target) * (1 - alpha)
    loss = alpha_t * focal_weight * bce

    return loss.mean()


def dice_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """
    Dice loss for region overlap.

    Encourages the model to predict coherent regions that overlap
    with the target mask, rather than scattered pixels.

    Args:
        pred: (B, 1, H, W) raw model output (pre-sigmoid)
        target: (B, 1, H, W) continuous weighted target (0-1 range)
        smooth: Smoothing constant to avoid division by zero

    Returns:
        Scalar Dice loss (1 - Dice coefficient)
    """
    prob = torch.sigmoid(pred)
    # Flatten
    pred_flat = prob.view(pred.size(0), -1)
    target_flat = target.view(target.size(0), -1)

    intersection = (pred_flat * target_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)

    dice = (2.0 * intersection + smooth) / (union + smooth)
    return 1.0 - dice.mean()


class MixedLoss(nn.Module):
    """
    Mixed loss for V3 U-Net training with weighted continuous masks.

    Combines:
    - MSE: Pixel-level regression on continuous weighted targets
    - Dice: Region overlap (coherent blobs)
    - TV: Spatial smoothness (no isolated pixels)
    - Focal: Hard-to-classify pixel focus, handles imbalance
    - Anti-zero: Penalizes predicting 0 when target > 0
    """

    def __init__(
        self,
        mse_weight: float = 0.35,
        dice_weight: float = 0.45,
        tv_weight: float = 0.05,
        focal_weight: float = 0.15,
        anti_zero_weight: float = 0.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        self.mse_weight = mse_weight
        self.dice_weight = dice_weight
        self.tv_weight = tv_weight
        self.focal_weight = focal_weight
        self.anti_zero_weight = anti_zero_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(pred)
        mse = F.mse_loss(prob, target)
        dice = dice_loss(pred, target)
        tv = tv_loss(pred)

        loss = (
            self.mse_weight * mse
            + self.dice_weight * dice
            + self.tv_weight * tv
        )

        if self.focal_weight > 0:
            focal = focal_loss(pred, target, self.focal_alpha, self.focal_gamma)
            loss = loss + self.focal_weight * focal

        if self.anti_zero_weight > 0:
            az = anti_zero_loss(pred, target)
            loss = loss + self.anti_zero_weight * az

        return loss

    def extra_repr(self) -> str:
        return (
            f"MSE={self.mse_weight}, Dice={self.dice_weight}, "
            f"TV={self.tv_weight}, Focal={self.focal_weight}, "
            f"AntiZero={self.anti_zero_weight}"
        )


def get_phase1_loss() -> MixedLoss:
    """Phase 1: MSE(0.5) + Dice(0.3) + TV(0.2) — no focal, focus on structure."""
    return MixedLoss(mse_weight=0.5, dice_weight=0.3, tv_weight=0.2, focal_weight=0.0)


def get_phase2_loss() -> MixedLoss:
    """Phase 2: MSE(0.4) + Dice(0.3) + TV(0.15) + Focal(0.15) — full mixed loss."""
    return MixedLoss(mse_weight=0.4, dice_weight=0.3, tv_weight=0.15, focal_weight=0.15)
