"""
Validation Pipeline for U-Net Segmentation

Computes IoU and other segmentation metrics on held-out validation data.
"""

import numpy as np
from typing import Dict, Any, List, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class SegmentationValidator:
    """
    Validator for storm segmentation model.
    
    Computes:
    - Intersection over Union (IoU)
    - Dice coefficient
    - Precision, Recall, F1 score
    - Pixel accuracy
    """
    
    def __init__(
        self,
        model: nn.Module,
        val_loader: DataLoader,
        device: str,
        threshold: float = 0.05
    ):
        """
        Initialize validator.
        
        Args:
            model: Trained segmentation model
            val_loader: Validation dataloader
            device: Device to run validation
            threshold: Probability threshold for binary predictions
        """
        self.model = model
        self.val_loader = val_loader
        self.device = device
        self.threshold = threshold
    
    @torch.no_grad()
    def evaluate(self) -> float:
        """
        Run full validation and return IoU.
        
        Returns:
            Mean IoU across all validation samples
        """
        self.model.eval()
        
        total_iou = 0.0
        num_samples = 0
        
        for batch in self.val_loader:
            # Move to device
            features = batch['features'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # Forward pass
            outputs = self.model(features)
            
            # Compute IoU for batch
            batch_iou = self.compute_batch_iou(outputs, masks)
            total_iou += batch_iou
            num_samples += 1
        
        mean_iou = total_iou / max(num_samples, 1)
        return mean_iou
    
    @torch.no_grad()
    def compute_batch_iou(
        self,
        outputs: torch.Tensor,
        masks: torch.Tensor
    ) -> float:
        """
        Compute IoU for a batch of predictions.
        
        Args:
            outputs: Model logits (B, 1, H, W)
            masks: Ground truth masks (B, 1, H, W)
            
        Returns:
            Mean IoU for the batch
        """
        # Apply sigmoid and threshold
        predictions = torch.sigmoid(outputs)
        predictions = (predictions > self.threshold).float()
        
        # Flatten
        preds_flat = predictions.view(-1)
        masks_flat = masks.view(-1)
        
        # Compute IoU
        intersection = (preds_flat * masks_flat).sum()
        union = preds_flat + masks_flat - (preds_flat * masks_flat)
        union = union.sum()
        
        # Handle empty mask case
        if union == 0:
            return 1.0 if intersection == 0 else 0.0
        
        iou = intersection / union
        return iou.item()
    
    @torch.no_grad()
    def compute_metrics(self) -> Dict[str, float]:
        """
        Compute comprehensive segmentation metrics.
        
        Returns:
            Dictionary with IoU, Dice, Precision, Recall, F1, Accuracy
        """
        self.model.eval()
        
        all_preds = []
        all_masks = []
        
        for batch in self.val_loader:
            # Move to device
            features = batch['features'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # Forward pass
            outputs = self.model(features)
            predictions = (torch.sigmoid(outputs) > self.threshold).float()
            
            # Store
            all_preds.append(predictions)
            all_masks.append(masks)
        
        # Concatenate all batches
        all_preds = torch.cat(all_preds, dim=0)
        all_masks = torch.cat(all_masks, dim=0)
        
        # Flatten
        preds_flat = all_preds.view(-1)
        masks_flat = all_masks.view(-1)
        
        # Compute metrics
        tp = (preds_flat * masks_flat).sum()
        fp = ((1 - masks_flat) * preds_flat).sum()
        fn = (masks_flat * (1 - preds_flat)).sum()
        tn = ((1 - preds_flat) * (1 - masks_flat)).sum()
        
        # IoU
        intersection = tp
        union = tp + fp + fn
        iou = (intersection / union) if union > 0 else 0.0
        
        # Dice (F1)
        dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        
        # Precision
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        
        # Recall
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        # Accuracy
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
        
        return {
            'iou': iou.item(),
            'dice': dice.item(),
            'precision': precision.item(),
            'recall': recall.item(),
            'f1': dice.item(),
            'accuracy': accuracy.item()
        }
    
    def get_sample_predictions(
        self,
        n_samples: int = 5
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Get sample predictions for visualization.
        
        Args:
            n_samples: Number of samples to return
            
        Returns:
            List of (features, masks, predictions) tuples
        """
        self.model.eval()
        samples = []
        
        for i, batch in enumerate(self.val_loader):
            if len(samples) >= n_samples:
                break
            
            # Move to device
            features = batch['features'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # Forward pass
            outputs = self.model(features)
            predictions = (torch.sigmoid(outputs) > self.threshold).float()
            
            # Store
            for j in range(min(len(features), n_samples - len(samples))):
                samples.append((
                    features[j],
                    masks[j],
                    predictions[j]
                ))
            
            if len(samples) >= n_samples:
                break
        
        return samples


def validate_model(
    model: nn.Module,
    val_loader: DataLoader,
    device: str
) -> Dict[str, float]:
    """
    Validate trained model and return metrics.
    
    Args:
        model: Trained segmentation model
        val_loader: Validation dataloader
        device: Device to run validation
        
    Returns:
        Dictionary with validation metrics
    """
    validator = SegmentationValidator(model, val_loader, device)
    metrics = validator.compute_metrics()
    
    print("\nValidation Metrics:")
    for metric, value in metrics.items():
        print(f"  {metric.capitalize()}: {value:.4f}")
    
    return metrics


if __name__ == '__main__':
    print("SegmentationValidator module loaded successfully")
