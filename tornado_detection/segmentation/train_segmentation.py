"""
U-Net Training Script for Storm Segmentation (Physics-Based Masks)

Trains U-Net model on physics-based pseudo-labels (velocity couplet,
hook echo, BWER) with Dice + BCE loss.  Replaces the old GeoJSON/
DBSCAN reflectivity-threshold approach.

Includes validation, checkpointing, and training visualization.
"""

import os
import json
import time
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.amp import GradScaler, autocast

from tornado_detection.segmentation.unet_model import UNet
from tornado_detection.segmentation.physics_mask_dataset import PhysicsMaskDataset
from tornado_detection.segmentation.validation import SegmentationValidator


class PhysicsMaskLoss(nn.Module):
    """Combined Dice + BCE loss for single-channel physics-based masks.

    Physics masks are soft (float [0, 1]) and very sparse (~1-2% nonzero pixels).
    This loss handles the class imbalance better than plain BCE.
    """

    def __init__(self, dice_weight: float = 0.7, bce_weight: float = 0.3):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred:   (B, 1, H, W) raw logits from U-Net
            target: (B, 1, H, W) soft physics mask [0, 1]
        Returns:
            Combined loss scalar.
        """
        # Dice loss (soft, differentiable)
        pred_sig = torch.sigmoid(pred)
        smooth = 1.0
        intersection = (pred_sig * target).sum(dim=(1, 2, 3))
        union = pred_sig.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        dice = 1.0 - (2.0 * intersection + smooth) / (union + smooth)
        dice_loss = dice.mean()

        # BCE loss
        bce_loss = nn.functional.binary_cross_entropy_with_logits(pred, target)

        return self.dice_weight * dice_loss + self.bce_weight * bce_loss


class SegmentationTrainer:
    """
    Trainer for U-Net storm segmentation model.
    
    Features:
    - Mixed precision training (AMP)
    - Learning rate scheduling
    - Model checkpointing (best by IoU)
    - Training/validation metrics logging
    - Early stopping support
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        output_dir: str,
        device: str = None,
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
        dice_weight: float = 0.5,
        ce_weight: float = 0.5
    ):
        """
        Initialize trainer.
        
        Args:
            model: U-Net model
            train_loader: Training dataloader
            val_loader: Validation dataloader
            output_dir: Directory for checkpoints and logs
            device: Device to train on (cuda/cpu)
            lr: Learning rate
            weight_decay: L2 regularization
            dice_weight: Dice loss weight in combined loss
            ce_weight: Cross-entropy loss weight
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.output_dir = Path(output_dir)
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Loss function – Dice + BCE for single-channel physics masks
        self.criterion = PhysicsMaskLoss(
            dice_weight=dice_weight,
            bce_weight=ce_weight,
        )
        
        # Optimizer
        self.optimizer = Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=10
        )
        
        # Mixed precision scaler
        self.scaler = GradScaler('cuda')
        
        # Training state
        self.epoch = 0
        self.best_iou = 0.0
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'val_iou': [],
            'learning_rate': []
        }
        
        print(f"Training on device: {self.device}")
        print(f"Output directory: {self.output_dir}")
    
    def train_epoch(self) -> float:
        """
        Train for one epoch.
        
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(self.train_loader):
            # Move data to device
            features = batch['features'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            with autocast('cuda'):
                outputs = self.model(features)
                loss = self.criterion(outputs, masks)
            
            # Backward pass
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            # Track loss
            total_loss += loss.item()
            num_batches += 1
            
            # Progress logging
            if (batch_idx + 1) % 10 == 0:
                avg_loss = total_loss / (batch_idx + 1)
                print(f"  Batch {batch_idx + 1}/{len(self.train_loader)}, Loss: {avg_loss:.4f}")
        
        return total_loss / num_batches
    
    def validate(self) -> Dict[str, Any]:
        """
        Run validation.
        
        Returns:
            Dictionary with validation metrics
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        # Use validator for IoU calculation
        validator = SegmentationValidator(self.model, self.val_loader, self.device)
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.val_loader):
                # Move data to device
                features = batch['features'].to(self.device)
                masks = batch['mask'].to(self.device)
                
                # Forward pass
                with autocast('cuda'):
                    outputs = self.model(features)
                    loss = self.criterion(outputs, masks)
                
                total_loss += loss.item()
                num_batches += 1
        
        # Calculate IoU
        val_iou = validator.evaluate()
        
        avg_loss = total_loss / num_batches
        
        return {
            'loss': avg_loss,
            'iou': val_iou
        }
    
    def save_checkpoint(self, filename: str, is_best: bool = False):
        """
        Save model checkpoint.
        
        Args:
            filename: Checkpoint filename
            is_best: If True, also save as best_model.pth
        """
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_iou': self.best_iou,
            'training_history': self.training_history
        }
        
        checkpoint_path = self.output_dir / filename
        torch.save(checkpoint, checkpoint_path)
        
        if is_best:
            best_path = self.output_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f"  Saved best model to {best_path}")
    
    def train(
        self,
        num_epochs: int = 50,
        save_interval: int = 5,
        early_stopping_patience: int = 10
    ) -> Dict[str, Any]:
        """
        Full training loop.
        
        Args:
            num_epochs: Number of training epochs
            save_interval: Save checkpoint every N epochs
            early_stopping_patience: Stop if no improvement for N epochs
            
        Returns:
            Training history dictionary
        """
        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        
        patience_counter = 0
        
        for epoch in range(self.epoch, self.epoch + num_epochs):
            self.epoch = epoch
            start_time = time.time()
            
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            
            # Train
            train_loss = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Update scheduler
            self.scheduler.step(val_metrics['iou'])
            
            # Record history
            self.training_history['train_loss'].append(train_loss)
            self.training_history['val_loss'].append(val_metrics['loss'])
            self.training_history['val_iou'].append(val_metrics['iou'])
            self.training_history['learning_rate'].append(
                self.optimizer.param_groups[0]['lr']
            )
            
            # Print epoch summary
            epoch_time = time.time() - start_time
            print(f"\nEpoch Summary:")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f}")
            print(f"  Val IoU: {val_metrics['iou']:.4f}")
            print(f"  Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            print(f"  Time: {epoch_time:.1f}s")
            
            # Save checkpoint
            if (epoch + 1) % save_interval == 0:
                checkpoint_name = f'checkpoint_epoch_{epoch + 1}.pth'
                self.save_checkpoint(checkpoint_name)
            
            # Save best model
            if val_metrics['iou'] > self.best_iou:
                self.best_iou = val_metrics['iou']
                self.save_checkpoint('best_model.pth', is_best=True)
                patience_counter = 0
                print(f"  New best model! IoU: {val_metrics['iou']:.4f}")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break
        
        # Save final training history
        history_path = self.output_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            # Convert numpy types for JSON serialization
            history_serializable = {
                k: [float(vi) for vi in v] 
                for k, v in self.training_history.items()
            }
            json.dump(history_serializable, f, indent=2)
        
        print(f"\nTraining complete!")
        print(f"Best validation IoU: {self.best_iou:.4f}")
        print(f"Final model saved to {self.output_dir / 'best_model.pth'}")
        
        return self.training_history


def train_segmentation_model(
    output_dir: str,
    inputs_dir: str = None,
    masks_dir: str = None,
    index_file: str = None,
    batch_size: int = 2,
    num_epochs: int = 100,
    lr: float = 1e-4,
    val_ratio: float = 0.2,
    device: str = None,
    dice_weight: float = 0.7,
    bce_weight: float = 0.3,
    early_stopping_patience: int = 50,
    label_filter: str = None,
):
    """
    Full training pipeline for U-Net segmentation using physics-based masks.

    Args:
        output_dir: Directory for model checkpoints and logs.
        inputs_dir: Directory with pre-computed physics input .npz files.
        masks_dir:  Directory with pre-computed physics mask .npz files.
        index_file: Path to physics_index.json with event labels.
        batch_size: Training batch size.
        num_epochs: Maximum training epochs.
        lr: Learning rate.
        val_ratio: Validation split ratio.
        device: 'cuda' or 'cpu'.
        dice_weight: Weight for Dice loss.
        bce_weight: Weight for BCE loss.
        early_stopping_patience: Epochs without improvement before stopping.
        label_filter: "tornado", "non-tornado", or None for all.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    if inputs_dir is None:
        inputs_dir = str(project_root / "data" / "nexrad" / "physics_inputs")
    if masks_dir is None:
        masks_dir = str(project_root / "data" / "nexrad" / "physics_masks")
    if index_file is None:
        index_file = str(project_root / "data" / "nexrad" / "physics_index.json")

    print("=" * 60)
    print("U-Net Storm Segmentation Training (Physics Masks)")
    print("=" * 60)

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Create dataloaders from physics mask index
    print("\nCreating dataloaders from physics masks...")
    train_ds, val_ds = PhysicsMaskDataset.from_index(
        index_file=index_file,
        inputs_dir=inputs_dir,
        masks_dir=masks_dir,
        label_filter=label_filter,
        split=1.0 - val_ratio,
        split_seed=42,
    )
    print(f"  Training samples: {len(train_ds)}")
    print(f"  Validation samples: {len(val_ds)}")

    # Weighted sampler: oversample tornado events to balance the dataset
    # Tornado label = 1 gets higher weight than non-tornado = 0
    labels = [1 if train_ds._labels.get(train_ds.stems[i], 0) else 0 for i in range(len(train_ds))]
    class_counts = {0: labels.count(0), 1: labels.count(1)}
    total = len(labels)
    sample_weights = [total / (2 * class_counts.get(l, 1)) for l in labels]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(labels),
        replacement=True
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        num_workers=0, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=0, drop_last=False,
    )

    # Create model
    print("\nCreating U-Net model...")
    model = UNet(in_channels=3, out_channels=1)

    # Create trainer
    trainer = SegmentationTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        output_dir=output_dir,
        device=device,
        lr=lr,
        dice_weight=dice_weight,
        ce_weight=bce_weight,
    )

    # Train
    history = trainer.train(num_epochs=num_epochs)

    return model, history


if __name__ == '__main__':
    OUTPUT_DIR = '/mnt/shared/radar/radar_2.0/experiments/physics_segmentation_training'

    model, history = train_segmentation_model(
        output_dir=OUTPUT_DIR,
        batch_size=2,
        num_epochs=100,
        lr=1e-3,
        dice_weight=1.0,
        bce_weight=0.0,
    )
