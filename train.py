#!/usr/bin/env python3
"""
Train tornado detection CNN model on NEXRAD radar data.

Usage:
    # Default training
    python train.py

    # Custom parameters
    python train.py --epochs 100 --batch-size 8 --lr 0.001 --input-channels 3

    # Train with specific data directory
    python train.py --data-dir data/nexrad/events --output-dir experiments/training_output

    # Resume from checkpoint
    python train.py --resume experiments/training_output/checkpoint_epoch_10.pth
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from tornado_detection.models.cnn import TornadoCNN
from tornado_detection.pipeline.dataset import NexradTornadoDataset
from tornado_detection.pipeline.raster_converter import PolarToRasterConverter


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train tornado detection CNN model")
    
    # Data
    parser.add_argument("--data-dir", type=str, default="data/nexrad/events",
                        help="Directory containing NEXRAD event data")
    parser.add_argument("--input-channels", type=int, default=3,
                        choices=[1, 2, 3, 4],
                        help="Number of input channels (1=reflectivity, 2=reflectivity+velocity, "
                             "3=reflectivity+velocity+velocity_abs, 4=+velocity_gradient)")
    
    # Training
    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Batch size for training")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4,
                        help="Weight decay for regularization")
    
    # Model
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume training")
    parser.add_argument("--pretrained", action="store_true",
                        help="Use pretrained weights (if available)")
    
    # Output
    parser.add_argument("--output-dir", type=str, default="experiments/training_output",
                        help="Directory to save model checkpoints and logs")
    parser.add_argument("--force-overwrite", action="store_true",
                        help="Force overwrite existing best_model.pth without backup")
    parser.add_argument("--label-file", type=str, default="data/nexrad/labels.json",
                        help="Path to labels.json file")
    
    # Hardware
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cpu", "cuda"],
                        help="Device to use for training")
    
    return parser.parse_args()


def setup_device(device_arg: str):
    """Setup training device."""
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)
    
    print(f"Using device: {device}")
    return device


def load_dataset(data_dir: str, features: list, label_file: str = None):
    """Load NEXRAD dataset with label filtering."""
    print(f"\nLoading dataset from: {data_dir}")
    
    dataset = NexradTornadoDataset(
        data_dir=data_dir,
        features=features,
        label_file=label_file
    )
    
    print(f"Found {len(dataset)} total events")
    
    # Filter out samples without labels (they have None as label)
    labeled_samples = []
    for i in range(len(dataset)):
        sample = dataset.samples[i]
        if sample['label'] is not None:
            labeled_samples.append(i)
    
    print(f"Samples with labels: {len(labeled_samples)}")
    print(f"Samples without labels (skipped): {len(dataset) - len(labeled_samples)}")
    
    if len(labeled_samples) == 0:
        raise ValueError("No labeled samples found! Create labels.json file.")
    
    # Create subset with only labeled samples
    from torch.utils.data import Subset
    train_val_dataset = Subset(dataset, labeled_samples)
    
    # Split into train/val (80/20)
    train_size = int(0.8 * len(train_val_dataset))
    val_size = len(train_val_dataset) - train_size
    
    if train_size == 0 or val_size == 0:
        raise ValueError("Not enough labeled samples for train/val split!")
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        train_val_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    return train_dataset, val_dataset


def train_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc="Training", leave=False)
    for batch in pbar:
        # Get data - handle both dict formats
        images = batch["tensor"].to(device) if "tensor" in batch else batch["images"].to(device)
        labels = batch["label"].to(device) if "label" in batch else batch["labels"].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        output = model(images)
        logits = output["logits"] if isinstance(output, dict) else output
        
        # Compute loss
        loss = criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Track metrics
        total_loss += loss.item()
        predictions = torch.argmax(logits, dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
        
        # Update progress bar
        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{correct / total:.2%}" if total > 0 else "0%"
        })
    
    return total_loss / max(total, 1), correct / max(total, 1)


def validate(model, loader, criterion, device):
    """Validate model on validation set."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc="Validating", leave=False)
    with torch.no_grad():
        for batch in pbar:
            # Get data - handle both dict formats
            images = batch["tensor"].to(device) if "tensor" in batch else batch["images"].to(device)
            labels = batch["label"].to(device) if "label" in batch else batch["labels"].to(device)
            
            # Forward pass
            output = model(images)
            logits = output["logits"] if isinstance(output, dict) else output
            
            # Compute loss
            loss = criterion(logits, labels)
            
            # Track metrics
            total_loss += loss.item()
            predictions = torch.argmax(logits, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    
    avg_loss = total_loss / len(loader)
    accuracy = correct / total
    
    return avg_loss, accuracy


def save_checkpoint(model, optimizer, epoch, loss, accuracy, output_path, force_overwrite=False):
    """Save model checkpoint with automatic backup."""
    # Check if file exists and needs backup
    if os.path.exists(output_path) and not force_overwrite:
        # Create backup
        backup_path = output_path + ".backup"
        import shutil
        shutil.copy2(output_path, backup_path)
        print(f"  ⚠️  Backed up existing model to: {backup_path}")
    
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
        "accuracy": accuracy,
    }
    torch.save(checkpoint, output_path)
    print(f"  ✓ Saved checkpoint: {output_path}")


def main():
    """Main training function."""
    args = parse_args()
    
    # Setup output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Setup device
    device = setup_device(args.device)
    
    # Define features based on input channels
    feature_map = {
        1: ["reflectivity"],
        2: ["reflectivity", "velocity"],
        3: ["reflectivity", "velocity", "velocity_abs"],
        4: ["reflectivity", "velocity", "velocity_abs", "velocity_gradient"]
    }
    features = feature_map[args.input_channels]
    print(f"Using features: {features}")
    
    # Load dataset
    train_dataset, val_dataset = load_dataset(args.data_dir, features, args.label_file)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    # Initialize model
    print(f"\nInitializing model with {args.input_channels} input channels...")
    model = TornadoCNN(num_classes=2, input_channels=args.input_channels)
    model = model.to(device)
    
    # Load checkpoint if resuming
    start_epoch = 0
    if args.resume:
        print(f"Resuming from: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        start_epoch = checkpoint.get("epoch", 0) + 1
        print(f"Resuming from epoch {start_epoch}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    
    # Training loop
    print("\n" + "=" * 60)
    print("TRAINING STARTED")
    print("=" * 60)
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print("=" * 60)
    
    best_val_loss = float("inf")
    best_val_accuracy = 0.0
    
    for epoch in range(start_epoch, args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print("-" * 40)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2%}")
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2%}")
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save best model
        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            best_val_loss = val_loss
            save_checkpoint(
                model, optimizer, epoch, val_loss, val_acc,
                os.path.join(args.output_dir, "best_model.pth"),
                force_overwrite=args.force_overwrite
            )
        
        # Save epoch checkpoint
        save_checkpoint(
            model, optimizer, epoch, val_loss, val_acc,
            os.path.join(args.output_dir, f"checkpoint_epoch_{epoch + 1}.pth")
        )
    
    # Final summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)
    print(f"Best validation accuracy: {best_val_accuracy:.2%}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved to: {os.path.join(args.output_dir, 'best_model.pth')}")
    print("=" * 60)


def test_training_pipeline():
    """Quick test to verify training pipeline works."""
    print("\n" + "=" * 60)
    print("RUNNING QUICK TRAINING TEST")
    print("=" * 60)
    
    # Create minimal dataset
    from tornado_detection.pipeline.dataset import NexradTornadoDataset
    
    # Check if data exists
    data_dir = "data/nexrad/events"
    if not os.path.exists(data_dir):
        print(f"ERROR: Data directory not found: {data_dir}")
        return False
    
    # Load small subset
    try:
        dataset = NexradTornadoDataset(
            data_dir=data_dir,
            features=["reflectivity", "velocity", "velocity_abs"]
        )
        
        if len(dataset) == 0:
            print("ERROR: No data found in dataset")
            return False
        
        print(f"✓ Dataset loaded: {len(dataset)} samples")
        
        # Create model
        model = TornadoCNN(num_classes=2, input_channels=3)
        print("✓ Model initialized")
        
        # Test forward pass
        sample = dataset[0]
        image = sample["tensor"].unsqueeze(0)
        label = sample["label"]
        
        # Skip loss test if no labels available
        output = model(image)
        logits = output["logits"] if isinstance(output, dict) else output
        print(f"✓ Forward pass successful: output shape {logits.shape}")
        
        # Test loss only if labels available
        if label is not None:
            criterion = nn.CrossEntropyLoss()
            loss = criterion(logits, label)
            print(f"✓ Loss computed: {loss.item():.4f}")
        else:
            print("✓ Forward pass successful (no labels available for loss test)")
        
        print("\n✓ All tests passed!")
        return True
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # Check if running test
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        success = test_training_pipeline()
        sys.exit(0 if success else 1)
    
    # Run training
    main()
