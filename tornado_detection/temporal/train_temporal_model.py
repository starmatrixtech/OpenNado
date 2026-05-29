"""
Temporal model training script for tornado risk prediction.

Trains LSTM-based temporal model on 7-scan sequences with:
- Polygon features from U-Net segmentation
- CNN probability scores
- Risk score prediction (0-1)
- Early warning time estimation
"""

import numpy as np
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from datetime import datetime
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))


class TemporalTrainingPipeline:
    """
    End-to-end training pipeline for temporal tornado risk model.
    
    Handles:
    - Dataset loading and preprocessing
    - Model training with validation
    - Checkpoint saving
    - Performance metrics computation
    """
    
    def __init__(
        self,
        data_dir: str,
        output_dir: str,
        sequence_length: int = 7,
        feature_dim: int = 14,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        num_epochs: int = 50,
        device: str = 'cpu'
    ):
        """
        Initialize training pipeline.
        
        Args:
            data_dir: Directory containing temporal sequence data
            output_dir: Directory for training outputs (checkpoints, logs)
            sequence_length: Number of scans per sequence
            feature_dim: Input feature dimension
            hidden_dim: LSTM hidden dimension
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            learning_rate: Learning rate for optimizer
            batch_size: Training batch size
            num_epochs: Number of training epochs
            device: Device to train on ('cpu' or 'cuda')
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.device = device
        
        # Training state
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'train_risk_loss': [],
            'val_risk_loss': []
        }
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def load_dataset(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load temporal sequences from dataset file.
        
        Returns:
            Tuple of (features, labels, metadata)
        """
        dataset_path = self.data_dir / "temporal_sequences.npz"
        
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")
        
        # Load data
        data = np.load(dataset_path, allow_pickle=True)
        
        features = data['features']
        labels = data['labels']
        metadata = data['metadata']
        
        print(f"Loaded {len(features)} sequences")
        print(f"Feature shape: {features.shape}")
        print(f"Label shape: {labels.shape}")
        
        # Count tornado vs non-tornado
        tornado_count = sum(1 for m in metadata if m['is_tornado_event'])
        print(f"Tornado events: {tornado_count}, Non-tornado: {len(metadata) - tornado_count}")
        
        return features, labels, metadata
    
    def train_val_split(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        metadata: np.ndarray,
        val_ratio: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split dataset into training and validation sets.
        
        Args:
            features: Feature sequences
            labels: Labels
            metadata: Event metadata
            val_ratio: Validation set ratio
        
        Returns:
            Tuple of (train_features, val_features, train_labels, val_labels, train_metadata, val_metadata)
        """
        # Shuffle
        indices = np.random.permutation(len(features))
        
        # Split
        val_size = int(len(features) * val_ratio)
        val_indices = indices[:val_size]
        train_indices = indices[val_size:]
        
        return (
            features[train_indices],
            features[val_indices],
            labels[train_indices],
            labels[val_indices],
            metadata[train_indices],
            metadata[val_indices]
        )
    
    def create_model(self):
        """Create temporal model architecture."""
        # Lazy import to avoid errors when torch not available
        try:
            import torch
            import torch.nn as nn
            
            class TemporalRiskModel(nn.Module):
                def __init__(self, input_dim, hidden_dim, num_layers, dropout, num_classes=2):
                    super(TemporalRiskModel, self).__init__()
                    self.input_projection = nn.Linear(input_dim, hidden_dim)
                    self.lstm = nn.LSTM(
                        input_size=hidden_dim,
                        hidden_size=hidden_dim,
                        num_layers=num_layers,
                        batch_first=True,
                        dropout=dropout if num_layers > 1 else 0,
                        bidirectional=True
                    )
                    self.attention = nn.Sequential(
                        nn.Linear(hidden_dim * 2, hidden_dim),
                        nn.Tanh(),
                        nn.Linear(hidden_dim, 1)
                    )
                    self.classifier = nn.Sequential(
                        nn.Linear(hidden_dim * 2, hidden_dim),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                        nn.Linear(hidden_dim, num_classes)
                    )
                    self.risk_head = nn.Sequential(
                        nn.Linear(hidden_dim * 2, hidden_dim),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                        nn.Linear(hidden_dim, 1),
                        nn.Sigmoid()
                    )
                    self.warning_head = nn.Sequential(
                        nn.Linear(hidden_dim * 2, hidden_dim),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                        nn.Linear(hidden_dim, 1)
                    )
                
                def forward(self, x, lengths=None):
                    batch_size, seq_len, _ = x.shape
                    x = self.input_projection(x)
                    
                    if lengths is not None:
                        from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
                        lengths_cpu = lengths.cpu()
                        x_packed = pack_padded_sequence(x, lengths_cpu, batch_first=True, enforce_sorted=False)
                        lstm_out, _ = self.lstm(x_packed)
                        lstm_out, _ = pad_packed_sequence(lstm_out, batch_first=True, padding_value=0.0)
                    else:
                        lstm_out, _ = self.lstm(x)
                    
                    attn_scores = self.attention(lstm_out)
                    attn_weights = nn.functional.softmax(attn_scores, dim=1)
                    context = torch.sum(attn_weights * lstm_out, dim=1)
                    
                    logits = self.classifier(context)
                    risk_score = self.risk_head(context)
                    warning_time = self.warning_head(context)
                    
                    return {
                        'logits': logits,
                        'risk_score': risk_score,
                        'warning_time': warning_time,
                        'attention_weights': attn_weights.squeeze(-1)
                    }
            
            self.model = TemporalRiskModel(
                input_dim=self.feature_dim,
                hidden_dim=self.hidden_dim,
                num_layers=self.num_layers,
                dropout=self.dropout
            ).to(self.device)
            
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=5
            )
            
            print(f"Model created with {sum(p.numel() for p in self.model.parameters())} parameters")
            
        except ImportError as e:
            print(f"Warning: PyTorch not available ({e}). Using mock training.")
            self.model = None
            return False
        
        return True
    
    def train_epoch(self, train_loader) -> Tuple[float, float, float]:
        """Train one epoch."""
        import torch
        
        self.model.train()
        total_loss = 0.0
        total_risk_loss = 0.0
        correct = 0
        total = 0
        
        ce_loss_fn = nn.CrossEntropyLoss()
        mse_loss_fn = nn.MSELoss()
        
        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(self.device)
            batch_labels = batch_labels.to(self.device)
            
            # Get sequence lengths
            lengths = torch.full((batch_features.size(0),), batch_features.size(1), dtype=torch.long)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(batch_features, lengths)
            
            # Compute losses
            ce_loss = ce_loss_fn(outputs['logits'], batch_labels[:, -1])
            risk_loss = mse_loss_fn(outputs['risk_score'].squeeze(), batch_labels[:, -1].float())
            loss = ce_loss + 0.5 * risk_loss
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Track metrics
            total_loss += loss.item()
            total_risk_loss += risk_loss.item()
            
            predictions = torch.argmax(outputs['logits'], dim=1)
            correct += (predictions == batch_labels[:, -1]).sum().item()
            total += batch_labels.size(0)
        
        avg_loss = total_loss / len(train_loader)
        avg_risk_loss = total_risk_loss / len(train_loader)
        accuracy = correct / total
        
        return avg_loss, avg_risk_loss, accuracy
    
    def validate(self, val_loader) -> Tuple[float, float, float]:
        """Validate model."""
        import torch
        
        self.model.eval()
        total_loss = 0.0
        total_risk_loss = 0.0
        correct = 0
        total = 0
        
        ce_loss_fn = nn.CrossEntropyLoss()
        mse_loss_fn = nn.MSELoss()
        
        with torch.no_grad():
            for batch_features, batch_labels in val_loader:
                batch_features = batch_features.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                lengths = torch.full((batch_features.size(0),), batch_features.size(1), dtype=torch.long)
                
                outputs = self.model(batch_features, lengths)
                
                ce_loss = ce_loss_fn(outputs['logits'], batch_labels[:, -1])
                risk_loss = mse_loss_fn(outputs['risk_score'].squeeze(), batch_labels[:, -1].float())
                loss = ce_loss + 0.5 * risk_loss
                
                total_loss += loss.item()
                total_risk_loss += risk_loss.item()
                
                predictions = torch.argmax(outputs['logits'], dim=1)
                correct += (predictions == batch_labels[:, -1]).sum().item()
                total += batch_labels.size(0)
        
        avg_loss = total_loss / len(val_loader)
        avg_risk_loss = total_risk_loss / len(val_loader)
        accuracy = correct / total
        
        return avg_loss, avg_risk_loss, accuracy
    
    def train(self):
        """Run full training pipeline."""
        import torch
        from torch.utils.data import TensorDataset, DataLoader
        
        print("=" * 60)
        print("Temporal Model Training")
        print("=" * 60)
        
        # Load dataset
        print("\n[1/5] Loading dataset...")
        features, labels, metadata = self.load_dataset()
        
        # Split
        print("\n[2/5] Splitting train/val...")
        train_feat, val_feat, train_lab, val_lab, train_meta, val_meta = self.train_val_split(
            features, labels, metadata
        )
        
        # Create model
        print("\n[3/5] Creating model...")
        if not self.create_model():
            print("Mock training - PyTorch not available")
            return
        
        # Create data loaders
        print("\n[4/5] Creating data loaders...")
        train_dataset = TensorDataset(
            torch.FloatTensor(train_feat),
            torch.LongTensor(train_lab)
        )
        val_dataset = TensorDataset(
            torch.FloatTensor(val_feat),
            torch.LongTensor(val_lab)
        )
        
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        
        # Train
        print("\n[5/5] Training...")
        print("-" * 60)
        
        best_val_loss = float('inf')
        
        for epoch in range(self.num_epochs):
            # Train
            train_loss, train_risk_loss, train_acc = self.train_epoch(train_loader)
            
            # Validate
            val_loss, val_risk_loss, val_acc = self.validate(val_loader)
            
            # Update scheduler
            self.scheduler.step(val_loss)
            
            # Track history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['train_risk_loss'].append(train_risk_loss)
            self.history['val_risk_loss'].append(val_risk_loss)
            
            # Print progress
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:3d}/{self.num_epochs} | "
                      f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f} | "
                      f"Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint('best_model.pth')
        
        # Save final model
        self.save_checkpoint('final_model.pth')
        self.save_history()
        
        print("\n" + "=" * 60)
        print("Training Complete!")
        print(f"Best validation loss: {best_val_loss:.4f}")
        print(f"Outputs saved to: {self.output_dir}")
        print("=" * 60)
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        import torch
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'feature_dim': self.feature_dim,
            'hidden_dim': self.hidden_dim,
            'num_layers': self.num_layers,
            'dropout': self.dropout
        }
        
        torch.save(checkpoint, self.output_dir / filename)
    
    def save_history(self):
        """Save training history."""
        history_path = self.output_dir / "training_history.json"
        
        # Convert numpy arrays to lists for JSON serialization
        history_serializable = {
            key: [float(v) for v in vals] for key, vals in self.history.items()
        }
        
        with open(history_path, 'w') as f:
            json.dump(history_serializable, f, indent=2)
        
        print(f"Training history saved to: {history_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Train temporal tornado risk model")
    parser.add_argument("--data-dir", type=str, default="experiments/training_data",
                       help="Directory containing temporal sequence data")
    parser.add_argument("--output-dir", type=str, default="experiments/temporal_training",
                       help="Directory for training outputs")
    parser.add_argument("--sequence-length", type=int, default=7,
                       help="Number of scans per sequence")
    parser.add_argument("--feature-dim", type=int, default=14,
                       help="Input feature dimension")
    parser.add_argument("--hidden-dim", type=int, default=128,
                       help="LSTM hidden dimension")
    parser.add_argument("--num-layers", type=int, default=2,
                       help="Number of LSTM layers")
    parser.add_argument("--dropout", type=float, default=0.3,
                       help="Dropout rate")
    parser.add_argument("--learning-rate", type=float, default=0.001,
                       help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=32,
                       help="Training batch size")
    parser.add_argument("--num-epochs", type=int, default=50,
                       help="Number of training epochs")
    parser.add_argument("--device", type=str, default="cpu",
                       help="Device to train on (cpu or cuda)")
    
    args = parser.parse_args()
    
    # Create pipeline
    pipeline = TemporalTrainingPipeline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        sequence_length=args.sequence_length,
        feature_dim=args.feature_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        device=args.device
    )
    
    # Run training
    pipeline.train()


if __name__ == "__main__":
    main()
