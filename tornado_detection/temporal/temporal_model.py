"""
Temporal model for tornado risk prediction using 7-scan sequences.

Architecture: LSTM-based temporal model that processes sequential storm features
from multiple radar scans to predict tornado risk scores and early warning timing.

Inputs (per scan in sequence):
- Polygon features: centroid, area, velocity stats, rotation indicators
- CNN probabilities: tornado/no-tornado confidence scores
- Image features (optional): flattened CNN bottleneck features

Output:
- Risk score (0-1): Probability of tornado occurrence within next 30 minutes
- Early warning time: Predicted time until tornado onset (if applicable)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple, List
import numpy as np


class TemporalRiskModel(nn.Module):
    """
    LSTM-based temporal model for tornado risk prediction.
    
    Processes sequences of storm features from multiple radar scans to predict
    tornado risk scores and early warning timing.
    
    Args:
        input_dim: Dimension of input feature vector per scan
        hidden_dim: Hidden dimension size for LSTM layers
        num_layers: Number of LSTM layers
        dropout: Dropout rate
        num_classes: Number of output classes (2 for binary classification)
    """
    
    def __init__(
        self,
        input_dim: int = 20,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_classes: int = 2
    ):
        super(TemporalRiskModel, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_classes = num_classes
        
        # Input projection to hidden dimension
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Attention mechanism for sequence weighting
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # *2 for bidirectional
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Output layers
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        # Risk score head (regression)
        self.risk_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        # Early warning time head (regression, in minutes)
        self.warning_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through temporal model.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_dim)
            lengths: Optional tensor of sequence lengths for packing (batch_size,)
        
        Returns:
            Dictionary containing:
                - 'logits': Classification logits (batch_size, num_classes)
                - 'risk_score': Risk probability (batch_size, 1)
                - 'warning_time': Predicted warning time (batch_size, 1)
                - 'attention_weights': Attention weights (batch_size, sequence_length)
        """
        batch_size, seq_len, _ = x.shape
        
        # Project input to hidden dimension
        x = self.input_projection(x)  # (batch, seq, hidden)
        
        # Pack sequence if lengths provided
        if lengths is not None:
            from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
            lengths_cpu = lengths.cpu()
            x_packed = pack_padded_sequence(x, lengths_cpu, batch_first=True, enforce_sorted=False)
            lstm_out, _ = self.lstm(x_packed)
            lstm_out, _ = pad_packed_sequence(lstm_out, batch_first=True, padding_value=0.0)
        else:
            lstm_out, _ = self.lstm(x)  # (batch, seq, hidden*2)
        
        # Compute attention weights
        attn_scores = self.attention(lstm_out)  # (batch, seq, 1)
        attn_weights = F.softmax(attn_scores, dim=1)  # (batch, seq, 1)
        
        # Weighted sum of sequence
        context = torch.sum(attn_weights * lstm_out, dim=1)  # (batch, hidden*2)
        
        # Classification output
        logits = self.classifier(context)  # (batch, num_classes)
        
        # Risk score output
        risk_score = self.risk_head(context)  # (batch, 1)
        
        # Warning time output (only meaningful for tornado samples)
        warning_time = self.warning_head(context)  # (batch, 1)
        
        return {
            'logits': logits,
            'risk_score': risk_score,
            'warning_time': warning_time,
            'attention_weights': attn_weights.squeeze(-1)
        }
    
    def predict(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        """
        Run inference and return predictions.
        
        Args:
            x: Input tensor (batch_size, sequence_length, input_dim)
            lengths: Optional sequence lengths
        
        Returns:
            Dictionary with predictions and confidence scores
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(x, lengths)
        
        probs = F.softmax(outputs['logits'], dim=1)
        predictions = torch.argmax(probs, dim=1)
        
        return {
            'predictions': predictions,
            'probabilities': probs,
            'risk_score': outputs['risk_score'],
            'warning_time': outputs['warning_time'],
            'attention_weights': outputs['attention_weights']
        }


class PolygonFeatureExtractor(nn.Module):
    """
    Extract and encode polygon features from storm segmentation.
    
    Takes raw polygon properties (centroid, area, velocity stats, etc.)
    and produces a fixed-size feature vector for temporal model input.
    """
    
    def __init__(
        self,
        raw_feature_dim: int = 30,
        hidden_dim: int = 64
    ):
        super(PolygonFeatureExtractor, self).__init__()
        
        self.feature_extractor = nn.Sequential(
            nn.Linear(raw_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Raw polygon features (batch_size, raw_feature_dim)
        
        Returns:
            Encoded features (batch_size, hidden_dim)
        """
        return self.feature_extractor(x)


def create_temporal_dataset_sample(
    loader_result: Dict[str, Any],
    raster_result: Dict[str, Any],
    polygon_features: Dict[str, Any],
    cnn_probability: float,
    sequence_length: int = 7
) -> Tuple[np.ndarray, int]:
    """
    Create a single temporal dataset sample from radar scan data.
    
    Args:
        loader_result: StandardNEXRADLoader output
        raster_result: PolarToRasterConverter output
        polygon_features: Extracted polygon properties
        cnn_probability: Tornado probability from CNN model
        sequence_length: Number of scans in sequence
    
    Returns:
        Tuple of (feature_sequence, label)
    """
    # Build feature vector for single scan
    # Features: [polygon_features, cnn_prob, image_features]
    
    # Polygon features (normalized)
    polygon_vec = np.array([
        polygon_features.get('area_pixels', 0) / 10000.0,
        polygon_features.get('centroid_x', 128) / 256.0,
        polygon_features.get('centroid_y', 128) / 256.0,
        polygon_features.get('velocity_mean', 0) / 50.0,
        polygon_features.get('velocity_std', 0) / 50.0,
        polygon_features.get('velocity_max', 0) / 50.0,
        polygon_features.get('velocity_min', 0) / 50.0,
        polygon_features.get('velocity_difference', 0) / 100.0,
        polygon_features.get('reflectivity_mean', 0) / 70.0,
        polygon_features.get('reflectivity_max', 0) / 70.0,
        float(polygon_features.get('has_rotation', False)),
        float(polygon_features.get('has_high_reflectivity', False)),
    ])
    
    # CNN probability
    cnn_vec = np.array([cnn_probability])
    
    # Combine features
    sample_features = np.concatenate([polygon_vec, cnn_vec])
    
    return sample_features, 1  # Label will be set based on event type


class TemporalDataset(torch.utils.data.Dataset):
    """
    Dataset for temporal model training.
    
    Creates sequences of scans from multi-event radar data.
    """
    
    def __init__(
        self,
        data_dir: str,
        sequence_length: int = 7,
        transform: Optional[Any] = None
    ):
        """
        Args:
            data_dir: Directory containing GeoJSON and probability files
            sequence_length: Number of scans per sequence
            transform: Optional transform to apply to features
        """
        self.data_dir = Path(data_dir)
        self.sequence_length = sequence_length
        self.transform = transform
        
        # Load all samples
        self.samples = self._load_samples()
    
    def _load_samples(self) -> List[Dict[str, Any]]:
        """Load all available samples from data directory."""
        # TODO: Implement actual sample loading from GeoJSON files
        # This is a placeholder
        return []
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            Tuple of (feature_sequence, labels, event_id)
        """
        # TODO: Implement actual sample retrieval
        # Create dummy sample for now
        seq_len = self.sequence_length
        feature_dim = 14  # polygon + cnn features
        
        features = torch.randn(seq_len, feature_dim)
        labels = torch.randint(0, 2, (seq_len,))
        event_id = torch.tensor(0)
        
        return features, labels, event_id


def train_temporal_model(
    model: TemporalRiskModel,
    train_loader: torch.utils.data.DataLoader,
    num_epochs: int = 50,
    learning_rate: float = 0.001,
    device: str = 'cuda'
) -> Dict[str, Any]:
    """
    Train temporal model on sequence data.
    
    Args:
        model: TemporalRiskModel instance
        train_loader: DataLoader for training sequences
        num_epochs: Number of training epochs
        learning_rate: Learning rate for optimizer
        device: Device to train on
    
    Returns:
        Training history and metrics
    """
    model.to(device)
    
    # Loss functions
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()
    
    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    history = {
        'loss': [],
        'ce_loss': [],
        'risk_loss': [],
        'accuracy': []
    }
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_ce_loss = 0.0
        epoch_risk_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (features, labels, event_ids) in enumerate(train_loader):
            features = features.to(device)
            labels = labels.to(device)
            
            # Get sequence lengths (handle variable length sequences)
            lengths = torch.full((features.size(0),), features.size(1), dtype=torch.long)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(features, lengths)
            
            # Compute losses
            ce_loss_val = ce_loss(outputs['logits'], labels[:, -1])  # Use last scan label
            risk_loss_val = mse_loss(outputs['risk_score'].squeeze(), labels[:, -1].float())
            
            # Combined loss
            loss = ce_loss_val + 0.5 * risk_loss_val
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            # Track metrics
            epoch_loss += loss.item()
            epoch_ce_loss += ce_loss_val.item()
            epoch_risk_loss += risk_loss_val.item()
            
            predictions = torch.argmax(outputs['logits'], dim=1)
            correct += (predictions == labels[:, -1]).sum().item()
            total += labels.size(0)
        
        # Compute averages
        avg_loss = epoch_loss / len(train_loader)
        avg_ce_loss = epoch_ce_loss / len(train_loader)
        avg_risk_loss = epoch_risk_loss / len(train_loader)
        accuracy = correct / total
        
        history['loss'].append(avg_loss)
        history['ce_loss'].append(avg_ce_loss)
        history['risk_loss'].append(avg_risk_loss)
        history['accuracy'].append(accuracy)
        
        scheduler.step(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} - "
                  f"Loss: {avg_loss:.4f}, CE: {avg_ce_loss:.4f}, "
                  f"Risk: {avg_risk_loss:.4f}, Acc: {accuracy:.4f}")
    
    return history


if __name__ == "__main__":
    # Test model
    model = TemporalRiskModel(
        input_dim=14,
        hidden_dim=128,
        num_layers=2,
        dropout=0.3
    )
    
    # Create dummy input
    batch_size = 4
    seq_len = 7
    x = torch.randn(batch_size, seq_len, 14)
    
    # Forward pass
    outputs = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Logits shape: {outputs['logits'].shape}")
    print(f"Risk score shape: {outputs['risk_score'].shape}")
    print(f"Attention weights shape: {outputs['attention_weights'].shape}")
    print("\nTemporal model initialized successfully!")
