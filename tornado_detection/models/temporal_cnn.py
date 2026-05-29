"""
Temporal CNN-LSTM model for time-series tornado detection.

Architecture:
1. Shared CNN encoder extracts spatial features from each scan
2. LSTM processes temporal sequence of spatial features
3. Temporal attention mechanism weights important timesteps
4. Classification head outputs tornado probability

Input shape: (batch_size, seq_len, channels, 256, 256)
Output: Tornado probability (binary classification)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple


class SpatialEncoder(nn.Module):
    """Shared CNN encoder for spatial feature extraction from individual scans."""
    
    def __init__(self, input_channels: int = 3, hidden_dim: int = 256):
        super().__init__()
        
        self.input_channels = input_channels
        self.hidden_dim = hidden_dim
        
        # CNN backbone - reduce spatial dimensions more aggressively
        self.conv_layers = nn.Sequential(
            # Input: (B, C, 256, 256)
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (B, 32, 128, 128)
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (B, 64, 64, 64)
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (B, 128, 32, 32)
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (B, 256, 16, 16)
            
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (B, 256, 8, 8)
        )
        
        # Flatten to feature vector: 256 * 8 * 8 = 16384
        self.feature_dim = 256 * 8 * 8  # 16384
        
        # Project to hidden_dim
        self.projection = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )
        
        # Optional attention for spatial features
        self.spatial_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # (B, 256, 1, 1)
            nn.Flatten(start_dim=1),  # (B, 256)
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 256),
            nn.Sigmoid()  # Attention weights for channels
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, seq_len, C, H, W) or (B, C, H, W)
        
        Returns:
            Features of shape (B, seq_len, hidden_dim) or (B, hidden_dim)
        """
        is_sequential = x.dim() == 5
        
        if is_sequential:
            batch_size, seq_len, _, _, _ = x.shape
            x = x.view(-1, self.input_channels, 256, 256)  # (B*seq_len, C, H, W)
        
        # Extract spatial features
        features = self.conv_layers(x)  # (B*seq_len, 256, 8, 8)
        
        # Apply spatial attention
        attention_weights = self.spatial_attention(features)  # (B*seq_len, 256)
        features = features * attention_weights.unsqueeze(-1).unsqueeze(-1)
        
        # Flatten and project
        features = features.view(features.size(0), -1)  # (B*seq_len, 16384)
        features = self.projection(features)  # (B*seq_len, hidden_dim)
        
        if is_sequential:
            features = features.view(batch_size, seq_len, -1)  # (B, seq_len, hidden_dim)
        
        return features


class TemporalAttention(nn.Module):
    """Temporal attention mechanism to weight important timesteps."""
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softmax(dim=1)  # Attention weights over timesteps
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor of shape (B, seq_len, hidden_dim)
        
        Returns:
            - Weighted sum: (B, hidden_dim)
            - Attention weights: (B, seq_len)
        """
        attention_weights = self.attention(x)  # (B, seq_len, 1)
        attention_weights = attention_weights.squeeze(-1)  # (B, seq_len)
        
        # Weighted sum of timesteps
        weighted_sum = torch.sum(x * attention_weights.unsqueeze(-1), dim=1)
        
        return weighted_sum, attention_weights


class TemporalCNNModel(nn.Module):
    """
    Temporal CNN-LSTM model for tornado detection.
    
    Architecture:
    1. Shared CNN encoder extracts spatial features from each scan
    2. LSTM processes temporal sequence
    3. Temporal attention weights important timesteps
    4. Classification head
    """
    
    def __init__(
        self,
        num_classes: int = 2,
        input_channels: int = 3,
        hidden_dim: int = 256,
        lstm_hidden: int = 128,
        num_lstm_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.input_channels = input_channels
        self.hidden_dim = hidden_dim
        self.lstm_hidden = lstm_hidden
        self.num_lstm_layers = num_lstm_layers
        self.bidirectional = bidirectional
        
        # Spatial encoder (shared across timesteps)
        self.spatial_encoder = SpatialEncoder(
            input_channels=input_channels,
            hidden_dim=hidden_dim
        )
        
        # LSTM for temporal modeling
        lstm_input_dim = hidden_dim
        lstm_output_dim = lstm_hidden if not bidirectional else lstm_hidden * 2
        
        self.lstm = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=lstm_hidden,
            num_layers=num_lstm_layers,
            batch_first=True,
            dropout=dropout if num_lstm_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Temporal attention
        attention_input_dim = lstm_output_dim
        self.temporal_attention = TemporalAttention(hidden_dim=attention_input_dim)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(attention_input_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LSTM):
                for name, param in self.lstm.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param.data)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param.data)
                    elif 'bias' in name:
                        nn.init.constant_(param.data, 0)
    
    def forward(
        self,
        x: torch.Tensor,
        seq_lengths: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, channels, 256, 256)
            seq_lengths: Optional tensor of sequence lengths for packing (not used in this implementation)
        
        Returns:
            Dictionary with:
            - 'logits': Classification logits (B, num_classes)
            - 'probs': Probabilities after softmax (B, num_classes)
            - 'attention_weights': Temporal attention weights (B, seq_len)
            - 'features': Intermediate features for debugging
        """
        batch_size, seq_len, _, _, _ = x.shape
        
        # Step 1: Extract spatial features from all timesteps
        spatial_features = self.spatial_encoder(x)  # (B, seq_len, hidden_dim)
        
        # Step 2: Process temporal sequence with LSTM
        lstm_out, (h_n, c_n) = self.lstm(spatial_features)
        # lstm_out: (B, seq_len, lstm_output_dim)
        
        # Step 3: Apply temporal attention
        attended, attention_weights = self.temporal_attention(lstm_out)
        # attended: (B, lstm_output_dim)
        # attention_weights: (B, seq_len)
        
        # Step 4: Classification
        logits = self.classifier(attended)  # (B, num_classes)
        probs = F.softmax(logits, dim=1)
        
        return {
            'logits': logits,
            'probs': probs,
            'attention_weights': attention_weights,
            'features': spatial_features,
            'lstm_output': lstm_out
        }
    
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convenience method for inference.
        
        Returns:
            - predictions: Class predictions (B,)
            - confidence: Confidence scores (B,)
        """
        with torch.no_grad():
            output = self.forward(x)
            probs = output['probs']
            predictions = torch.argmax(probs, dim=1)
            confidence = torch.max(probs, dim=1).values
        
        return predictions, confidence


class TemporalCNNModelSingleScan(nn.Module):
    """
    Wrapper to use temporal model for single-scan inference.
    Allows comparing temporal vs single-scan models with same architecture.
    """
    
    def __init__(self, temporal_model: TemporalCNNModel):
        super().__init__()
        self.temporal_model = temporal_model
    
    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        """
        Args:
            x: Single scan tensor of shape (B, C, H, W)
        
        Returns:
            Same as TemporalCNNModel.forward but with seq_len=1
        """
        # Add sequence dimension
        if x.dim() == 4:
            x = x.unsqueeze(1)  # (B, 1, C, H, W)
        
        return self.temporal_model(x)


def create_temporal_model(
    checkpoint_path: Optional[str] = None,
    num_classes: int = 2,
    input_channels: int = 3
) -> TemporalCNNModel:
    """
    Create and optionally load a temporal CNN model.
    
    Args:
        checkpoint_path: Path to checkpoint file (optional)
        num_classes: Number of output classes
        input_channels: Number of input channels
    
    Returns:
        Initialized TemporalCNNModel
    """
    model = TemporalCNNModel(
        num_classes=num_classes,
        input_channels=input_channels
    )
    
    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model_state = checkpoint.get('model_state_dict', checkpoint)
        model.load_state_dict(model_state)
        print(f"Loaded model from {checkpoint_path}")
    
    return model


# Utility functions
def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model: TemporalCNNModel) -> str:
    """Generate model summary string."""
    total_params = count_parameters(model)
    spatial_params = count_parameters(model.spatial_encoder)
    lstm_params = count_parameters(model.lstm)
    attention_params = count_parameters(model.temporal_attention)
    classifier_params = count_parameters(model.classifier)
    
    summary = f"""
Temporal CNN-LSTM Model Summary
================================
Total parameters: {total_params:,}

Components:
- Spatial Encoder: {spatial_params:,} parameters
- LSTM: {lstm_params:,} parameters
- Temporal Attention: {attention_params:,} parameters
- Classifier: {classifier_params:,} parameters

Architecture:
- Input: (batch, seq_len, {model.input_channels}, 256, 256)
- Spatial features: (batch, seq_len, {model.hidden_dim})
- LSTM output: (batch, seq_len, {model.lstm_hidden * (2 if model.bidirectional else 1)})
- Output: (batch, {model.num_classes})
"""
    return summary
