"""
Bidirectional LSTM Tornado Classifier

This module implements a temporal deep learning model for tornado classification
using sequences of storm polygon features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple


class BidirectionalLSTMTornadoClassifier(nn.Module):
    """
    Bidirectional LSTM for temporal tornado classification.
    
    Architecture:
        Input: (batch_size, seq_len, input_dim)
        ↓
        Bidirectional LSTM (2 layers, hidden_size=64)
        ↓
        Concatenation: (batch_size, 2 * hidden_size * 2) = (batch, 256)
        ↓
        Dropout + FC1 (256 → 64) + ReLU + Dropout
        ↓
        FC2 (64 → 1)
        ↓
        Sigmoid → probability [0, 1]
    
    Args:
        input_dim: Dimension of input features (default: 17)
        hidden_size: Hidden size for LSTM (default: 64)
        num_layers: Number of LSTM layers (default: 2)
        dropout: Dropout probability (default: 0.3)
        bidirectional: Use bidirectional LSTM (default: True)
    
    Example:
        model = BidirectionalLSTMTornadoClassifier(input_dim=17)
        x = torch.randn(32, 6, 17)  # batch=32, seq=6, features=17
        output = model(x)  # shape: (32, 1)
        prob = torch.sigmoid(output)
    """
    
    def __init__(
        self,
        input_dim: int = 17,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.dropout_prob = dropout
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional
        )
        
        # Calculate output dimension after LSTM
        lstm_output_dim = hidden_size * 2 if bidirectional else hidden_size
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_output_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize LSTM and linear layer weights."""
        for name, param in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'bias' in name:
                nn.init.constant_(param.data, 0.0)
        
        for layer in self.classifier:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight.data)
                nn.init.constant_(layer.bias.data, 0.0)
    
    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            hidden: Optional hidden state for hidden state tracking
        
        Returns:
            dict: {
                'logits': (batch_size, 1) raw logits,
                'prob': (batch_size, 1) sigmoid probability,
                'hidden': (batch_size, 2*hidden_size) final hidden state
            }
        """
        # LSTM forward
        lstm_out, hidden = self.lstm(x, hidden)
        # Shape: (batch_size, seq_len, 2*hidden_size)
        
        # Use last time step
        last_hidden = lstm_out[:, -1, :]  # (batch_size, 2*hidden_size)
        
        # Classification
        logits = self.classifier(last_hidden)  # (batch_size, 1)
        prob = torch.sigmoid(logits)  # (batch_size, 1)
        
        return {
            'logits': logits,
            'prob': prob,
            'hidden': last_hidden
        }
    
    def get_sequence_embeddings(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:
        """
        Get sequence embeddings (latent representations).
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
        
        Returns:
            torch.Tensor: (batch_size, 2*hidden_size) sequence embeddings
        """
        lstm_out, _ = self.lstm(x)
        return lstm_out[:, -1, :]  # Last time step


class TemporalConvNetClassifier(nn.Module):
    """
    Temporal Convolutional Network (TCN) for tornado classification.
    
    Alternative architecture using 1D convolutions instead of LSTM.
    Useful for comparison and potentially faster training.
    
    Args:
        input_dim: Dimension of input features
        num_filters: Number of convolution filters
        kernel_size: Convolution kernel size
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        input_dim: int = 17,
        num_filters: int = 64,
        kernel_size: int = 3,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.input_dim = input_dim
        
        # Temporal convolutions
        self.conv1 = nn.Conv1d(
            in_channels=input_dim,
            out_channels=num_filters,
            kernel_size=kernel_size,
            padding=kernel_size // 2
        )
        
        self.conv2 = nn.Conv1d(
            in_channels=num_filters,
            out_channels=num_filters * 2,
            kernel_size=kernel_size,
            padding=kernel_size // 2
        )
        
        self.conv3 = nn.Conv1d(
            in_channels=num_filters * 2,
            out_channels=num_filters * 4,
            kernel_size=kernel_size,
            padding=kernel_size // 2
        )
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_filters * 4, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
        
        Returns:
            dict: {
                'logits': (batch_size, 1) raw logits,
                'prob': (batch_size, 1) sigmoid probability
            }
        """
        # Transpose to (batch, input_dim, seq_len) for Conv1d
        x = x.permute(0, 2, 1)
        
        # Temporal convolutions
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        
        # Global average pooling
        x = self.global_pool(x)  # (batch, num_filters*4, 1)
        x = x.squeeze(-1)  # (batch, num_filters*4)
        
        # Classification
        logits = self.classifier(x)
        prob = torch.sigmoid(logits)
        
        return {
            'logits': logits,
            'prob': prob
        }


class TransformerTornadoClassifier(nn.Module):
    """
    Transformer-based classifier for temporal tornado classification.
    
    Uses self-attention to capture temporal dependencies in storm sequences.
    
    Args:
        input_dim: Dimension of input features
        d_model: Model dimension (default: 64)
        nhead: Number of attention heads (default: 8)
        num_layers: Number of transformer layers (default: 2)
        dropout: Dropout probability (default: 0.3)
    """
    
    def __init__(
        self,
        input_dim: int = 17,
        d_model: int = 64,
        nhead: int = 8,
        num_layers: int = 2,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.pos_encoder = nn.Parameter(torch.randn(1, 100, d_model) * 0.02)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        nn.init.xavier_uniform_(self.input_projection.weight)
        nn.init.constant_(self.input_projection.bias, 0.0)
        
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
        
        Returns:
            dict: {
                'logits': (batch_size, 1) raw logits,
                'prob': (batch_size, 1) sigmoid probability
            }
        """
        batch_size, seq_len, _ = x.shape
        
        # Input projection
        x = self.input_projection(x)  # (batch, seq, d_model)
        
        # Add positional encoding
        x = x + self.pos_encoder[:, :seq_len, :]
        
        # Transformer encoder
        x = self.transformer_encoder(x)  # (batch, seq, d_model)
        
        # Use [CLS] token (first position) for classification
        cls_token = x[:, 0, :]  # (batch, d_model)
        
        # Classification
        logits = self.classifier(cls_token)
        prob = torch.sigmoid(logits)
        
        return {
            'logits': logits,
            'prob': prob
        }


def create_model(
    model_type: str = 'lstm',
    input_dim: int = 17,
    **kwargs
) -> nn.Module:
    """
    Factory function to create models.
    
    Args:
        model_type: Type of model ('lstm', 'tcn', 'transformer')
        input_dim: Input feature dimension
        **kwargs: Additional model-specific arguments
    
    Returns:
        nn.Module: Model instance
    """
    if model_type == 'lstm':
        return BidirectionalLSTMTornadoClassifier(input_dim=input_dim, **kwargs)
    elif model_type == 'tcn':
        return TemporalConvNetClassifier(input_dim=input_dim, **kwargs)
    elif model_type == 'transformer':
        return TransformerTornadoClassifier(input_dim=input_dim, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # Test model
    print("Testing BidirectionalLSTMTornadoClassifier...")
    
    model = BidirectionalLSTMTornadoClassifier(
        input_dim=17,
        hidden_size=64,
        num_layers=2,
        dropout=0.3
    )
    
    # Test forward pass
    x = torch.randn(32, 6, 17)  # batch=32, seq=6, features=17
    output = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output logits shape: {output['logits'].shape}")
    print(f"Output prob shape: {output['prob'].shape}")
    print(f"Sample prediction: {output['prob'][0, :].item():.4f}")
    
    # Test model parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    print("\n✓ Model test passed!")
