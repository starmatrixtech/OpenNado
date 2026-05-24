"""
CNN model for tornado detection from NEXRAD raster data.

Processes 256x256 multi-channel radar feature stacks and outputs
tornado probability with attention heatmap.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class TornadoCNN(nn.Module):
    """
    Convolutional Neural Network for tornado detection.
    
    Architecture:
    - Input: (C, 256, 256) - Multi-channel radar features
    - Conv blocks with batch norm and ReLU
    - Global average pooling
    - Fully connected layers for classification
    - Optional attention heatmap output
    
    Designed for 3-4 channel input (reflectivity, velocity, velocity_abs, velocity_gradient)
    """
    
    def __init__(
        self,
        input_channels: int = 3,
        num_classes: int = 2,
        dropout_rate: float = 0.5,
        use_attention: bool = True
    ):
        """
        Initialize CNN model.
        
        Args:
            input_channels: Number of input feature channels (typically 3-4)
            num_classes: Number of output classes (2 for binary: tornado/no-tornado)
            dropout_rate: Dropout probability for regularization
            use_attention: Whether to output attention heatmap
        """
        super(TornadoCNN, self).__init__()
        
        self.use_attention = use_attention
        
        # Convolutional blocks
        self.conv_block1 = self._conv_block(input_channels, 64)
        self.conv_block2 = self._conv_block(64, 128)
        self.conv_block3 = self._conv_block(128, 256)
        self.conv_block4 = self._conv_block(256, 512)
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),  # Global average pooling
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )
        
        # Attention mechanism (optional)
        if use_attention:
            self.attention = nn.Sequential(
                nn.Conv2d(512, 128, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(128, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(64, 1, kernel_size=1),
                nn.Sigmoid()
            )
    
    def _conv_block(self, in_channels: int, out_channels: int) -> nn.Sequential:
        """Create a convolutional block with batch norm and ReLU."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            return_attention: Whether to return attention heatmap
            
        Returns:
            Dictionary with:
            - 'logits': Classification logits (B, num_classes)
            - 'attention': Attention heatmap (B, 1, H, W) if requested
        """
        # Convolutional layers
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        features = self.conv_block4(x)  # Store features for attention
        
        # Classification
        logits = self.classifier(features)
        
        output = {'logits': logits}
        
        # Attention heatmap
        if self.use_attention and return_attention:
            attention = self.attention(features)
            # Upsample to input size
            attention = F.interpolate(
                attention,
                size=x.shape[2:],
                mode='bilinear',
                align_corners=False
            )
            output['attention'] = attention
        
        return output
    
    def predict(
        self,
        x: torch.Tensor,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Make predictions with probabilities.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            return_attention: Whether to return attention heatmap
            
        Returns:
            Tuple of (probabilities, attention) where:
            - probabilities: (B, num_classes) with softmax probabilities
            - attention: (B, 1, H, W) if requested, else None
        """
        output = self.forward(x, return_attention=return_attention)
        probs = F.softmax(output['logits'], dim=1)
        
        attention = output.get('attention', None)
        
        return probs, attention


class TornadoCNNLite(nn.Module):
    """
    Lightweight CNN for faster training/inference.
    
    Reduced architecture for resource-constrained environments.
    """
    
    def __init__(
        self,
        input_channels: int = 3,
        num_classes: int = 2,
        dropout_rate: float = 0.3
    ):
        super(TornadoCNNLite, self).__init__()
        
        # Simplified conv blocks
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        return self.classifier(x)


# Example usage
if __name__ == "__main__":
    # Test model
    model = TornadoCNN(input_channels=3, num_classes=2, use_attention=True)
    
    # Create dummy input (batch of 4 samples, 3 channels, 256x256)
    x = torch.randn(4, 3, 256, 256)
    
    # Forward pass
    output = model(x, return_attention=True)
    
    print(f"Input shape: {x.shape}")
    print(f"Logits shape: {output['logits'].shape}")
    print(f"Attention shape: {output['attention'].shape}")
    
    # Test prediction
    probs, attention = model.predict(x, return_attention=True)
    print(f"\nProbabilities shape: {probs.shape}")
    print(f"Probabilities:\n{probs}")
    print(f"Attention shape: {attention.shape}")
