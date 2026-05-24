"""
Data augmentation utilities for NEXRAD tornado detection dataset.

Provides rotation, noise injection, scaling, and other transformations
to expand training samples from limited radar events.
"""

import numpy as np
import torch
from typing import List, Tuple, Optional
from scipy import ndimage


class RadarDataAugmentor:
    """
    Augmentation pipeline for NEXRAD raster data.
    
    Transforms:
    - Random rotation (preserving radar geometry)
    - Gaussian noise injection (simulating radar noise)
    - Random scaling (range gate variation)
    - Brightness/contrast adjustments (reflectivity calibration variance)
    - Random masking (simulating data gaps)
    """
    
    def __init__(
        self,
        rotation_range: Tuple[float, float] = (-15, 15),
        noise_std: float = 0.01,
        scale_range: Tuple[float, float] = (0.9, 1.1),
        brightness_range: Tuple[float, float] = (0.9, 1.1),
        mask_probability: float = 0.1,
        mask_size: int = 32
    ):
        """
        Initialize augmentor with transformation parameters.
        
        Args:
            rotation_range: Min/max rotation angles in degrees
            noise_std: Standard deviation for Gaussian noise
            scale_range: Min/max scaling factors
            brightness_range: Min/max brightness multipliers
            mask_probability: Probability of applying random mask
            mask_size: Size of random mask in pixels
        """
        self.rotation_range = rotation_range
        self.noise_std = noise_std
        self.scale_range = scale_range
        self.brightness_range = brightness_range
        self.mask_probability = mask_probability
        self.mask_size = mask_size
    
    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        """
        Apply random augmentations to a sample.
        
        Args:
            sample: Input tensor of shape (C, H, W)
            
        Returns:
            Augmented tensor of shape (C, H, W)
        """
        augmented = sample.clone()
        
        # Apply rotation
        augmented = self._rotate(augmented)
        
        # Apply scaling
        augmented = self._scale(augmented)
        
        # Apply brightness adjustment
        augmented = self._adjust_brightness(augmented)
        
        # Apply noise
        augmented = self._add_noise(augmented)
        
        # Apply random masking
        augmented = self._apply_mask(augmented)
        
        return augmented
    
    def _rotate(self, tensor: torch.Tensor) -> torch.Tensor:
        """Apply random rotation."""
        if self.rotation_range[0] == self.rotation_range[1] == 0:
            return tensor
        
        angle = np.random.uniform(*self.rotation_range)
        
        # Apply rotation to each channel
        rotated = []
        for channel in tensor:
            # Use scipy for rotation (preserves numpy arrays)
            rotated_channel = ndimage.rotate(
                channel.numpy(), 
                angle, 
                reshape=False, 
                mode='constant', 
                cval=0.0
            )
            rotated.append(torch.from_numpy(rotated_channel))
        
        return torch.stack(rotated)
    
    def _scale(self, tensor: torch.Tensor) -> torch.Tensor:
        """Apply random scaling."""
        if self.scale_range[0] == self.scale_range[1] == 1.0:
            return tensor
        
        scale_factor = np.random.uniform(*self.scale_range)
        
        # Resize tensor
        import torch.nn.functional as F
        scaled = F.interpolate(
            tensor.unsqueeze(0),  # Add batch dimension
            scale_factor=scale_factor,
            mode='bilinear',
            align_corners=False
        ).squeeze(0)
        
        # Pad or crop to original size
        if scaled.shape[1] < tensor.shape[1]:
            # Pad
            pad_size = (tensor.shape[1] - scaled.shape[1]) // 2
            scaled = F.pad(scaled, (pad_size, pad_size, pad_size, pad_size))
        elif scaled.shape[1] > tensor.shape[1]:
            # Crop
            diff = scaled.shape[1] - tensor.shape[1]
            start = diff // 2
            scaled = scaled[:, start:start+tensor.shape[1], start:start+tensor.shape[1]]
        
        return scaled
    
    def _adjust_brightness(self, tensor: torch.Tensor) -> torch.Tensor:
        """Apply random brightness adjustment."""
        if self.brightness_range[0] == self.brightness_range[1] == 1.0:
            return tensor
        
        factor = np.random.uniform(*self.brightness_range)
        return tensor * factor
    
    def _add_noise(self, tensor: torch.Tensor) -> torch.Tensor:
        """Add Gaussian noise."""
        if self.noise_std == 0:
            return tensor
        
        noise = torch.randn_like(tensor) * self.noise_std
        return tensor + noise
    
    def _apply_mask(self, tensor: torch.Tensor) -> torch.Tensor:
        """Apply random masking to simulate data gaps."""
        if np.random.random() > self.mask_probability:
            return tensor
        
        # Create random mask
        mask = torch.ones_like(tensor)
        h, w = tensor.shape[1:]
        
        # Random position
        y = np.random.randint(0, h - self.mask_size)
        x = np.random.randint(0, w - self.mask_size)
        
        # Zero out region
        mask[:, y:y+self.mask_size, x:x+self.mask_size] = 0
        
        return tensor * mask


class BatchAugmentor:
    """
    Apply augmentation to batches of samples.
    """
    
    def __init__(self, augmentor: RadarDataAugmentor):
        self.augmentor = augmentor
    
    def __call__(self, batch: torch.Tensor) -> torch.Tensor:
        """
        Apply augmentation to a batch of samples.
        
        Args:
            batch: Tensor of shape (B, C, H, W)
            
        Returns:
            Augmented batch of shape (B, C, H, W)
        """
        augmented_batch = []
        for sample in batch:
            augmented_batch.append(self.augmentor(sample))
        
        return torch.stack(augmented_batch)


# Example usage
if __name__ == "__main__":
    # Test augmentation pipeline
    augmentor = RadarDataAugmentor(
        rotation_range=(-10, 10),
        noise_std=0.01,
        scale_range=(0.95, 1.05)
    )
    
    # Create dummy sample (3 channels, 256x256)
    sample = torch.randn(3, 256, 256)
    
    # Apply augmentation
    augmented = augmentor(sample)
    
    print(f"Original shape: {sample.shape}")
    print(f"Augmented shape: {augmented.shape}")
    print(f"Original range: [{sample.min():.3f}, {sample.max():.3f}]")
    print(f"Augmented range: [{augmented.min():.3f}, {augmented.max():.3f}]")
