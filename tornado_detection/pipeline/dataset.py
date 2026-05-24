"""
PyTorch dataset for NEXRAD tornado detection.

Loads rasterized NEXRAD data and provides batched training samples
with optional augmentation.
"""

import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Optional, Tuple, Callable
import json

from tornado_detection.pipeline.standard_loader import StandardNEXRADLoader, load_and_analyze
from tornado_detection.pipeline.raster_converter import PolarToRasterConverter
from tornado_detection.pipeline.augmentation import RadarDataAugmentor


class NexradTornadoDataset(Dataset):
    """
    PyTorch Dataset for NEXRAD tornado detection.
    
    Loads rasterized NEXRAD data from event directories and provides
    multi-channel feature stacks with optional augmentation.
    
    Expected directory structure:
    data/nexrad/events/
        KTLX_20130520/
            KTLX20130520_195527_V06
        KTLX_20130531/
            KTLX20130531_230048_V06
        ...
    """
    
    def __init__(
        self,
        data_dir: str,
        features: List[str] = ['reflectivity', 'velocity', 'velocity_abs'],
        target_size: int = 256,
        augment: bool = False,
        label_file: Optional[str] = None
    ):
        """
        Initialize dataset.
        
        Args:
            data_dir: Path to directory containing event subdirectories
            features: List of features to extract
            target_size: Size of output raster (H=W=target_size)
            augment: Whether to apply data augmentation
            label_file: Path to JSON file with event labels
                       Format: {"path/to/event": "tornado"|"non-tornado"}
        """
        self.data_dir = data_dir
        self.features = features
        self.target_size = target_size
        self.augment = augment
        
        # Initialize loader and converter
        self.loader = StandardNEXRADLoader()
        self.converter = PolarToRasterConverter(grid_size=target_size)
        
        # Initialize augmentor if needed
        if augment:
            self.augmentor = RadarDataAugmentor()
        else:
            self.augmentor = None
        
        # Load labels if provided
        self.labels = {}
        if label_file and os.path.exists(label_file):
            with open(label_file, 'r') as f:
                self.labels = json.load(f)
        
        # Discover all radar files
        self.samples = self._discover_samples()
    
    def _discover_samples(self) -> List[Dict]:
        """
        Discover all radar files in data directory.
        
        Returns:
            List of sample dictionaries with paths and metadata
        """
        samples = []
        
        # Find all .V06 files (uncompressed)
        v06_files = glob.glob(os.path.join(self.data_dir, "*", "*.V06"))
        
        # Find all decompressed files (no extension)
        all_dirs = glob.glob(os.path.join(self.data_dir, "*"))
        for dir_path in all_dirs:
            if os.path.isdir(dir_path):
                for filename in os.listdir(dir_path):
                    filepath = os.path.join(dir_path, filename)
                    if os.path.isfile(filepath) and not filename.endswith('.V06') and not filename.endswith('.gz'):
                        if filename.startswith('K'):  # Radar file naming convention
                            v06_files.append(filepath)
        
        # Remove duplicates
        v06_files = list(set(v06_files))
        
        for filepath in v06_files:
            # Extract label from labels dict or default to None
            sample_label = self.labels.get(filepath, None)
            
            samples.append({
                'path': filepath,
                'label': sample_label
            })
        
        print(f"Discovered {len(samples)} radar samples")
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Load and process a single sample.
        
        Args:
            idx: Sample index
            
        Returns:
            Dictionary with 'tensor' (features) and 'label' (optional)
        """
        sample_info = self.samples[idx]
        filepath = sample_info['path']
        
        # Load radar data using StandardNEXRADLoader
        result = load_and_analyze(filepath)
        
        # Convert to raster
        feature_stack = self.converter.create_feature_stack(
            loader_result=result,
            features=self.features
        )
        
        # Convert numpy array to PyTorch tensor
        import torch
        tensor = torch.from_numpy(feature_stack).float()
        
        # Replace NaN values with 0 (radar data often has missing values)
        tensor = torch.nan_to_num(tensor, nan=0.0, posinf=100.0, neginf=-100.0)
        
        # Apply augmentation if enabled
        if self.augmentor is not None:
            tensor = self.augmentor(tensor)
        
        # Prepare output
        # Convert string label to numeric (0 or 1)
        label = sample_info['label']
        if label == 'tornado':
            label = 1
        elif label == 'non-tornado':
            label = 0
        else:
            label = None  # Keep None for unlabeled samples
        
        sample = {
            'tensor': tensor,
            'label': label,
            'path': filepath,
            'couplet': result.get('couplet_analysis', {})  # Include couplet analysis
        }
        
        return sample
    
    def get_class_distribution(self) -> Dict[str, int]:
        """
        Get distribution of class labels.
        
        Returns:
            Dictionary with label counts
        """
        distribution = {'tornado': 0, 'non-tornado': 0, 'unknown': 0}
        
        for sample in self.samples:
            label = sample['label']
            if label == 'tornado':
                distribution['tornado'] += 1
            elif label == 'non-tornado':
                distribution['non-tornado'] += 1
            else:
                distribution['unknown'] += 1
        
        return distribution


def collate_fn(batch: List[Dict]) -> Dict:
    """
    Custom collate function for DataLoader.
    
    Stacks tensors and preserves metadata.
    """
    tensors = torch.stack([sample['tensor'] for sample in batch])
    
    # Extract labels (may be None)
    labels = [sample['label'] for sample in batch]
    
    # Extract paths
    paths = [sample['path'] for sample in batch]
    
    # Extract couplet info
    couplets = [sample['couplet'] for sample in batch]
    
    return {
        'tensor': tensors,
        'label': labels,
        'path': paths,
        'couplet': couplets
    }


# Example usage
if __name__ == "__main__":
    # Create dataset
    dataset = NexradTornadoDataset(
        data_dir="data/nexrad/events",
        features=['reflectivity', 'velocity', 'velocity_abs'],
        target_size=256,
        augment=True
    )
    
    # Get sample
    sample = dataset[0]
    
    print(f"Sample tensor shape: {sample['tensor'].shape}")
    print(f"Sample label: {sample['label']}")
    print(f"Sample path: {sample['path']}")
    print(f"Couplet detected: {sample['couplet']['detected']}")
    
    # Test with DataLoader
    from torch.utils.data import DataLoader
    
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=collate_fn
    )
    
    for batch in loader:
        print(f"\nBatch:")
        print(f"  Tensor shape: {batch['tensor'].shape}")
        print(f"  Labels: {batch['label']}")
        break
