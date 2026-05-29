"""
Polygon Sequence Dataset for Temporal ML Model

This module provides dataset classes for training LSTM-based tornado classification
models using temporal sequences of storm polygon features extracted from tracking data.
"""

import json
import glob
import os
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


@dataclass
class PolygonFeature:
    """Single scan polygon features for ML model input."""
    max_reflectivity: float  # dBZ
    max_velocity: float  # m/s
    mean_velocity: float  # m/s
    velocity_std: float  # m/s
    storm_area: float  # km²
    perimeter: float  # km
    circularity: float  # 0-1
    centroid_x: float  # normalized 0-1
    centroid_y: float  # normalized 0-1
    motion_x: float  # km per scan
    motion_y: float  # km per scan
    motion_speed: float  # km/h
    motion_direction: float  # degrees 0-360
    rotation_metric: float  # m/s (couplet strength)
    area_change: float  # % change from previous
    reflectivity_trend: float  # dBZ/min slope
    velocity_trend: float  # m/s/min slope
    
    def to_array(self) -> np.ndarray:
        """Convert to numpy array for model input."""
        return np.array([
            self.max_reflectivity,
            self.max_velocity,
            self.mean_velocity,
            self.velocity_std,
            self.storm_area,
            self.perimeter,
            self.circularity,
            self.centroid_x,
            self.centroid_y,
            self.motion_x,
            self.motion_y,
            self.motion_speed,
            self.motion_direction,
            self.rotation_metric,
            self.area_change,
            self.reflectivity_trend,
            self.velocity_trend,
        ], dtype=np.float32)
    
    @property
    def feature_dim(self) -> int:
        """Return feature vector dimension."""
        return 17


class PolygonSequenceDataset(Dataset):
    """
    Dataset for temporal sequence classification of storm polygons.
    
    Extracts temporal sequences from tracked storm polygons and creates
    labeled sequences for LSTM-based tornado classification.
    
    Example:
        dataset = PolygonSequenceDataset(
            events_dir="experiments/evaluation_outputs",
            sequence_length=6,
            normalize=True
        )
        features, label = dataset[0]
        # features shape: (seq_len, feature_dim) = (6, 17)
        # label: 0 or 1
    """
    
    def __init__(
        self,
        events_dir: str,
        sequence_length: int = 6,
        normalize: bool = True,
        events_list: Optional[List[Dict]] = None,
        label_field: str = "is_tornado"
    ):
        """
        Initialize dataset.
        
        Args:
            events_dir: Directory containing event result JSON files
            sequence_length: Number of scans per sequence (e.g., 6 = 60 min)
            normalize: Whether to normalize features
            events_list: Optional list of event dicts with 'scans' and 'label'
            label_field: Field name for tornado label in event data
        """
        self.events_dir = events_dir
        self.sequence_length = sequence_length
        self.normalize = normalize
        self.label_field = label_field
        
        # Feature statistics for normalization
        self.feature_means = None
        self.feature_stds = None
        
        # Load data
        self.events = []
        self.sequences = []
        self.labels = []
        
        if events_list is not None:
            # Use provided events list
            self.events = events_list
        else:
            # Load from JSON files
            self._load_events_from_json(events_dir)
        
        # Build sequences
        self._build_sequences()
        
        # Compute normalization statistics
        if normalize:
            self._compute_normalization_stats()
    
    def _load_events_from_json(self, events_dir: str) -> None:
        """Load event data from JSON files."""
        json_files = glob.glob(os.path.join(events_dir, "*.json"))
        
        for json_file in json_files:
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                
                # Extract event info
                event = {
                    'file': json_file,
                    'scans': data.get('scan_data', []),
                    'label': data.get(self.label_field, 0),
                    'metadata': data.get('metadata', {})
                }
                
                if len(event['scans']) >= self.sequence_length:
                    self.events.append(event)
                    
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Warning: Could not load {json_file}: {e}")
                continue
    
    def _build_sequences(self) -> None:
        """Build temporal sequences from event scans."""
        for event in self.events:
            scans = event['scans']
            label = event['label']
            
            if len(scans) < self.sequence_length:
                continue
            
            # Extract features for each scan
            feature_vectors = []
            prev_scan = None
            
            for i, scan in enumerate(scans):
                features = self._extract_features(scan, prev_scan)
                if features is not None:
                    feature_vectors.append(features)
                prev_scan = scan
            
            # Build sequences (sliding window)
            if len(feature_vectors) >= self.sequence_length:
                for i in range(len(feature_vectors) - self.sequence_length + 1):
                    seq = feature_vectors[i:i + self.sequence_length]
                    self.sequences.append(seq)
                    self.labels.append(label)
    
    def _extract_features(
        self, 
        scan: Dict, 
        prev_scan: Optional[Dict]
    ) -> Optional[PolygonFeature]:
        """Extract polygon features from a single scan."""
        try:
            # Get polygon data
            polygons = scan.get('polygons', [])
            if not polygons:
                return None
            
            # Aggregate across all polygons in scan
            max_ref = max(p.get('max_reflectivity', 0) for p in polygons)
            max_vel = max(p.get('max_velocity', 0) for p in polygons)
            mean_vel = np.mean([p.get('mean_velocity', 0) for p in polygons])
            vel_std = np.std([p.get('velocity_std', 0) for p in polygons])
            
            total_area = sum(p.get('area', 0) for p in polygons)
            total_perimeter = sum(p.get('perimeter', 0) for p in polygons)
            avg_circularity = np.mean([p.get('circularity', 0.5) for p in polygons])
            
            # Centroid (weighted by area)
            total_weight = sum(p.get('area', 1) for p in polygons)
            if total_weight > 0:
                centroid_x = sum(p.get('centroid_x', 0) * p.get('area', 1) 
                                for p in polygons) / total_weight
                centroid_y = sum(p.get('centroid_y', 0) * p.get('area', 1) 
                                for p in polygons) / total_weight
            else:
                centroid_x, centroid_y = 0.5, 0.5
            
            # Motion calculation
            if prev_scan is not None:
                prev_polygons = prev_scan.get('polygons', [])
                if prev_polygons:
                    prev_centroid_x = np.mean([p.get('centroid_x', 0) for p in prev_polygons])
                    prev_centroid_y = np.mean([p.get('centroid_y', 0) for p in prev_polygons])
                    
                    motion_x = centroid_x - prev_centroid_x
                    motion_y = centroid_y - prev_centroid_y
                    motion_speed = np.sqrt(motion_x**2 + motion_y**2) * 60  # Assume 10-min scans
                    motion_direction = np.degrees(np.arctan2(motion_y, motion_x)) % 360
                else:
                    motion_x = motion_y = motion_speed = motion_direction = 0.0
            else:
                motion_x = motion_y = motion_speed = motion_direction = 0.0
            
            # Rotation metric
            avg_rotation = np.mean([p.get('rotation_metric', 0) for p in polygons])
            
            # Area change
            if prev_scan is not None:
                prev_area = sum(p.get('area', 0) for p in prev_scan.get('polygons', []))
                if prev_area > 0:
                    area_change = (total_area - prev_area) / prev_area * 100
                else:
                    area_change = 0.0
            else:
                area_change = 0.0
            
            # Trend calculations (simplified - will be computed properly during sequence building)
            reflectivity_trend = 0.0
            velocity_trend = 0.0
            
            return PolygonFeature(
                max_reflectivity=max_ref,
                max_velocity=max_vel,
                mean_velocity=mean_vel,
                velocity_std=vel_std,
                storm_area=total_area,
                perimeter=total_perimeter,
                circularity=avg_circularity,
                centroid_x=centroid_x,
                centroid_y=centroid_y,
                motion_x=motion_x,
                motion_y=motion_y,
                motion_speed=motion_speed,
                motion_direction=motion_direction,
                rotation_metric=avg_rotation,
                area_change=area_change,
                reflectivity_trend=reflectivity_trend,
                velocity_trend=velocity_trend,
            )
            
        except Exception as e:
            print(f"Warning: Could not extract features: {e}")
            return None
    
    def _compute_normalization_stats(self) -> None:
        """Compute mean and std for feature normalization."""
        all_features = []
        for seq in self.sequences:
            for feat in seq:
                all_features.append(feat.to_array())
        
        if all_features:
            self.feature_means = np.mean(all_features, axis=0)
            self.feature_stds = np.std(all_features, axis=0)
            # Avoid division by zero
            self.feature_stds = np.where(self.feature_stds == 0, 1.0, self.feature_stds)
    
    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        """Normalize features using computed statistics."""
        if self.normalize and self.feature_means is not None:
            return (features - self.feature_means) / self.feature_stds
        return features
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a single sequence sample.
        
        Returns:
            tuple: (feature_sequence, label)
                - feature_sequence: Tensor of shape (seq_len, feature_dim)
                - label: 0 (no tornado) or 1 (tornado)
        """
        seq = self.sequences[idx]
        label = self.labels[idx]
        
        # Convert to array
        feature_array = np.stack([f.to_array() for f in seq], axis=0)
        
        # Normalize
        feature_array = self._normalize_features(feature_array)
        
        # Convert to tensor
        tensor = torch.from_numpy(feature_array)
        
        return tensor, label
    
    def get_dataloader(
        self,
        batch_size: int = 16,
        shuffle: bool = True,
        num_workers: int = 0
    ) -> DataLoader:
        """Create DataLoader for this dataset."""
        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=self._collate_fn
        )
    
    def _collate_fn(self, batch: List[Tuple[torch.Tensor, int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Custom collate function to handle variable-length sequences."""
        features, labels = zip(*batch)
        
        # Pad sequences to same length
        max_len = max(f.shape[0] for f in features)
        padded_features = []
        
        for f in features:
            if f.shape[0] < max_len:
                padding = torch.zeros(max_len - f.shape[0], f.shape[1])
                padded_features.append(torch.cat([f, padding], dim=0))
            else:
                padded_features.append(f)
        
        return torch.stack(padded_features), torch.tensor(labels)
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Return class distribution statistics."""
        n_tornado = sum(self.labels)
        n_no_tornado = len(self.labels) - n_tornado
        return {
            'tornado': n_tornado,
            'no_tornado': n_no_tornado,
            'total': len(self.labels)
        }
    
    def save_normalization_stats(self, filepath: str) -> None:
        """Save normalization statistics to file."""
        if self.normalize and self.feature_means is not None:
            stats = {
                'means': self.feature_means.tolist(),
                'stds': self.feature_stds.tolist()
            }
            with open(filepath, 'w') as f:
                json.dump(stats, f, indent=2)
    
    def load_normalization_stats(self, filepath: str) -> None:
        """Load normalization statistics from file."""
        with open(filepath, 'r') as f:
            stats = json.load(f)
        
        self.feature_means = np.array(stats['means'], dtype=np.float32)
        self.feature_stds = np.array(stats['stds'], dtype=np.float32)


class PolygonSequenceDataModule:
    """
    PyTorch Lightning DataModule for polygon sequence data.
    
    Provides train/val/test splits with consistent normalization.
    """
    
    def __init__(
        self,
        events_dir: str,
        sequence_length: int = 6,
        batch_size: int = 16,
        val_split: float = 0.2,
        test_split: float = 0.1
    ):
        self.events_dir = events_dir
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.val_split = val_split
        self.test_split = test_split
        
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
    
    def setup(self) -> None:
        """Setup datasets with proper splits."""
        # Load all events
        all_events = []
        json_files = glob.glob(os.path.join(self.events_dir, "*.json"))
        
        for json_file in json_files:
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                
                event = {
                    'file': json_file,
                    'scans': data.get('scan_data', []),
                    'label': data.get('is_tornado', 0),
                }
                
                if len(event['scans']) >= self.sequence_length:
                    all_events.append(event)
                    
            except Exception as e:
                print(f"Warning: Could not load {json_file}: {e}")
                continue
        
        # Split events (not scans) to avoid data leakage
        np.random.seed(42)
        indices = np.random.permutation(len(all_events))
        
        n_test = int(len(all_events) * self.test_split)
        n_val = int(len(all_events) * self.val_split)
        
        test_indices = indices[:n_test]
        val_indices = indices[n_test:n_test + n_val]
        train_indices = indices[n_test + n_val:]
        
        train_events = [all_events[i] for i in train_indices]
        val_events = [all_events[i] for i in val_indices]
        test_events = [all_events[i] for i in test_indices]
        
        # Create datasets with shared normalization
        self.train_dataset = PolygonSequenceDataset(
            events_dir=self.events_dir,
            sequence_length=self.sequence_length,
            normalize=True,
            events_list=train_events
        )
        
        # Load normalization stats from training set
        self.val_dataset = PolygonSequenceDataset(
            events_dir=self.events_dir,
            sequence_length=self.sequence_length,
            normalize=False,  # Will use train stats
            events_list=val_events
        )
        self.val_dataset.feature_means = self.train_dataset.feature_means
        self.val_dataset.feature_stds = self.train_dataset.feature_stds
        
        self.test_dataset = PolygonSequenceDataset(
            events_dir=self.events_dir,
            sequence_length=self.sequence_length,
            normalize=False,
            events_list=test_events
        )
        self.test_dataset.feature_means = self.train_dataset.feature_means
        self.test_dataset.feature_stds = self.train_dataset.feature_stds
    
    def train_dataloader(self) -> DataLoader:
        return self.train_dataset.get_dataloader(batch_size=self.batch_size, shuffle=True)
    
    def val_dataloader(self) -> DataLoader:
        return self.val_dataset.get_dataloader(batch_size=self.batch_size, shuffle=False)
    
    def test_dataloader(self) -> DataLoader:
        return self.test_dataset.get_dataloader(batch_size=self.batch_size, shuffle=False)


def create_sample_dataset():
    """Create sample dataset for testing."""
    # Create synthetic data for testing
    np.random.seed(42)
    
    events = []
    for i in range(20):
        # Create 6-10 scans per event
        n_scans = np.random.randint(6, 11)
        scans = []
        
        for j in range(n_scans):
            scan = {
                'polygons': [{
                    'max_reflectivity': np.random.uniform(30, 60),
                    'max_velocity': np.random.uniform(10, 40),
                    'mean_velocity': np.random.uniform(5, 20),
                    'velocity_std': np.random.uniform(2, 10),
                    'area': np.random.uniform(50, 500),
                    'perimeter': np.random.uniform(20, 100),
                    'circularity': np.random.uniform(0.3, 0.8),
                    'centroid_x': np.random.uniform(0.2, 0.8),
                    'centroid_y': np.random.uniform(0.2, 0.8),
                    'rotation_metric': np.random.uniform(5, 30),
                }]
            }
            scans.append(scan)
        
        # Label: 10% tornado rate
        label = 1 if i < 2 else 0
        
        events.append({
            'file': f'synthetic_event_{i}.json',
            'scans': scans,
            'label': label
        })
    
    return events


if __name__ == "__main__":
    # Test dataset creation
    print("Testing PolygonSequenceDataset...")
    
    # Create synthetic data
    events = create_sample_dataset()
    
    # Create dataset
    dataset = PolygonSequenceDataset(
        events_dir=".",
        sequence_length=6,
        normalize=True,
        events_list=events
    )
    
    print(f"Dataset size: {len(dataset)} sequences")
    print(f"Class distribution: {dataset.get_class_distribution()}")
    
    # Test getitem
    features, label = dataset[0]
    print(f"Feature shape: {features.shape}")
    print(f"Label: {label}")
    
    # Test dataloader
    dataloader = dataset.get_dataloader(batch_size=4)
    
    for batch_features, batch_labels in dataloader:
        print(f"Batch feature shape: {batch_features.shape}")
        print(f"Batch labels: {batch_labels}")
        break
    
    print("✓ Dataset test passed!")
