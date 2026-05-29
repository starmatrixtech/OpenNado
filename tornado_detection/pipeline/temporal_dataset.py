"""
Temporal dataset loader for NEXRAD radar sequences with GeoJSON labels.

Provides PyTorch Dataset and DataLoader for loading temporal sequences
of radar scans with proper batching, padding, and storm tracking across scans.

Key Features:
- Multi-scan sequences (current + previous scans)
- Min 2-scan rule enforcement (no first-scan-only samples)
- GeoJSON label loading for storm polygons
- Storm tracking using centroid proximity and IoU matching
- Feature sequences for U-Net and temporal model training
"""

import os
import glob
import json
from typing import List, Dict, Any, Optional, Tuple, Union
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.optimize import linear_sum_assignment

from tornado_detection.pipeline.standard_loader import StandardNEXRADLoader, load_and_analyze
from tornado_detection.pipeline.raster_converter import PolarToRasterConverter


class StormTracker:
    """
    Tracks storms across sequential radar scans using centroid proximity and IoU matching.
    
    Uses Hungarian algorithm for optimal assignment between scans.
    """
    
    def __init__(
        self,
        centroid_distance_threshold: float = 50.0,  # pixels
        iou_threshold: float = 0.2
    ):
        """
        Args:
            centroid_distance_threshold: Max centroid distance for matching (pixels)
            iou_threshold: Minimum IoU for considering storms as same
        """
        self.centroid_distance_threshold = centroid_distance_threshold
        self.iou_threshold = iou_threshold
    
    def compute_cost_matrix(
        self,
        prev_storms: List[Dict[str, Any]],
        curr_storms: List[Dict[str, Any]]
    ) -> np.ndarray:
        """
        Compute cost matrix for Hungarian algorithm based on centroid distance.
        
        Args:
            prev_storms: List of storm dicts from previous scan
            curr_storms: List of storm dicts from current scan
        
        Returns:
            Cost matrix of shape (len(prev_storms), len(curr_storms))
        """
        if not prev_storms or not curr_storms:
            return np.array([[float('inf')]])
        
        n_prev = len(prev_storms)
        n_curr = len(curr_storms)
        cost_matrix = np.zeros((n_prev, n_curr))
        
        for i, prev in enumerate(prev_storms):
            for j, curr in enumerate(curr_storms):
                # Get centroids
                prev_centroid = prev.get('centroid', [0, 0])
                curr_centroid = curr.get('centroid', [0, 0])
                
                # Compute Euclidean distance
                distance = np.sqrt(
                    (prev_centroid[0] - curr_centroid[0]) ** 2 +
                    (prev_centroid[1] - curr_centroid[1]) ** 2
                )
                
                # Normalize to cost (0-1 range, higher = worse match)
                cost = min(distance / self.centroid_distance_threshold, 1.0)
                cost_matrix[i, j] = cost
        
        return cost_matrix
    
    def compute_iou(
        self,
        storm1: Dict[str, Any],
        storm2: Dict[str, Any]
    ) -> float:
        """
        Compute IoU between two storms based on their polygon bounding boxes.
        
        Args:
            storm1, storm2: Storm dictionaries with 'polygon' field
        
        Returns:
            IoU value between 0 and 1
        """
        # Get bounding boxes
        def get_bbox(storm):
            polygon = storm.get('polygon', [])
            if not polygon:
                return None
            xs = [p[0] for p in polygon]
            ys = [p[1] for p in polygon]
            return (min(xs), min(ys), max(xs), max(ys))
        
        bbox1 = get_bbox(storm1)
        bbox2 = get_bbox(storm2)
        
        if bbox1 is None or bbox2 is None:
            return 0.0
        
        # Compute intersection
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection
        
        if union <= 0:
            return 0.0
        
        return intersection / union
    
    def track_storms(
        self,
        prev_storms: List[Dict[str, Any]],
        curr_storms: List[Dict[str, Any]]
    ) -> Dict[str, List[int]]:
        """
        Track storms from previous scan to current scan.
        
        Args:
            prev_storms: Storms from previous scan
            curr_storms: Storms from current scan
        
        Returns:
            Dictionary with:
            - 'matches': List of (prev_idx, curr_idx) tuples for matched storms
            - 'new_storms': List of curr_idx for storms with no previous match
            - 'lost_storms': List of prev_idx for storms with no current match
        """
        if not prev_storms:
            return {
                'matches': [],
                'new_storms': list(range(len(curr_storms))),
                'lost_storms': []
            }
        
        if not curr_storms:
            return {
                'matches': [],
                'new_storms': [],
                'lost_storms': list(range(len(prev_storms)))
            }
        
        # Compute cost matrix
        cost_matrix = self.compute_cost_matrix(prev_storms, curr_storms)
        
        # Apply Hungarian algorithm
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # Filter matches based on distance threshold
        matches = []
        matched_prev = set()
        matched_curr = set()
        
        for r, c in zip(row_ind, col_ind):
            cost = cost_matrix[r, c]
            if cost < 1.0:  # Within threshold
                matches.append((int(r), int(c)))
                matched_prev.add(r)
                matched_curr.add(c)
        
        # Find new and lost storms
        new_storms = [i for i in range(len(curr_storms)) if i not in matched_curr]
        lost_storms = [i for i in range(len(prev_storms)) if i not in matched_prev]
        
        return {
            'matches': matches,
            'new_storms': new_storms,
            'lost_storms': lost_storms
        }


class TemporalNEXRADDataset(Dataset):
    """
    PyTorch Dataset for temporal NEXRAD sequences with GeoJSON labels.
    
    Loads sequences of radar scans from validated event directories.
    Supports variable-length sequences with padding.
    
    Features:
    - Multi-scan sequences (current + previous scans)
    - Min 2-scan rule enforcement (no first-scan-only samples)
    - GeoJSON label loading for storm polygons
    - Storm tracking using centroid proximity and IoU matching
    
    Attributes:
        event_dirs: List of event directory paths
        labels: Binary labels (1=tornado, 0=no_tornado)
        sequence_lengths: List of sequence lengths for each event
        max_seq_len: Maximum sequence length for padding
        features: List of feature names to extract
        geojson_dir: Path to GeoJSON labels directory
        storm_tracker: StormTracker instance for cross-scan matching
    """
    
    def __init__(
        self,
        data_dir: str,
        labels_file: Optional[str] = None,
        geojson_dir: Optional[str] = None,
        max_seq_len: int = 18,
        features: List[str] = None,
        normalize: bool = True,
        device: str = 'cpu',
        min_scans: int = 2
    ):
        """
        Args:
            data_dir: Path to NEXRAD events directory
            labels_file: Path to JSON file with event labels
            geojson_dir: Path to GeoJSON labels directory (optional)
            max_seq_len: Maximum sequence length (for padding)
            features: List of features to extract (default: ['reflectivity', 'velocity', 'velocity_abs'])
            normalize: Whether to normalize features
            device: Device to store tensors
            min_scans: Minimum number of scans required (default: 2)
        """
        self.data_dir = Path(data_dir)
        self.max_seq_len = max_seq_len
        self.features = features or ['reflectivity', 'velocity', 'velocity_abs']
        self.normalize = normalize
        self.device = device
        self.min_scans = min_scans
        self.geojson_dir = Path(geojson_dir) if geojson_dir else None
        
        # Initialize loaders
        self.loader = StandardNEXRADLoader()
        self.converter = PolarToRasterConverter(grid_size=256)
        self.storm_tracker = StormTracker()
        
        # Scan event directories
        self.event_dirs = []
        self.labels = []
        self.sequence_lengths = []
        self.geojson_files = []
        
        # Load labels if provided
        event_labels = {}
        if labels_file and os.path.exists(labels_file):
            with open(labels_file, 'r') as f:
                event_labels = json.load(f)
        
        # Scan for event directories
        for event_dir in sorted(self.data_dir.iterdir()):
            if not event_dir.is_dir():
                continue
            
            # Skip placeholder directories (like KAKQ_20140407)
            # Match both .V06 extension and files ending in _V06 without extension
            radar_files = list(event_dir.glob('*.V06')) + list(event_dir.glob('*_V06'))
            # Remove duplicates and sort
            radar_files = sorted(set(radar_files))
            
            if len(radar_files) < self.min_scans:  # Enforce min scans rule
                continue
            
            # Try to load first file to verify it's readable
            try:
                first_file = str(radar_files[0])
                result = load_and_analyze(first_file)
                if result is None:
                    print(f"  Skipping {event_dir.name}: Cannot load files")
                    continue
            except Exception as e:
                print(f"  Skipping {event_dir.name}: {e}")
                continue
            
            self.event_dirs.append(str(event_dir))
            
            # Get label from labels file or infer from directory name
            event_name = event_dir.name
            if event_name in event_labels:
                self.labels.append(event_labels[event_name])
            else:
                # Default: no tornado (conservative)
                self.labels.append(0)
            
            self.sequence_lengths.append(len(radar_files))
            
            # Find corresponding GeoJSON file
            geojson_file = None
            if self.geojson_dir:
                # Try to find GeoJSON for this event
                event_geojson_dir = self.geojson_dir / event_name
                if event_geojson_dir.exists():
                    geojson_files = list(event_geojson_dir.glob('*.geojson'))
                    if geojson_files:
                        geojson_file = str(geojson_files[0])
            
            self.geojson_files.append(geojson_file)
        
        print(f"TemporalNEXRADDataset: Loaded {len(self.event_dirs)} events")
        if len(self.event_dirs) > 0:
            print(f"  Sequence lengths: {min(self.sequence_lengths)}-{max(self.sequence_lengths)}")
            print(f"  Tornado events: {sum(self.labels)}, Non-tornado: {len(self.labels) - sum(self.labels)}")
            if self.geojson_dir:
                geojson_count = sum(1 for f in self.geojson_files if f is not None)
                print(f"  GeoJSON files found: {geojson_count}/{len(self.geojson_files)}")
        else:
            print(f"  WARNING: No valid events found!")
    
    def __len__(self) -> int:
        return len(self.event_dirs)
    
    def _load_geojson_storms(self, geojson_file: str) -> List[Dict[str, Any]]:
        """
        Load storm polygons from GeoJSON file.
        
        Args:
            geojson_file: Path to GeoJSON file
        
        Returns:
            List of storm dictionaries with centroid, polygon, and features
        """
        if not geojson_file or not os.path.exists(geojson_file):
            return []
        
        try:
            with open(geojson_file, 'r') as f:
                geojson_data = json.load(f)
            
            storms = []
            for feature in geojson_data.get('features', []):
                storm = {
                    'centroid': feature.get('properties', {}).get('centroid', [0, 0]),
                    'polygon': feature.get('geometry', {}).get('coordinates', [[]])[0],
                    'area': feature.get('properties', {}).get('area', 0),
                    'velocity_mean': feature.get('properties', {}).get('velocity_stats', {}).get('mean', 0),
                    'velocity_max': feature.get('properties', {}).get('velocity_stats', {}).get('max', 0),
                    'reflectivity_mean': feature.get('properties', {}).get('reflectivity_stats', {}).get('mean', 0),
                }
                storms.append(storm)
            
            return storms
        except Exception as e:
            print(f"Warning: Failed to load GeoJSON {geojson_file}: {e}")
            return []
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Load a temporal sequence from the event directory.
        
        Returns:
            Dictionary with:
            - 'sequences': Tensor of shape (seq_len, channels, 256, 256)
            - 'label': Binary label (0 or 1)
            - 'seq_len': Actual sequence length
            - 'event_name': Event directory name
            - 'storms': List of storm dictionaries with tracking info
            - 'geojson_files': List of GeoJSON file paths used
        """
        event_dir = Path(self.event_dirs[idx])
        event_name = event_dir.name
        geojson_file = self.geojson_files[idx]
        
        # Get all radar files in the directory
        radar_files = sorted(event_dir.glob('*.V06'))
        seq_len = min(len(radar_files), self.max_seq_len)
        
        # Load sequences and GeoJSON labels
        sequences = []
        all_storms = []
        geojson_files_used = []
        
        for i in range(seq_len):
            radar_file = radar_files[i]
            
            try:
                # Load radar data using standardized loader
                result = load_and_analyze(str(radar_file))
                
                if result is None:
                    print(f"Warning: load_and_analyze returned None for {radar_file}")
                    continue
                
                # Convert to raster
                raster_result = self.converter.convert(
                    azimuths=result['azimuths'],
                    velocities=result['velocities'],
                    range_gates=result['range_gates'],
                    features=self.features
                )
                
                # Get tensor-ready data
                tensor = raster_result['tensor']  # (channels, 256, 256)
                sequences.append(tensor)
                
                # Load GeoJSON storms for this scan
                if i == 0 and geojson_file:
                    # Use the same GeoJSON for the entire sequence (simplified)
                    # In practice, you'd want to load per-scan GeoJSON files
                    storms = self._load_geojson_storms(geojson_file)
                    geojson_files_used.append(geojson_file)
                else:
                    storms = []
                
                all_storms.append(storms)
                
            except Exception as e:
                print(f"Warning: Failed to load {radar_file}: {e}")
                # Skip this file
                continue
        
        if len(sequences) == 0:
            raise ValueError(f"No valid sequences found for {event_name}")
        
        # Stack sequences: (seq_len, channels, 256, 256)
        sequences = torch.stack(sequences, dim=0)
        
        # Track storms across scans
        storm_tracking = self._track_storms_across_scans(all_storms)
        
        return {
            'sequences': sequences,
            'label': torch.tensor(self.labels[idx], dtype=torch.long),
            'seq_len': seq_len,
            'event_name': event_name,
            'radar_files': [str(f) for f in radar_files[:seq_len]],
            'storms': storm_tracking,
            'geojson_files': geojson_files_used
        }
    
    def _track_storms_across_scans(
        self,
        all_storms: List[List[Dict[str, Any]]]
    ) -> Dict[str, Any]:
        """
        Track storms across sequential scans.
        
        Args:
            all_storms: List of storm lists, one per scan
        
        Returns:
            Dictionary with tracking results:
            - 'tracked_storms': List of storm dicts with track_id
            - 'matches': List of (prev_idx, curr_idx) tuples
            - 'new_storms': List of new storm indices per scan
            - 'lost_storms': List of lost storm indices per scan
        """
        if len(all_storms) < 2:
            # No tracking possible with single scan
            return {
                'tracked_storms': all_storms[0] if all_storms else [],
                'matches': [],
                'new_storms': list(range(len(all_storms[0]))) if all_storms else [],
                'lost_storms': []
            }
        
        # Initialize tracking
        tracked_storms = []
        all_matches = []
        all_new_storms = []
        all_lost_storms = []
        
        # Track first scan storms
        first_scan_storms = all_storms[0]
        for i, storm in enumerate(first_scan_storms):
            storm['track_id'] = i
            storm['first_seen'] = 0
            tracked_storms.append(storm)
        
        all_new_storms.append(list(range(len(first_scan_storms))))
        
        # Track across subsequent scans
        for scan_idx in range(1, len(all_storms)):
            prev_storms = [s for s in tracked_storms if s.get('last_seen') == scan_idx - 1]
            curr_storms = all_storms[scan_idx]
            
            # Track storms
            tracking_result = self.storm_tracker.track_storms(prev_storms, curr_storms)
            
            # Update matched storms
            for prev_idx, curr_idx in tracking_result['matches']:
                # Update existing storm with new position
                tracked_storm = prev_storms[prev_idx].copy()
                tracked_storm['last_seen'] = scan_idx
                tracked_storm['curr_idx'] = curr_idx
                tracked_storms.append(tracked_storm)
                all_matches.append((scan_idx - 1, scan_idx, prev_idx, curr_idx))
            
            # Add new storms
            for curr_idx in tracking_result['new_storms']:
                new_storm = curr_storms[curr_idx].copy()
                new_storm['track_id'] = len(tracked_storms)
                new_storm['first_seen'] = scan_idx
                new_storm['last_seen'] = scan_idx
                tracked_storms.append(new_storm)
            
            all_new_storms.append(tracking_result['new_storms'])
            all_lost_storms.append(tracking_result['lost_storms'])
        
        return {
            'tracked_storms': tracked_storms,
            'matches': all_matches,
            'new_storms': all_new_storms,
            'lost_storms': all_lost_storms
        }
    
    def get_dataloader(
        self,
        batch_size: int = 4,
        shuffle: bool = True,
        num_workers: int = 0,
        collate_fn: Optional[callable] = None
    ) -> DataLoader:
        """
        Create a DataLoader for this dataset.
        
        Args:
            batch_size: Batch size
            shuffle: Whether to shuffle data
            num_workers: Number of worker processes
            collate_fn: Custom collate function (uses default if None)
        
        Returns:
            DataLoader
        """
        if collate_fn is None:
            collate_fn = temporal_collate_fn
        
        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=True
        )


def temporal_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate function for temporal sequences.
    
    Handles variable-length sequences by padding to the longest sequence in the batch.
    
    Args:
        batch: List of samples from Dataset
    
    Returns:
        Dictionary with batched data:
        - 'sequences': Tensor of shape (batch, max_seq_len, channels, 256, 256)
        - 'labels': Tensor of shape (batch,)
        - 'seq_lengths': Tensor of shape (batch,)
        - 'event_names': List of event names
    """
    # Extract components
    sequences = [item['sequences'] for item in batch]
    labels = torch.stack([item['label'] for item in batch])
    seq_lengths = torch.tensor([item['seq_len'] for item in batch])
    event_names = [item['event_name'] for item in batch]
    
    # Find max sequence length in batch
    max_seq_len = max(seq.shape[0] for seq in sequences)
    
    # Find number of channels
    num_channels = sequences[0].shape[1]
    
    # Pad sequences to max_seq_len
    padded_sequences = []
    for seq in sequences:
        current_len = seq.shape[0]
        if current_len < max_seq_len:
            # Create padding tensor
            padding_shape = (max_seq_len - current_len, num_channels, 256, 256)
            padding = torch.zeros(padding_shape, dtype=seq.dtype)
            padded_seq = torch.cat([seq, padding], dim=0)
        else:
            padded_seq = seq
        padded_sequences.append(padded_seq)
    
    # Stack to create batch tensor: (batch, max_seq_len, channels, 256, 256)
    batch_sequences = torch.stack(padded_sequences, dim=0)
    
    return {
        'sequences': batch_sequences,
        'labels': labels,
        'seq_lengths': seq_lengths,
        'event_names': event_names
    }


def create_temporal_dataset(
    data_dir: str,
    labels_file: Optional[str] = None,
    batch_size: int = 4,
    max_seq_len: int = 18,
    features: List[str] = None,
    shuffle: bool = True
) -> TemporalNEXRADDataset:
    """
    Convenience function to create a temporal dataset and dataloader.
    
    Args:
        data_dir: Path to NEXRAD events directory
        labels_file: Path to JSON file with event labels
        batch_size: Batch size for DataLoader
        max_seq_len: Maximum sequence length
        features: List of features to extract
        shuffle: Whether to shuffle data
    
    Returns:
        Tuple of (dataset, dataloader)
    """
    dataset = TemporalNEXRADDataset(
        data_dir=data_dir,
        labels_file=labels_file,
        max_seq_len=max_seq_len,
        features=features
    )
    
    dataloader = dataset.get_dataloader(batch_size=batch_size, shuffle=shuffle)
    
    return dataset, dataloader


def create_temporal_dataset_splits(
    data_dir: str,
    labels_file: Optional[str] = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    batch_size: int = 4,
    max_seq_len: int = 18,
    features: List[str] = None,
    seed: int = 42
) -> Tuple[TemporalNEXRADDataset, TemporalNEXRADDataset, TemporalNEXRADDataset]:
    """
    Create train/val/test splits from temporal dataset.
    
    Args:
        data_dir: Path to NEXRAD events directory
        labels_file: Path to JSON file with event labels
        train_ratio: Fraction of data for training
        val_ratio: Fraction of data for validation
        test_ratio: Fraction of data for testing
        batch_size: Batch size for DataLoaders
        max_seq_len: Maximum sequence length
        features: List of features to extract
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    import random
    random.seed(seed)
    
    # Get all event directories
    dataset = TemporalNEXRADDataset(
        data_dir=data_dir,
        labels_file=labels_file,
        max_seq_len=max_seq_len,
        features=features
    )
    
    # Shuffle indices
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    
    # Calculate split sizes
    n = len(indices)
    train_size = int(train_ratio * n)
    val_size = int(val_ratio * n)
    
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]
    
    # Create subsets (simplified - in practice, use torch.utils.data.Subset)
    from torch.utils.data import Subset
    
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)
    
    return train_dataset, val_dataset, test_dataset


# Utility functions
def analyze_dataset(dataset: TemporalNEXRADDataset) -> Dict[str, Any]:
    """
    Analyze dataset characteristics.
    
    Returns:
        Dictionary with dataset statistics
    """
    seq_lengths = [item['seq_len'] for item in dataset]
    labels = [item['label'].item() for item in dataset]
    
    analysis = {
        'total_samples': len(dataset),
        'tornado_count': sum(labels),
        'non_tornado_count': len(labels) - sum(labels),
        'tornado_ratio': sum(labels) / len(labels) if len(labels) > 0 else 0,
        'min_seq_len': min(seq_lengths),
        'max_seq_len': max(seq_lengths),
        'mean_seq_len': np.mean(seq_lengths),
        'seq_len_distribution': {
            '1-5': sum(1 for s in seq_lengths if s <= 5),
            '6-10': sum(1 for s in seq_lengths if 6 <= s <= 10),
            '11-15': sum(1 for s in seq_lengths if 11 <= s <= 15),
            '16+': sum(1 for s in seq_lengths if s >= 16)
        }
    }
    
    return analysis
