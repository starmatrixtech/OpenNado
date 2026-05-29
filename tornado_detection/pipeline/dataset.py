"""
Dataset classes for tornado detection ML models.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple, Optional
from pathlib import Path


class TornadoDetectionDataset(Dataset):
    """
    Dataset for CNN-based tornado detection.
    
    Loads NEXRAD radar files, converts to raster format, and prepares
    tensors for CNN training.
    
    Example:
        dataset = TornadoDetectionDataset(
            event_files=[{'file': 'path/to/file.V06', 'label': True}],
            loader=StandardNEXRADLoader(),
            converter=PolarToRasterConverter(),
            features=['reflectivity', 'velocity', 'velocity_abs']
        )
        image, label = dataset[0]
        # image shape: (channels, 256, 256)
        # label: 0 or 1
    """
    
    def __init__(
        self,
        event_files: List[Dict],
        loader: 'StandardNEXRADLoader',
        converter: 'PolarToRasterConverter',
        features: List[str] = ['reflectivity', 'velocity', 'velocity_abs']
    ):
        """
        Initialize dataset.
        
        Args:
            event_files: List of dicts with 'file' path and 'label' (bool)
            loader: StandardNEXRADLoader instance
            converter: PolarToRasterConverter instance
            features: List of features to extract
        """
        self.event_files = event_files
        self.loader = loader
        self.converter = converter
        self.features = features
        
    def __len__(self) -> int:
        return len(self.event_files)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get single sample.
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (image_tensor, label)
        """
        event_info = self.event_files[idx]
        file_path = event_info['file']
        label = 1 if event_info['label'] else 0
        
        try:
            # Load radar data
            result = self.loader.load_and_analyze(file_path)
            
            # Convert to raster feature stack
            feature_stack = self.converter.create_feature_stack(
                loader_result=result,
                features=self.features
            )
            
            # Convert to tensor
            tensor = torch.from_numpy(feature_stack).float()
            
            # Handle NaN values
            tensor = torch.nan_to_num(tensor, nan=0.0, posinf=100.0, neginf=-100.0)
            
            return tensor, label
            
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            # Return dummy sample on error
            dummy_tensor = torch.zeros(len(self.features), 256, 256)
            return dummy_tensor, label


class TemporalSequenceDataset(Dataset):
    """
    Dataset for temporal sequence classification.
    
    Creates sequences of radar scans for LSTM/Temporal models.
    
    Example:
        dataset = TemporalSequenceDataset(
            events_dir='experiments/training_data/geojson',
            sequence_length=7,
            normalize=True
        )
        features, label = dataset[0]
        # features shape: (seq_len, feature_dim)
        # label: 0 or 1
    """
    
    def __init__(
        self,
        events_dir: str,
        sequence_length: int = 7,
        normalize: bool = True,
        events_list: Optional[List[Dict]] = None
    ):
        """
        Initialize dataset.
        
        Args:
            events_dir: Directory containing event GeoJSON files
            sequence_length: Number of scans per sequence
            normalize: Whether to normalize features
            events_list: Optional pre-loaded events list
        """
        self.events_dir = Path(events_dir)
        self.sequence_length = sequence_length
        self.normalize = normalize
        
        # Feature normalization stats
        self.feature_means = None
        self.feature_stds = None
        
        # Load data
        self.events = []
        self.sequences = []
        self.labels = []
        
        if events_list is not None:
            self.events = events_list
        else:
            self._load_events()
        
        # Build sequences
        self._build_sequences()
        
        # Compute normalization stats
        if normalize and len(self.sequences) > 0:
            self._compute_stats()
    
    def _load_events(self):
        """Load events from GeoJSON directory."""
        import json
        
        for event_dir in self.events_dir.iterdir():
            if not event_dir.is_dir():
                continue
            
            # Determine label from directory name
            is_tornado = any(t in event_dir.name.lower() 
                           for t in ['moore', 'el_reno', 'tornado'])
            
            # Load all scans
            scans = []
            for geojson_file in sorted(event_dir.glob('*.geojson')):
                try:
                    with open(geojson_file, 'r') as f:
                        geojson = json.load(f)
                    
                    # Extract features from first storm
                    features = {}
                    if 'features' in geojson and len(geojson['features']) > 0:
                        props = geojson['features'][0].get('properties', {})
                        features = {
                            'area_pixels': props.get('area_pixels', 0),
                            'centroid_x': props.get('centroid_x', 128) / 256.0,
                            'centroid_y': props.get('centroid_y', 128) / 256.0,
                            'velocity_mean': props.get('velocity_mean', 0) / 50.0,
                            'velocity_std': props.get('velocity_std', 0) / 50.0,
                            'velocity_diff': props.get('velocity_difference', 0) / 100.0,
                            'reflectivity_mean': props.get('reflectivity_mean', 0) / 70.0,
                            'reflectivity_max': props.get('reflectivity_max', 0) / 70.0,
                            'has_rotation': float(props.get('has_rotation', False)),
                            'has_high_reflectivity': float(props.get('has_high_reflectivity', False)),
                        }
                    
                    scans.append(features)
                    
                except Exception as e:
                    print(f"Error loading {geojson_file}: {e}")
                    continue
            
            if len(scans) >= self.sequence_length:
                self.events.append({
                    'dir': str(event_dir),
                    'scans': scans,
                    'label': 1 if is_tornado else 0
                })
    
    def _build_sequences(self):
        """Build temporal sequences from events."""
        for event in self.events:
            scans = event['scans']
            label = event['label']
            
            # Create sliding window sequences
            for i in range(len(scans) - self.sequence_length + 1):
                seq = scans[i:i + self.sequence_length]
                self.sequences.append(seq)
                self.labels.append(label)
    
    def _compute_stats(self):
        """Compute feature normalization statistics."""
        all_features = []
        for seq in self.sequences:
            for scan in seq:
                features = list(scan.values())
                all_features.append(features)
        
        all_features = np.array(all_features)
        self.feature_means = np.mean(all_features, axis=0)
        self.feature_stds = np.std(all_features, axis=0)
        self.feature_stds = np.where(self.feature_stds == 0, 1.0, self.feature_stds)
    
    def _normalize(self, features: np.ndarray) -> np.ndarray:
        """Normalize features."""
        if self.normalize and self.feature_means is not None:
            return (features - self.feature_means) / self.feature_stds
        return features
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[np.ndarray, int]:
        """Get single sequence."""
        seq = self.sequences[idx]
        label = self.labels[idx]
        
        # Build feature matrix
        feature_matrix = []
        for scan in seq:
            features = list(scan.values())
            feature_matrix.append(features)
        
        feature_matrix = np.array(feature_matrix, dtype=np.float32)
        feature_matrix = self._normalize(feature_matrix)
        
        return feature_matrix, label
    
    def get_dataloader(self, batch_size: int = 8, shuffle: bool = True) -> DataLoader:
        """Get DataLoader for this dataset."""
        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            collate_fn=self._collate_fn
        )
    
    def _collate_fn(self, batch: List[Tuple]) -> Tuple:
        """Custom collate function for sequences."""
        features, labels = zip(*batch)
        features = torch.from_numpy(np.stack(features))
        labels = torch.tensor(labels)
        return features, labels
