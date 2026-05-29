"""
Temporal dataset loader for 7-scan tornado risk prediction sequences.

Creates sequences of radar scans from multi-event data with:
- Polygon features from segmentation masks
- CNN probabilities for tornado risk
- Proper sequence ordering (current scan + previous scans)
- Min 2-scan rule enforcement (no first-scan-only samples)
"""

import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union
from collections import defaultdict


class TemporalSequenceLoader:
    """
    Load and sequence multi-scan radar data for temporal model training.
    
    Enforces:
    - 7-scan sequences (10-minute intervals)
    - Minimum 2-scan requirement (no first-scan-only samples)
    - Proper temporal ordering (scan t, t-1, t-2, ..., t-6)
    """
    
    def __init__(
        self,
        data_dir: str,
        sequence_length: int = 7,
        min_scans: int = 2,
        feature_types: List[str] = None
    ):
        """
        Initialize temporal sequence loader.
        
        Args:
            data_dir: Directory containing event data (GeoJSON, probabilities)
            sequence_length: Number of scans per sequence (default: 7)
            min_scans: Minimum scans required for valid sample (default: 2)
            feature_types: Types of features to extract
        """
        self.data_dir = Path(data_dir)
        self.sequence_length = sequence_length
        self.min_scans = min_scans
        self.feature_types = feature_types or ['polygon', 'cnn', 'couplet']
        
        # Event metadata
        self.events = self._load_event_metadata()
    
    def _load_event_metadata(self) -> Dict[str, Dict[str, Any]]:
        """Load metadata for all events in data directory."""
        events = {}
        
        if not self.data_dir.exists():
            print(f"Warning: Data directory {self.data_dir} does not exist")
            return events
        
        # Scan for event directories
        for event_dir in self.data_dir.iterdir():
            if not event_dir.is_dir():
                continue
            
            event_name = event_dir.name
            events[event_name] = {
                'path': event_dir,
                'scans': [],
                'is_tornado': self._detect_tornado_event(event_name)
            }
            
            # Load scan files
            scan_files = sorted(list(event_dir.glob('*.json')))
            for scan_file in scan_files:
                scan_id = scan_file.stem
                events[event_name]['scans'].append({
                    'id': scan_id,
                    'path': scan_file,
                    'timestamp': self._extract_timestamp(scan_id)
                })
        
        return events
    
    def _detect_tornado_event(self, event_name: str) -> bool:
        """Detect if event is a tornado event based on name."""
        tornado_keywords = ['moore', 'el_reno', 'tornado', 'ef5', 'ef4']
        return any(keyword in event_name.lower() for keyword in tornado_keywords)
    
    def _extract_timestamp(self, scan_id: str) -> Optional[str]:
        """Extract timestamp from scan ID."""
        # Expected format: YYYYMMDD_HHMMSS or similar
        try:
            # Try to parse common formats
            if '_' in scan_id:
                date_part, time_part = scan_id.split('_')
                return f"{date_part}_{time_part}"
            elif len(scan_id) >= 14:
                return scan_id[:14]
        except Exception:
            pass
        return None
    
    def load_polygon_features(self, geojson_path: Path) -> Dict[str, Any]:
        """
        Load polygon features from GeoJSON file.
        
        Args:
            geojson_path: Path to GeoJSON file
        
        Returns:
            Dictionary of polygon features
        """
        try:
            with open(geojson_path, 'r') as f:
                geojson = json.load(f)
            
            # Extract features from first storm (primary storm)
            if 'features' not in geojson or len(geojson['features']) == 0:
                return self._default_polygon_features()
            
            primary_storm = geojson['features'][0]
            properties = primary_storm.get('properties', {})
            
            # Normalize features
            features = {
                'area_pixels': properties.get('area_pixels', 0),
                'centroid_x': properties.get('centroid_x', 128),
                'centroid_y': properties.get('centroid_y', 128),
                'velocity_mean': properties.get('velocity_mean', 0),
                'velocity_std': properties.get('velocity_std', 0),
                'velocity_max': properties.get('velocity_max', 0),
                'velocity_min': properties.get('velocity_min', 0),
                'velocity_difference': properties.get('velocity_difference', 0),
                'reflectivity_mean': properties.get('reflectivity_mean', 0),
                'reflectivity_max': properties.get('reflectivity_max', 0),
                'has_rotation': properties.get('has_rotation', False),
                'has_high_reflectivity': properties.get('has_high_reflectivity', False),
                'num_storms': len(geojson['features'])
            }
            
            return features
        
        except Exception as e:
            print(f"Error loading GeoJSON {geojson_path}: {e}")
            return self._default_polygon_features()
    
    def _default_polygon_features(self) -> Dict[str, Any]:
        """Return default polygon features when no data available."""
        return {
            'area_pixels': 0,
            'centroid_x': 128,
            'centroid_y': 128,
            'velocity_mean': 0,
            'velocity_std': 0,
            'velocity_max': 0,
            'velocity_min': 0,
            'velocity_difference': 0,
            'reflectivity_mean': 0,
            'reflectivity_max': 0,
            'has_rotation': False,
            'has_high_reflectivity': False,
            'num_storms': 0
        }
    
    def load_cnn_probability(self, probability_path: Path) -> float:
        """
        Load CNN tornado probability from file.
        
        Args:
            probability_path: Path to probability file
        
        Returns:
            Tornado probability (0-1)
        """
        try:
            with open(probability_path, 'r') as f:
                data = json.load(f)
            
            # Extract probability
            if 'probabilities' in data:
                return data['probabilities'].get('tornado', 0.0) / 100.0
            elif 'tornado_prob' in data:
                return data['tornado_prob']
            elif 'confidence' in data:
                return data['confidence'] / 100.0
            
            return 0.0
        
        except Exception as e:
            print(f"Error loading probability {probability_path}: {e}")
            return 0.0
    
    def load_couplett_analysis(self, couplet_path: Path) -> Dict[str, Any]:
        """
        Load couplet analysis from file.
        
        Args:
            couplet_path: Path to couplet analysis file
        
        Returns:
            Couplet analysis features
        """
        try:
            with open(couplet_path, 'r') as f:
                data = json.load(f)
            
            couplet = data.get('couplet_analysis', {})
            
            return {
                'max_positive': couplet.get('max_positive', 0),
                'min_negative': couplet.get('min_negative', 0),
                'velocity_difference': couplet.get('velocity_difference', 0),
                'rotation_detected': couplet.get('rotation_detected', False),
                'rotation_strength': couplet.get('rotation_strength', 'NONE')
            }
        
        except Exception as e:
            print(f"Error loading couplet {couplet_path}: {e}")
            return self._default_couplet_features()
    
    def _default_couplet_features(self) -> Dict[str, Any]:
        """Return default couplet features."""
        return {
            'max_positive': 0,
            'min_negative': 0,
            'velocity_difference': 0,
            'rotation_detected': False,
            'rotation_strength': 'NONE'
        }
    
    def create_sequence(
        self,
        event_name: str,
        target_scan_idx: int
    ) -> Optional[Dict[str, Any]]:
        """
        Create a temporal sequence for training.
        
        Args:
            event_name: Name of event
            target_scan_idx: Index of target scan (current time t)
        
        Returns:
            Sequence dictionary or None if invalid
        """
        if event_name not in self.events:
            return None
        
        event = self.events[event_name]
        scans = event['scans']
        
        # Check minimum scans requirement
        if len(scans) < self.min_scans:
            return None
        
        # Check if we have enough history
        if target_scan_idx < self.sequence_length - 1:
            return None
        
        # Build sequence (current scan + previous scans)
        sequence_scans = scans[target_scan_idx - self.sequence_length + 1:target_scan_idx + 1]
        
        if len(sequence_scans) != self.sequence_length:
            return None
        
        # Extract features for each scan
        sequence_features = []
        labels = []
        
        for scan in sequence_scans:
            # Load features
            geojson_path = scan['path']
            probability_path = geojson_path.with_suffix('.json')  # Same name, different extension
            
            polygon_features = self.load_polygon_features(geojson_path)
            cnn_prob = self.load_cnn_probability(probability_path)
            
            # Build feature vector
            feature_vec = self._build_feature_vector(polygon_features, cnn_prob)
            sequence_features.append(feature_vec)
            
            # Label: 1 if tornado event and this is a tornado scan
            label = 1 if event['is_tornado'] else 0
            labels.append(label)
        
        # Return sequence
        return {
            'event_name': event_name,
            'target_scan': sequence_scans[-1]['id'],
            'features': np.array(sequence_features),
            'labels': np.array(labels),
            'is_tornado_event': event['is_tornado']
        }
    
    def _build_feature_vector(
        self,
        polygon_features: Dict[str, Any],
        cnn_prob: float
    ) -> np.ndarray:
        """
        Build fixed-size feature vector from polygon and CNN features.
        
        Args:
            polygon_features: Dictionary of polygon properties
            cnn_prob: CNN tornado probability
        
        Returns:
            Feature vector (numpy array)
        """
        # Normalize features
        features = [
            polygon_features['area_pixels'] / 10000.0,
            polygon_features['centroid_x'] / 256.0,
            polygon_features['centroid_y'] / 256.0,
            polygon_features['velocity_mean'] / 50.0,
            polygon_features['velocity_std'] / 50.0,
            polygon_features['velocity_max'] / 50.0,
            polygon_features['velocity_min'] / 50.0,
            polygon_features['velocity_difference'] / 100.0,
            polygon_features['reflectivity_mean'] / 70.0,
            polygon_features['reflectivity_max'] / 70.0,
            float(polygon_features['has_rotation']),
            float(polygon_features['has_high_reflectivity']),
            float(polygon_features['num_storms'] > 0),
            cnn_prob
        ]
        
        return np.array(features, dtype=np.float32)
    
    def get_all_sequences(self) -> List[Dict[str, Any]]:
        """
        Load all valid sequences from all events.
        
        Returns:
            List of sequence dictionaries
        """
        all_sequences = []
        
        for event_name, event in self.events.items():
            scans = event['scans']
            
            # Create sequences for each valid target scan
            for target_idx in range(self.sequence_length - 1, len(scans)):
                sequence = self.create_sequence(event_name, target_idx)
                
                if sequence is not None:
                    all_sequences.append(sequence)
        
        print(f"Loaded {len(all_sequences)} sequences from {len(self.events)} events")
        
        return all_sequences
    
    def save_sequences(
        self,
        sequences: List[Dict[str, Any]],
        output_path: str
    ):
        """
        Save sequences to numpy file.
        
        Args:
            sequences: List of sequence dictionaries
            output_path: Output file path
        """
        # Convert to arrays
        all_features = []
        all_labels = []
        all_metadata = []
        
        for seq in sequences:
            all_features.append(seq['features'])
            all_labels.append(seq['labels'])
            all_metadata.append({
                'event_name': seq['event_name'],
                'target_scan': seq['target_scan'],
                'is_tornado_event': seq['is_tornado_event']
            })
        
        # Save
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        np.savez(
            output_path,
            features=np.array(all_features),
            labels=np.array(all_labels),
            metadata=all_metadata
        )
        
        print(f"Saved {len(sequences)} sequences to {output_path}")


def create_temporal_dataset(
    data_dir: str,
    output_path: str,
    sequence_length: int = 7
):
    """
    Convenience function to create temporal dataset.
    
    Args:
        data_dir: Directory containing event data
        output_path: Output file path for dataset
        sequence_length: Number of scans per sequence
    """
    loader = TemporalSequenceLoader(
        data_dir=data_dir,
        sequence_length=sequence_length
    )
    
    sequences = loader.get_all_sequences()
    loader.save_sequences(sequences, output_path)
    
    return sequences


if __name__ == "__main__":
    # Test temporal sequence loader
    import sys
    
    # Use segmentation training data directory
    data_dir = "experiments/training_data/geojson"
    output_path = "experiments/training_data/temporal_sequences.npz"
    
    print(f"Loading temporal sequences from {data_dir}...")
    sequences = create_temporal_dataset(data_dir, output_path)
    
    print(f"\nCreated {len(sequences)} temporal sequences")
    
    if len(sequences) > 0:
        sample = sequences[0]
        print(f"\nSample sequence:")
        print(f"  Event: {sample['event_name']}")
        print(f"  Target scan: {sample['target_scan']}")
        print(f"  Features shape: {sample['features'].shape}")
        print(f"  Labels shape: {sample['labels'].shape}")
