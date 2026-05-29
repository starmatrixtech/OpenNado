"""
ML-Based Risk Assessment for Tornado Prediction

Real implementation using trained CNN model and polygon-based feature extraction.
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from datetime import datetime
import json
import os

from tornado_detection.segmentation.polygon_extractor import (
    PolygonFeatureExtractor,
    PolygonFeature
)
from tornado_detection.models.cnn import TornadoCNN
from tornado_detection.pipeline.standard_loader import StandardNEXRADLoader
from tornado_detection.pipeline.raster_converter import PolarToRasterConverter


@dataclass
class RiskAssessment:
    """Tornado risk assessment result."""
    timestamp: datetime
    scan_file: str
    
    # Model predictions
    tornado_probability: float  # 0-1
    no_tornado_probability: float  # 0-1
    confidence: float  # 0-100
    
    # Prediction class
    prediction: str  # "tornado" or "no_tornado"
    
    # Risk level
    risk_level: str  # "LOW", "MEDIUM", "HIGH", "CRITICAL"
    
    # Polygon features (if available)
    storm_count: int
    primary_storm_features: Optional[Dict[str, float]] = None
    
    # Attention/interpretability (if available)
    attention_map: Optional[np.ndarray] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON export."""
        return {
            'timestamp': self.timestamp.isoformat(),
            'scan_file': self.scan_file,
            'tornado_probability': self.tornado_probability,
            'no_tornado_probability': self.no_tornado_probability,
            'confidence': self.confidence,
            'prediction': self.prediction,
            'storm_count': self.storm_count,
            'primary_storm_features': self.primary_storm_features,
            'risk_level': self.risk_level
        }


class MLRiskAssessor:
    """
    ML-based tornado risk assessor using trained CNN model and polygon features.
    
    This implementation:
    1. Loads NEXRAD radar data using StandardNEXRADLoader
    2. Segments storms using DBSCAN clustering
    3. Extracts polygon features from storm clusters
    4. Runs actual CNN inference on raster-converted data
    5. Returns probability-based risk assessments
    
    Unlike the placeholder version, this uses:
    - Real model inference (not heuristics)
    - Actual polygon feature extraction (not mock data)
    - Trained CNN weights (not random initialization)
    """
    
    def __init__(
        self,
        model_checkpoint_path: str = "experiments/training_output/best_model.pth",
        device: Optional[str] = None
    ):
        """
        Initialize the ML risk assessor.
        
        Args:
            model_checkpoint_path: Path to trained model checkpoint
            device: PyTorch device ('cuda', 'cpu', or None for auto)
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.model = self._load_model(model_checkpoint_path)
        
        # Initialize components
        self.loader = StandardNEXRADLoader()
        self.converter = PolarToRasterConverter(grid_size=256)
        self.polygon_extractor = PolygonFeatureExtractor()
        
        # Track temporal history
        self.history: List[RiskAssessment] = []
        self.max_history_size = 5  # Keep last 5 scans
    
    def _load_model(self, checkpoint_path: str) -> TornadoCNN:
        """Load trained model from checkpoint."""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Get model configuration
        model_state = checkpoint.get('model_state_dict', checkpoint)
        input_channels = checkpoint.get('input_channels', 3)
        num_classes = checkpoint.get('num_classes', 2)
        
        # Initialize and load model
        model = TornadoCNN(num_classes=num_classes, input_channels=input_channels)
        model.load_state_dict(model_state)
        model.to(self.device)
        model.eval()
        
        return model
    
    def assess_risk(
        self,
        radar_file: str,
        use_polygon_features: bool = True
    ) -> RiskAssessment:
        """
        Assess tornado risk for a radar scan.
        
        Args:
            radar_file: Path to NEXRAD radar file
            use_polygon_features: Whether to extract and include polygon features
            
        Returns:
            RiskAssessment with predictions and optional polygon features
        """
        # Step 1: Load radar data
        loader_result = self.loader.load(radar_file)
        
        if loader_result is None:
            raise ValueError(f"Failed to load radar file: {radar_file}")
        
        # Step 2: Get best sweep data
        azimuths = loader_result['azimuths']
        velocities = loader_result['velocity']
        reflectivities = loader_result['reflectivity']
        range_gates = loader_result['ranges'] / 1000.0  # Convert meters to km
        
        # Step 3: Convert to raster for CNN inference
        feature_stack = self.converter.create_feature_stack(
            loader_result=loader_result,
            features=['reflectivity', 'velocity', 'velocity_abs']
        )
        
        # Step 4: Prepare tensor for model
        tensor = torch.from_numpy(feature_stack).unsqueeze(0)  # Add batch dim
        tensor = torch.nan_to_num(tensor, nan=0.0, posinf=100.0, neginf=-100.0)
        tensor = tensor.to(self.device)
        
        # Step 5: Run model inference
        with torch.no_grad():
            output = self.model(tensor)
            logits = output['logits'] if isinstance(output, dict) else output
            prob = torch.softmax(logits, dim=1)
            prediction_idx = torch.argmax(logits, dim=1).item()
            confidence = prob[0, prediction_idx].item()
            
            # Get probabilities
            tornado_prob = prob[0, 1].item()  # Class 1 = tornado
            no_tornado_prob = prob[0, 0].item()  # Class 0 = no tornado
        
        # Step 6: Extract polygon features if requested
        storm_count = 0
        primary_features = None
        if use_polygon_features and reflectivities is not None:
            # Segment storms
            storm_clusters = self._segment_storms(
                reflectivities=reflectivities,
                velocities=velocities,
                azimuths=azimuths,
                range_gates=range_gates
            )
            
            storm_count = len(storm_clusters)
            
            # Extract features from primary (largest) storm
            if len(storm_clusters) > 0:
                # Find largest cluster
                largest_cluster = max(storm_clusters, key=lambda c: len(c))
                
                # Extract features
                primary_feature = self.polygon_extractor.extract_features(
                    storm_cluster=largest_cluster,
                    velocities=velocities,
                    reflectivities=reflectivities,
                    azimuths=azimuths,
                    range_gates=range_gates,
                    prev_cluster=None  # Would use history for temporal features
                )
                
                # Convert to dict
                primary_features = {
                    'area': primary_feature.area,
                    'max_velocity': primary_feature.max_velocity,
                    'mean_reflectivity': primary_feature.mean_reflectivity,
                    'rotation_score': primary_feature.rotation_score,
                    'couplet_strength': primary_feature.couplet_strength,
                    'circularity': primary_feature.circularity
                }
        
        # Step 7: Determine risk level
        risk_level = self._calculate_risk_level(tornado_prob, confidence)
        
        # Step 8: Create assessment
        timestamp = datetime.now()
        assessment = RiskAssessment(
            timestamp=timestamp,
            scan_file=radar_file,
            tornado_probability=tornado_prob,
            no_tornado_probability=no_tornado_prob,
            confidence=confidence * 100,  # Convert to percentage
            prediction="tornado" if prediction_idx == 1 else "no_tornado",
            storm_count=storm_count,
            primary_storm_features=primary_features,
            risk_level=risk_level
        )
        
        # Add to history
        self.history.append(assessment)
        if len(self.history) > self.max_history_size:
            self.history.pop(0)
        
        return assessment
    
    def _segment_storms(
        self,
        reflectivities: np.ndarray,
        velocities: np.ndarray,
        azimuths: np.ndarray,
        range_gates: np.ndarray,
        min_reflectivity: float = 20.0,  # dBZ
        min_cluster_size: int = 10
    ) -> List[np.ndarray]:
        """
        Segment storms using DBSCAN clustering on reflectivity filter.
        
        Args:
            reflectivities: 2D reflectivity field (azimuths × range gates)
            velocities: 2D velocity field
            azimuths: 1D azimuth angles
            range_gates: 1D range distances
            min_reflectivity: Minimum dBZ for precipitation filter
            min_cluster_size: Minimum points per cluster
            
        Returns:
            List of storm cluster arrays (each with shape (n_points, 2))
        """
        from sklearn.cluster import DBSCAN
        
        # Create mask for precipitation (reflectivity > threshold)
        precip_mask = reflectivities > min_reflectivity
        
        # Get coordinates of all valid points
        azimuth_indices, range_indices = np.where(precip_mask)
        
        if len(azimuth_indices) == 0:
            return []
        
        # Convert to physical coordinates
        x_coords = range_gates[range_indices] * np.sin(np.radians(azimuths[azimuth_indices]))
        y_coords = range_gates[range_indices] * np.cos(np.radians(azimuths[azimuth_indices]))
        
        points = np.column_stack([x_coords, y_coords])
        
        # Apply DBSCAN clustering
        dbscan = DBSCAN(eps=5.0, min_samples=min_cluster_size)  # 5 km epsilon
        labels = dbscan.fit_predict(points)
        
        # Extract unique clusters
        unique_labels = set(labels)
        if -1 in unique_labels:  # Remove noise label
            unique_labels.remove(-1)
        
        clusters = []
        for label in unique_labels:
            cluster_mask = labels == label
            cluster_points = np.column_stack([azimuth_indices[cluster_mask], range_indices[cluster_mask]])
            clusters.append(cluster_points)
        
        return clusters
    
    def _calculate_risk_level(self, probability: float, confidence: float) -> str:
        """
        Calculate risk level based on probability and confidence.
        
        Risk levels:
        - LOW: < 30% probability
        - MEDIUM: 30-60% probability
        - HIGH: 60-85% probability
        - CRITICAL: > 85% probability with > 85% confidence
        """
        if confidence < 70:
            return "LOW"  # Low confidence predictions are uncertain
        
        if probability < 0.3:
            return "LOW"
        elif probability < 0.6:
            return "MEDIUM"
        elif probability < 0.85:
            return "HIGH"
        else:
            return "CRITICAL"
    
    def get_temporal_trend(self) -> Optional[str]:
        """
        Analyze temporal trend in risk assessments.
        
        Returns:
            "increasing", "decreasing", "stable", or None if insufficient history
        """
        if len(self.history) < 2:
            return None
        
        # Get tornado probabilities from history
        probs = [a.tornado_probability for a in self.history]
        
        # Simple trend analysis
        if len(probs) < 3:
            return "increasing" if probs[-1] > probs[0] else "decreasing"
        
        # Linear regression for trend
        x = np.arange(len(probs))
        slope = np.polyfit(x, probs, 1)[0]
        
        if slope > 0.05:
            return "increasing"
        elif slope < -0.05:
            return "decreasing"
        else:
            return "stable"
    
    def export_results(self, output_path: str, assessments: Optional[List[RiskAssessment]] = None):
        """
        Export risk assessments to JSON file.
        
        Args:
            output_path: Path for JSON output
            assessments: List of assessments to export (defaults to history)
        """
        if assessments is None:
            assessments = self.history
        
        export_data = {
            'export_time': datetime.now().isoformat(),
            'total_assessments': len(assessments),
            'assessments': [a.to_dict() for a in assessments]
        }
        
        with open(output_path, 'w') as f:
            json.dump(export_data, f, indent=2)
    
    def clear_history(self):
        """Clear temporal history."""
        self.history = []
