"""
Storm segmentation using DBSCAN clustering.

Identifies individual storm cells in radar imagery based on reflectivity and velocity thresholds.
"""

import numpy as np
from sklearn.cluster import DBSCAN
from typing import List, Dict, Optional, Tuple
from .models import StormSegment


class StormSegmenter:
    """
    Segments radar imagery into individual storm cells using DBSCAN clustering.
    
    Uses density-based clustering to identify contiguous regions of high reflectivity
    and/or strong velocity, assigning each storm a unique ID.
    """
    
    def __init__(
        self,
        reflectivity_threshold: float = 30.0,    # dBZ threshold for storm detection
        velocity_threshold: float = 20.0,        # m/s threshold for velocity-based detection
        dbscan_eps: float = 15.0,                # Maximum distance between cluster points
        dbscan_min_samples: int = 10,            # Minimum points to form a cluster
        min_area: int = 50                       # Minimum storm area in pixels
    ):
        """
        Initialize storm segmenter.
        
        Args:
            reflectivity_threshold: Minimum reflectivity (dBZ) to consider as storm
            velocity_threshold: Minimum velocity magnitude (m/s) for detection
            dbscan_eps: DBSCAN neighborhood radius (in pixels)
            dbscan_min_samples: Minimum points to form a dense region
            min_area: Minimum storm size to retain (filter noise)
        """
        self.reflectivity_threshold = reflectivity_threshold
        self.velocity_threshold = velocity_threshold
        self.dbscan_eps = dbscan_eps
        self.dbscan_min_samples = dbscan_min_samples
        self.min_area = min_area
        
        self._storm_id_counter = 0
    
    def segment(
        self,
        reflectivity: np.ndarray,
        velocity: np.ndarray,
        timestamp: Optional[float] = None,
        radar_file: Optional[str] = None
    ) -> List[StormSegment]:
        """
        Segment radar data into individual storm cells.
        
        Args:
            reflectivity: 2D array (256×256) of reflectivity values (dBZ)
            velocity: 2D array (256×256) of velocity values (m/s)
            timestamp: Optional scan timestamp
            radar_file: Optional source file path
            
        Returns:
            List of StormSegment objects, one per detected storm
        """
        # Step 1: Create activation mask
        mask = self._create_activation_mask(reflectivity, velocity)
        
        # Step 2: Get coordinates of active pixels
        active_coords = self._get_active_coordinates(mask)
        
        if len(active_coords) == 0:
            return []
        
        # Step 3: Apply DBSCAN clustering
        clusters = self._cluster_storms(active_coords)
        
        # Step 4: Extract storm segments from clusters
        segments = self._extract_segments(
            clusters, active_coords, mask, reflectivity, velocity, timestamp, radar_file
        )
        
        return segments
    
    def _create_activation_mask(
        self,
        reflectivity: np.ndarray,
        velocity: np.ndarray
    ) -> np.ndarray:
        """
        Create binary mask of active storm regions.
        
        Strategy:
        1. Primary filter: Reflectivity > threshold (must have precipitation)
        2. Secondary check: Within reflectivity-active regions, verify velocity patterns
           exist (not just noise/jitter)
        
        This prevents false positives from velocity jitter without precipitation,
        while ensuring we detect actual storm cells.
        """
        # Step 1: Primary filter - must have precipitation
        reflectivity_active = reflectivity > self.reflectivity_threshold
        
        if not np.any(reflectivity_active):
            return np.zeros_like(reflectivity, dtype=np.bool_)
        
        # Step 2: Check velocity patterns within precipitating regions
        # Get indices where reflectivity is active
        ref_y, ref_x = np.where(reflectivity_active)
        
        # Check if there's meaningful velocity in these regions
        velocity_in_ref = np.abs(velocity[ref_y, ref_x])
        has_meaningful_velocity = np.any(velocity_in_ref > self.velocity_threshold)
        
        # Step 3: Create mask based on conditions
        if has_meaningful_velocity:
            # Both precipitation AND velocity present - use AND condition
            # But use a LOWER velocity threshold to avoid being too strict
            velocity_active = np.abs(velocity) > 5.0  # Lower threshold
            mask = reflectivity_active & velocity_active
        else:
            # No strong velocity detected - use reflectivity only
            # This catches precipitation-only storms (will be filtered by min_area later)
            mask = reflectivity_active
        
        # Final fallback if mask is too sparse (less than 10 pixels)
        if np.sum(mask) < 10:
            mask = reflectivity_active
        
        return mask.astype(np.bool_)
    
    def _get_active_coordinates(self, mask: np.ndarray) -> np.ndarray:
        """Extract (x, y) coordinates of all active pixels."""
        # Get indices where mask is True
        y_indices, x_indices = np.where(mask)
        
        # Stack into (N, 2) array of (x, y) coordinates
        coords = np.column_stack([x_indices, y_indices])
        
        return coords
    
    def _cluster_storms(self, coords: np.ndarray) -> np.ndarray:
        """
        Apply DBSCAN clustering to storm coordinates.
        
        Returns:
            Array of cluster labels (-1 for noise points)
        """
        db = DBSCAN(
            eps=self.dbscan_eps,
            min_samples=self.dbscan_min_samples,
            algorithm='auto'
        ).fit(coords)
        
        return db.labels_
    
    def _extract_segments(
        self,
        clusters: np.ndarray,
        coords: np.ndarray,
        mask: np.ndarray,
        reflectivity: np.ndarray,
        velocity: np.ndarray,
        timestamp: Optional[float],
        radar_file: Optional[str]
    ) -> List[StormSegment]:
        """
        Extract StormSegment objects from clustered data.
        """
        segments = []
        unique_labels = set(clusters)
        
        # Filter out noise points (label -1)
        unique_labels.discard(-1)
        
        for label in unique_labels:
            # Get coordinates for this cluster
            cluster_mask = clusters == label
            cluster_coords = coords[cluster_mask]
            
            # Calculate storm properties
            area = len(cluster_coords)
            if area < self.min_area:
                continue  # Skip small clusters (noise)
            
            # Calculate centroid
            centroid_x = np.mean(cluster_coords[:, 0])
            centroid_y = np.mean(cluster_coords[:, 1])
            centroid = (centroid_x, centroid_y)
            
            # Calculate bounding box
            x_coords = cluster_coords[:, 0]
            y_coords = cluster_coords[:, 1]
            bbox = (
                int(np.min(x_coords)),
                int(np.min(y_coords)),
                int(np.max(x_coords)),
                int(np.max(y_coords))
            )
            
            # Extract features
            features = self._extract_features(
                cluster_coords, mask, reflectivity, velocity
            )
            
            # Create storm-specific mask
            storm_mask = np.zeros_like(mask, dtype=np.bool_)
            storm_indices = np.where(clusters == label)
            storm_mask[coords[storm_indices][:, 1], coords[storm_indices][:, 0]] = True
            
            # Create segment - extract max_reflectivity and max_velocity from features
            segment = StormSegment(
                storm_id=self._storm_id_counter,
                centroid=centroid,
                bbox=bbox,
                area=area,
                max_reflectivity=features.get('max_reflectivity', 0.0),
                max_velocity=features.get('max_velocity', 0.0),
                features=features,
                mask=storm_mask.copy(),
                timestamp=timestamp,
                radar_file=radar_file
            )
            
            segments.append(segment)
            self._storm_id_counter += 1
        
        return segments
    
    def _extract_features(
        self,
        coords: np.ndarray,
        mask: np.ndarray,
        reflectivity: np.ndarray,
        velocity: np.ndarray
    ) -> Dict[str, float]:
        """
        Extract statistical features for a storm segment.
        """
        # Extract values at storm coordinates
        y_coords = coords[:, 1].astype(int)
        x_coords = coords[:, 0].astype(int)
        
        reflectivity_values = reflectivity[y_coords, x_coords]
        velocity_values = velocity[y_coords, x_coords]
        
        features = {
            'mean_reflectivity': float(np.mean(reflectivity_values)),
            'max_reflectivity': float(np.max(reflectivity_values)),
            'min_reflectivity': float(np.min(reflectivity_values)),
            'std_reflectivity': float(np.std(reflectivity_values)),
            'mean_velocity': float(np.mean(velocity_values)),
            'max_velocity': float(np.max(np.abs(velocity_values))),
            'min_velocity': float(np.min(velocity_values)),
            'velocity_spread': float(np.max(velocity_values) - np.min(velocity_values)),
        }
        
        return features
