"""
Storm segmentation and tracking data models.

Defines core data structures for storm segments and tracks with enhanced
support for 1-hour temporal windows and motion prediction.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class StormSegment:
    """Represents a single storm cell identified in radar imagery."""
    
    storm_id: int                    # Unique identifier for this storm
    centroid: Tuple[float, float]    # (y, x) pixel coordinates
    bbox: Tuple[int, int, int, int]  # (y_min, x_min, y_max, x_max)
    area: int                        # Number of pixels in storm
    max_reflectivity: float = 0.0    # Maximum reflectivity (dBZ)
    max_velocity: float = 0.0        # Maximum velocity (m/s)
    velocity_vector: Tuple[float, float] = (0.0, 0.0)  # (vx, vy) in m/s
    features: Dict[str, float] = field(default_factory=dict)  # Storm characteristics
    mask: Optional[np.ndarray] = None  # Boolean array marking storm region
    timestamp: Optional[float] = None  # Scan timestamp (Unix time)
    radar_file: Optional[str] = None   # Source radar file path
    
    def get_centroid_array(self) -> np.ndarray:
        """Return centroid as numpy array."""
        return np.array(self.centroid)
    
    def get_bbox_array(self) -> np.ndarray:
        """Return bounding box as numpy array."""
        return np.array(self.bbox)
    
    @property
    def aspect_ratio(self) -> float:
        """Calculate storm aspect ratio (width/height)."""
        width = self.bbox[3] - self.bbox[1]
        height = self.bbox[2] - self.bbox[0]
        return width / height if height > 0 else 0.0
    
    @property
    def extent(self) -> float:
        """Calculate storm extent (area / bounding box area)."""
        bbox_area = (self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1])
        return self.area / bbox_area if bbox_area > 0 else 0.0


@dataclass
class StormTrack:
    """Represents a tracked storm across multiple scans with enhanced motion tracking."""
    
    track_id: int                          # Unique track identifier
    segment_history: List[StormSegment] = field(default_factory=list)  # List of StormSegment objects
    first_seen_scan: int = 0
    last_seen_scan: int = 0
    total_scans: int = 0
    is_active: bool = True
    
    # Motion metrics
    velocity_magnitude: Optional[float] = None  # m/s
    velocity_direction: Optional[float] = None  # degrees (from north, clockwise)
    displacement_pixels: Optional[Tuple[float, float]] = None  # (x, y)
    acceleration: Optional[float] = None  # m/s²
    
    # Predicted position (for 1-hour windows)
    predicted_centroid: Optional[Tuple[float, float]] = None
    prediction_uncertainty: float = 0.0
    
    # Lifetime metrics
    total_lifetime_seconds: float = 0.0
    average_velocity: float = 0.0
    trajectory_points: List[Tuple[float, float]] = field(default_factory=list)  # [(x, y)]
    
    # Feature evolution
    reflectivity_trend: Optional[float] = None  # dBZ per minute
    velocity_trend: Optional[float] = None  # m/s per minute
    area_trend: Optional[float] = None  # pixels per minute
    
    # Optional metadata
    risk_scores: List[float] = field(default_factory=list)
    
    def get_centroid_sequence(self) -> np.ndarray:
        """Return centroid sequence as numpy array."""
        return np.array([s.centroid for s in self.segment_history])
    
    def get_velocity_vectors(self) -> List[Tuple[float, float]]:
        """Return motion vectors (displacement between consecutive centroids)."""
        if len(self.segment_history) < 2:
            return []
        
        centroids = self.get_centroid_sequence()
        motion_vectors = []
        for i in range(1, len(centroids)):
            # Motion vector from previous to current position
            motion = centroids[i] - centroids[i-1]
            motion_vectors.append(tuple(motion))
        
        return motion_vectors
    
    def get_velocity_sequence(self) -> List[float]:
        """Return velocity magnitude sequence."""
        return [s.max_velocity for s in self.segment_history]
    
    def get_reflectivity_sequence(self) -> List[float]:
        """Return reflectivity sequence."""
        return [s.max_reflectivity for s in self.segment_history]
    
    def get_area_sequence(self) -> List[int]:
        """Return area sequence."""
        return [s.area for s in self.segment_history]
    
    @property
    def average_speed(self) -> float:
        """Calculate average storm speed (m/s)."""
        return self.average_velocity
    
    @property
    def direction_change(self) -> float:
        """Calculate total direction change (degrees)."""
        if len(self.trajectory_points) < 2:
            return 0.0
        
        directions = []
        for i in range(1, len(self.trajectory_points)):
            prev_point = np.array(self.trajectory_points[i-1])
            curr_point = np.array(self.trajectory_points[i])
            direction = np.degrees(np.arctan2(curr_point[1] - prev_point[1], 
                                              curr_point[0] - prev_point[0]))
            directions.append(direction)
        
        # Calculate total direction change
        if len(directions) < 2:
            return 0.0
        
        total_change = 0.0
        for i in range(1, len(directions)):
            diff = directions[i] - directions[i-1]
            # Normalize to [-180, 180]
            while diff > 180:
                diff -= 360
            while diff < -180:
                diff += 360
            total_change += abs(diff)
        
        return total_change
    
    @property
    def is_stationary(self) -> bool:
        """Check if storm is essentially stationary."""
        if self.velocity_magnitude is None:
            return True
        return self.velocity_magnitude < 5.0  # <5 m/s considered stationary
