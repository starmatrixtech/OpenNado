"""
Spatial Coherence Filters for Tornado Detection

This module implements spatial coherence checks to reduce false positives by requiring
velocity couplets to be spatially localized (within specific azimuth and range windows).

Key Concepts:
- Velocity couplets must be within 15-20° azimuth window
- Velocity couplets must be within 10-15 km range gate window
- Prevents global min/max velocity detection that causes false positives

Usage:
    from evaluation.spatial_filters import SpatialCoherenceFilter
    
    filter = SpatialCoherenceFilter(azimuth_window=20, range_window=15)
    is_coherent, metrics = filter.check_couplet(azimuths, velocities, couplet_data)
"""

from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List
import numpy as np


@dataclass
class SpatialCoupletMetrics:
    """Metrics for spatial couplet analysis"""
    is_coherent: bool
    azimuth_span: float  # Degrees
    range_span: float  # km
    velocity_difference: float  # m/s
    center_azimuth: float  # Degrees
    center_range: float  # km
    local_velocity_variance: float  # m/s
    global_velocity_variance: float  # m/s


class SpatialCoherenceFilter:
    """
    Filter velocity couplets based on spatial coherence requirements
    
    A valid tornado signature should have:
    - Positive and negative velocities within a small azimuth window (< 20°)
    - Positive and negative velocities within a small range window (< 15 km)
    - High local velocity gradient
    """
    
    def __init__(self, 
                 azimuth_window: float = 20.0,
                 range_window: float = 15.0,
                 min_velocity_diff: float = 20.0):
        """
        Args:
            azimuth_window: Maximum azimuth span for couplet (degrees)
            range_window: Maximum range span for couplet (km)
            min_velocity_diff: Minimum velocity difference to consider (m/s)
        """
        self.azimuth_window = azimuth_window
        self.range_window = range_window
        self.min_velocity_diff = min_velocity_diff
    
    def check_couplet(self,
                     azimuths: np.ndarray,
                     velocities: np.ndarray,
                     couplet_data: Dict) -> Tuple[bool, SpatialCoupletMetrics]:
        """
        Check if detected couplet meets spatial coherence requirements
        
        Args:
            azimuths: Array of azimuth angles (degrees)
            velocities: Array of velocities (m/s)
            couplet_data: Dictionary with couplet analysis results containing:
                - 'positive_azimuth': Azimuth of positive velocity
                - 'negative_azimuth': Azimuth of negative velocity
                - 'positive_range': Range of positive velocity
                - 'negative_range': Range of negative velocity
                - 'positive_velocity': Maximum positive velocity
                - 'negative_velocity': Minimum negative velocity
                - 'velocity_difference': Difference between positive and negative
                
        Returns:
            Tuple of (is_coherent, metrics)
        """
        # Extract couplet data
        pos_az = couplet_data.get('positive_azimuth', 0.0)
        neg_az = couplet_data.get('negative_azimuth', 0.0)
        pos_range = couplet_data.get('positive_range', 0.0)
        neg_range = couplet_data.get('negative_range', 0.0)
        pos_vel = couplet_data.get('positive_velocity', 0.0)
        neg_vel = couplet_data.get('negative_velocity', 0.0)
        vel_diff = couplet_data.get('velocity_difference', 0.0)
        
        # Calculate spans
        azimuth_span = self._calculate_angular_distance(pos_az, neg_az)
        range_span = abs(pos_range - neg_range)
        
        # Calculate center positions
        center_az = (pos_az + neg_az) / 2.0
        center_range = (pos_range + neg_range) / 2.0
        
        # Calculate local velocity variance (around couplet region)
        local_var = self._calculate_local_variance(
            azimuths, velocities, center_az, center_range, 
            self.azimuth_window / 2, self.range_window / 2
        )
        
        # Calculate global velocity variance
        global_var = np.var(velocities[~np.isnan(velocities)]) if np.any(~np.isnan(velocities)) else 0.0
        
        # Check coherence criteria
        is_coherent = (
            azimuth_span <= self.azimuth_window and
            range_span <= self.range_window and
            vel_diff >= self.min_velocity_diff
        )
        
        metrics = SpatialCoupletMetrics(
            is_coherent=is_coherent,
            azimuth_span=azimuth_span,
            range_span=range_span,
            velocity_difference=vel_diff,
            center_azimuth=center_az,
            center_range=center_range,
            local_velocity_variance=local_var,
            global_velocity_variance=global_var
        )
        
        return is_coherent, metrics
    
    def _calculate_angular_distance(self, angle1: float, angle2: float) -> float:
        """Calculate shortest angular distance between two angles (0-360°)"""
        distance = abs(angle1 - angle2)
        if distance > 180:
            distance = 360 - distance
        return distance
    
    def _calculate_local_variance(self,
                                  azimuths: np.ndarray,
                                  velocities: np.ndarray,
                                  center_az: float,
                                  center_range: float,
                                  az_threshold: float,
                                  range_threshold: float) -> float:
        """Calculate variance of velocities in local region around couplet"""
        # Create mask for local region
        az_distances = np.array([
            self._calculate_angular_distance(a, center_az) 
            for a in azimuths
        ])
        
        range_distances = np.abs(azimuths - center_range)  # Simplified
        
        # Get velocities in local region
        local_mask = (az_distances <= az_threshold)  # & (range_distances <= range_threshold)
        local_velocities = velocities[local_mask]
        
        # Remove NaN values
        local_velocities = local_velocities[~np.isnan(local_velocities)]
        
        if len(local_velocities) < 2:
            return 0.0
        
        return np.var(local_velocities)
    
    def get_filter_params(self) -> Dict:
        """Get current filter parameters"""
        return {
            'azimuth_window': self.azimuth_window,
            'range_window': self.range_window,
            'min_velocity_diff': self.min_velocity_diff
        }
    
    def set_filter_params(self, 
                         azimuth_window: Optional[float] = None,
                         range_window: Optional[float] = None,
                         min_velocity_diff: Optional[float] = None):
        """Update filter parameters"""
        if azimuth_window is not None:
            self.azimuth_window = azimuth_window
        if range_window is not None:
            self.range_window = range_window
        if min_velocity_diff is not None:
            self.min_velocity_diff = min_velocity_diff


class AdaptiveSpatialFilter(SpatialCoherenceFilter):
    """
    Adaptive spatial filter that adjusts thresholds based on radar coverage
    
    Uses different parameters for different range gates:
    - Near range (< 50 km): Tighter azimuth window (10-15°)
    - Mid range (50-100 km): Medium azimuth window (15-20°)
    - Far range (> 100 km): Wider azimuth window (20-30°)
    """
    
    def __init__(self,
                 near_range_azimuth: float = 15.0,
                 mid_range_azimuth: float = 20.0,
                 far_range_azimuth: float = 30.0,
                 range_threshold: float = 50.0):
        """
        Args:
            near_range_azimuth: Azimuth window for near range (< range_threshold km)
            mid_range_azimuth: Azimuth window for mid range (50-100 km)
            far_range_azimuth: Azimuth window for far range (> 100 km)
            range_threshold: Distance threshold for near/mid range boundary
        """
        super().__init__(azimuth_window=near_range_azimuth, range_window=15.0)
        self.near_range_azimuth = near_range_azimuth
        self.mid_range_azimuth = mid_range_azimuth
        self.far_range_azimuth = far_range_azimuth
        self.range_threshold = range_threshold
    
    def check_couplet(self,
                     azimuths: np.ndarray,
                     velocities: np.ndarray,
                     couplet_data: Dict) -> Tuple[bool, SpatialCoupletMetrics]:
        """Check couplet with adaptive azimuth window based on range"""
        # Get couplet range
        couplet_range = couplet_data.get('positive_range', 0.0)
        if couplet_range == 0.0:
            couplet_range = couplet_data.get('negative_range', 0.0)
        
        # Select appropriate azimuth window
        if couplet_range < self.range_threshold:
            self.azimuth_window = self.near_range_azimuth
        elif couplet_range < 2 * self.range_threshold:
            self.azimuth_window = self.mid_range_azimuth
        else:
            self.azimuth_window = self.far_range_azimuth
        
        # Run standard check with adaptive window
        return super().check_couplet(azimuths, velocities, couplet_data)


def apply_spatial_filter_to_results(
    results: List[Dict],
    filter_config: Dict
) -> List[Dict]:
    """
    Apply spatial coherence filter to detection results
    
    Args:
        results: List of detection results with couplet data
        filter_config: Spatial filter configuration
        
    Returns:
        Filtered results with coherence status added
    """
    spatial_filter = SpatialCoherenceFilter(**filter_config)
    
    filtered_results = []
    for result in results:
        azimuths = result.get('azimuths', np.array([]))
        velocities = result.get('velocities', np.array([]))
        couplet_data = result.get('couplet', {})
        
        is_coherent, metrics = spatial_filter.check_couplet(
            azimuths, velocities, couplet_data
        )
        
        # Add coherence status to result
        result['spatial_coherence'] = is_coherent
        result['spatial_metrics'] = {
            'azimuth_span': metrics.azimuth_span,
            'range_span': metrics.range_span,
            'center_azimuth': metrics.center_azimuth,
            'center_range': metrics.center_range
        }
        
        filtered_results.append(result)
    
    return filtered_results
