"""
Temporal feature extractors for storm evolution analysis.

Extracts sophisticated temporal features from storm tracks to identify
pre-tornado signatures and evolution patterns.
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from ..segmentation.models import StormTrack


class TemporalFeatureExtractor:
    """
    Extracts temporal features from storm track evolution.
    
    Computes rates of change, trends, and patterns that indicate
    pre-tornado conditions.
    """
    
    def __init__(self, scan_interval_seconds: float = 300.0):
        """
        Initialize feature extractor.
        
        Args:
            scan_interval_seconds: Expected time between scans (default: 5 min)
        """
        self.scan_interval = scan_interval_seconds
    
    def extract_all_features(self, track: StormTrack) -> Dict[str, float]:
        """
        Extract all temporal features from a storm track.
        
        Args:
            track: StormTrack with evolution history
            
        Returns:
            Dictionary with temporal features:
            - 'reflectivity_trend': Rate of reflectivity change (dBZ/min)
            - 'velocity_trend': Rate of velocity change (m/s/min)
            - 'area_trend': Rate of area change (%/min)
            - 'acceleration': Storm acceleration (pixels/min)
            - 'direction_stability': How stable motion direction is (0-1)
            - 'speed_variability': How variable speed is (std dev)
            - 'intensification_rate': Peak intensification rate (dBZ/min)
            - 'rotation_rate': Peak rotation strengthening (m/s/min)
            - 'morphology_change': Area/shape change rate (%/min)
            - 'risk_indicators': Summary of high-risk patterns
        """
        if len(track.segment_history) < 2:
            return self._empty_features()
        
        # Extract time series
        features_dict = self._extract_feature_dict(track)
        
        # Calculate trends
        features = {
            'reflectivity_trend': self._calculate_trend(
                features_dict['reflectivity'],
                features_dict['time_delta_minutes']
            ),
            'velocity_trend': self._calculate_trend(
                features_dict['velocity'],
                features_dict['time_delta_minutes']
            ),
            'area_trend': self._calculate_percent_change(
                features_dict['area'],
                features_dict['time_delta_minutes']
            ),
            'acceleration': self._calculate_acceleration(track),
            'direction_stability': self._calculate_direction_stability(track),
            'speed_variability': self._calculate_speed_variability(track),
            'intensification_rate': self._calculate_peak_intensification(
                features_dict['reflectivity'],
                features_dict['time_delta_minutes']
            ),
            'rotation_rate': self._calculate_peak_rotation_change(
                features_dict['velocity'],
                features_dict['time_delta_minutes']
            ),
            'morphology_change': self._calculate_morphology_change(track),
        }
        
        # NEW: Detect rapid buildup pattern
        features['risk_progression_rate'] = self._calculate_risk_progression_rate(track)
        features['rapid_buildup_detected'] = features['risk_progression_rate'] > 0.05  # Threshold for rapid buildup
        
        # Identify risk patterns using computed features
        features['risk_indicators'] = self._identify_risk_patterns(features, track)
        
        return features
    
    def _extract_feature_dict(self, track: StormTrack) -> Dict[str, any]:
        """Extract feature time series from track."""
        history = track.segment_history
        
        # Extract time series from segments
        reflectivity = [s.max_reflectivity if hasattr(s, 'max_reflectivity') else 0 for s in history]
        velocity = [s.max_velocity if hasattr(s, 'max_velocity') else 0 for s in history]
        area = [s.area if hasattr(s, 'area') else 0 for s in history]
        
        # Calculate time deltas (in minutes)
        # Handle both dict and StormSegment objects
        timestamps = []
        for f in history:
            if isinstance(f, dict):
                timestamps.append(f.get('timestamp', 0))
            elif hasattr(f, 'timestamp'):
                timestamps.append(f.timestamp if f.timestamp is not None else 0)
            else:
                timestamps.append(0)
        
        if len(timestamps) >= 2 and timestamps[-1] > timestamps[0]:
            time_delta = (timestamps[-1] - timestamps[0]) / 60.0
            time_delta_minutes = np.linspace(0, time_delta, len(history))
        else:
            # Assume regular intervals
            time_delta_minutes = np.arange(len(history)) * (self.scan_interval / 60.0)
        
        return {
            'reflectivity': np.array(reflectivity),
            'velocity': np.array(velocity),
            'area': np.array(area),
            'time_delta_minutes': time_delta_minutes,
            'timestamps': timestamps,
        }
    
    def _calculate_trend(self, values: np.ndarray, time_delta: np.ndarray) -> float:
        """Calculate linear trend (rate of change per minute)."""
        if len(values) < 2 or np.all(values == 0):
            return 0.0
        
        try:
            # Linear regression: y = mx + b
            # Return slope (m) in units per minute
            if len(time_delta) == len(values):
                coeffs = np.polyfit(time_delta, values, 1)
                return coeffs[0]  # Slope
            else:
                return 0.0
        except:
            return 0.0
    
    def _calculate_percent_change(self, values: np.ndarray, time_delta: np.ndarray) -> float:
        """Calculate percent change per minute."""
        if len(values) < 2 or values[0] == 0:
            return 0.0
        
        try:
            total_change = (values[-1] - values[0]) / abs(values[0])
            total_time = time_delta[-1] if len(time_delta) > 0 else 1.0
            if total_time > 0:
                return (total_change / total_time) * 100.0  # %/min
            return 0.0
        except:
            return 0.0
    
    def _calculate_acceleration(self, track: StormTrack) -> float:
        """Calculate storm acceleration (pixels/min^2)."""
        # Get displacement sequence from segment history
        if len(track.segment_history) < 3:
            return 0.0
        
        # Get centroids and calculate displacements
        centroids = track.get_centroid_sequence()
        if len(centroids) < 3:
            return 0.0
        
        # Calculate displacements between consecutive scans
        displacements = []
        for i in range(1, len(centroids)):
            disp = np.diff(centroids[i-1:i+1], axis=0)[0]
            displacements.append(np.sqrt(disp[0]**2 + disp[1]**2))
        
        if len(displacements) < 2:
            return 0.0
        
        # Calculate acceleration (change in speed)
        speed_changes = np.diff(displacements)
        if len(speed_changes) < 2:
            return 0.0
        
        # Average acceleration (pixels/min^2)
        accel = np.mean(np.abs(speed_changes)) / (self.scan_interval / 60.0)
        return float(accel)
    
    def _calculate_direction_stability(self, track: StormTrack) -> float:
        """
        Calculate motion direction stability (0-1, where 1 = very stable).
        
        Returns:
            Direction stability score (1.0 = constant direction, 0.0 = highly variable)
        """
        velocities = track.get_velocity_vectors()
        if len(velocities) < 3:
            return 1.0  # Not enough data, assume stable
        
        # Calculate directions
        directions = []
        for vx, vy in velocities:
            angle = np.degrees(np.arctan2(vy, vx))
            directions.append(angle)
        
        # Calculate direction changes
        direction_changes = []
        for i in range(1, len(directions)):
            diff = directions[i] - directions[i-1]
            # Normalize to [-180, 180]
            while diff > 180:
                diff -= 360
            while diff < -180:
                diff += 360
            direction_changes.append(abs(diff))
        
        # Stability = 1 - (average change / 180)
        avg_change = np.mean(direction_changes)
        stability = max(0.0, 1.0 - (avg_change / 180.0))
        return float(stability)
    
    def _calculate_speed_variability(self, track: StormTrack) -> float:
        """Calculate speed variability (standard deviation)."""
        velocities = track.get_velocity_vectors()
        if len(velocities) < 2:
            return 0.0
        
        speeds = [np.sqrt(vx**2 + vy**2) for vx, vy in velocities]
        return float(np.std(speeds))
    
    def _calculate_peak_intensification(self, reflectivity: np.ndarray, 
                                        time_delta: np.ndarray) -> float:
        """Calculate peak intensification rate (dBZ/min)."""
        if len(reflectivity) < 2:
            return 0.0
        
        # Calculate rates of change
        changes = np.diff(reflectivity)
        times = np.diff(time_delta)
        
        if len(times) == 0 or np.all(times == 0):
            return 0.0
        
        rates = changes / times
        peak_rate = np.max(rates)
        return float(peak_rate)
    
    def _calculate_peak_rotation_change(self, velocity: np.ndarray,
                                        time_delta: np.ndarray) -> float:
        """Calculate peak rotation strengthening rate (m/s/min)."""
        if len(velocity) < 2:
            return 0.0
        
        # Calculate rates of change
        changes = np.diff(velocity)
        times = np.diff(time_delta)
        
        if len(times) == 0 or np.all(times == 0):
            return 0.0
        
        rates = changes / times
        peak_rate = np.max(rates)
        return float(peak_rate)
    
    def _calculate_morphology_change(self, track: StormTrack) -> float:
        """Calculate morphology change rate (%/min)."""
        history = track.segment_history
        if len(history) < 3:
            return 0.0
        
        # Get area sequence from segments
        areas = []
        for s in history:
            if isinstance(s, dict):
                areas.append(s.get('area', 0))
            else:
                areas.append(getattr(s, 'area', 0))
        
        if len(areas) < 3 or areas[-2] == 0:
            return 0.0
        
        # Recent change (last 2 scans)
        recent_change = (areas[-1] - areas[-2]) / abs(areas[-2])
        
        # Normalize to per-minute rate
        time_delta = self.scan_interval / 60.0
        if time_delta > 0:
            return float((recent_change / time_delta) * 100.0)
        return 0.0
    
    def _identify_risk_patterns(self, features: Dict, track: StormTrack) -> Dict[str, bool]:
        """Identify high-risk patterns in temporal features."""
        risk_indicators = {
            'rapid_intensification': False,
            'rotation_acceleration': False,
            'motion_instability': False,
            'morphology_tightening': False,
            'stationary_transition': False,
        }
        
        # Rapid intensification (>5 dBZ/min)
        if features['intensification_rate'] > 5.0:
            risk_indicators['rapid_intensification'] = True
        
        # Rotation acceleration (>3 m/s/min)
        if features['rotation_rate'] > 3.0:
            risk_indicators['rotation_acceleration'] = True
        
        # Motion instability (direction changes >45°)
        if features['direction_stability'] < 0.7:
            risk_indicators['motion_instability'] = True
        
        # Morphology tightening (area decreasing >10%/min)
        if features['morphology_change'] < -10.0:
            risk_indicators['morphology_tightening'] = True
        
        # Stationary transition (storm slowing down significantly)
        velocities = track.get_velocity_vectors()
        speeds = [np.sqrt(vx**2 + vy**2) for vx, vy in velocities]
        if len(speeds) >= 3:
            avg_speed = np.mean(speeds[:-1])
            if avg_speed > 10 and speeds[-1] < avg_speed * 0.5:
                risk_indicators['stationary_transition'] = True
        
        return risk_indicators
    
    def _calculate_risk_progression_rate(self, track: StormTrack) -> float:
        """
        Calculate the rate at which risk score increases over time.
        
        This detects rapid buildup patterns where risk escalates quickly
        (like in Joplin 2011 tornado).
        
        Returns:
            Risk progression rate (risk units per scan)
        """
        # Need at least 3 points to calculate meaningful slope
        if len(track.segment_history) < 3:
            return 0.0
        
        # Get risk scores for each scan (we need to recompute them)
        # For now, use a proxy: max velocity change + reflectivity change
        history = track.segment_history
        
        # Calculate total change in key metrics
        if len(history) < 2:
            return 0.0
        
        first = history[0]
        last = history[-1]
        
        # Get velocity and reflectivity changes
        vel_change = abs(last.max_velocity - first.max_velocity) if hasattr(first, 'max_velocity') else 0
        ref_change = abs(last.max_reflectivity - first.max_reflectivity) if hasattr(first, 'max_reflectivity') else 0
        
        # Calculate time span in scans
        num_scans = len(history)
        if num_scans < 2:
            return 0.0
        
        # Combined change rate (normalized)
        total_change = (vel_change / 10.0) + (ref_change / 10.0)  # Normalize to ~0-1 range
        progression_rate = total_change / num_scans
        
        return float(progression_rate)
    
    def _empty_features(self) -> Dict[str, float]:
        """Return empty feature dictionary for tracks with insufficient history."""
        return {
            'reflectivity_trend': 0.0,
            'velocity_trend': 0.0,
            'area_trend': 0.0,
            'acceleration': 0.0,
            'direction_stability': 1.0,
            'speed_variability': 0.0,
            'intensification_rate': 0.0,
            'rotation_rate': 0.0,
            'morphology_change': 0.0,
            'risk_progression_rate': 0.0,
            'rapid_buildup_detected': False,
            'risk_indicators': {},
        }


def extract_temporal_features_batch(tracks: List[StormTrack]) -> List[Dict[str, float]]:
    """
    Extract temporal features from multiple storm tracks.
    
    Args:
        tracks: List of StormTrack objects
        
    Returns:
        List of feature dictionaries, one per track
    """
    extractor = TemporalFeatureExtractor()
    return [extractor.extract_all_features(track) for track in tracks]
