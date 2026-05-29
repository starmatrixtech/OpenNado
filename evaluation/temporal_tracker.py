"""
Temporal Persistence Tracking for Tornado Detection

This module implements temporal persistence checks to reduce false positives by requiring
velocity couplets to persist across multiple consecutive scans.

Key Concepts:
- Tornado signatures should persist for 3+ consecutive scans
- Scan-to-scan correlation of couplet position and strength
- Reduces transient noise/false detections

Usage:
    from evaluation.temporal_tracker import TemporalPersistenceTracker
    
    tracker = TemporalPersistenceTracker(min_scans=3, position_tolerance=10.0)
    tracker.add_scan(scan_data)
    is_persistent, metrics = tracker.check_persistence()
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional, List
import numpy as np
from collections import deque
from datetime import datetime


@dataclass
class ScanData:
    """Single scan detection data"""
    timestamp: str
    azimuths: np.ndarray
    velocities: np.ndarray
    couplet_detected: bool
    positive_azimuth: float
    negative_azimuth: float
    positive_range: float
    negative_range: float
    velocity_difference: float
    confidence: float


@dataclass
class TemporalPersistenceMetrics:
    """Metrics for temporal persistence analysis"""
    is_persistent: bool
    scan_count: int
    consecutive_scans: int
    average_velocity_diff: float
    velocity_diff_std: float
    position_stability: float  # 0-1, how stable the couplet position is
    velocity_stability: float  # 0-1, how stable the velocity is
    detection_history: List[bool] = field(default_factory=list)


class TemporalPersistenceTracker:
    """
    Track detection persistence across multiple scans
    
    A valid tornado signature should:
    - Persist for at least min_scans consecutive scans
    - Show stable couplet position (azimuth/range)
    - Show consistent velocity difference
    """
    
    def __init__(self,
                 min_scans: int = 3,
                 position_tolerance: float = 15.0,
                 velocity_tolerance: float = 0.3):
        """
        Args:
            min_scans: Minimum consecutive scans required for persistence
            position_tolerance: Maximum position change between scans (degrees for azimuth, km for range)
            velocity_tolerance: Maximum velocity difference change between scans (normalized 0-1)
        """
        self.min_scans = min_scans
        self.position_tolerance = position_tolerance
        self.velocity_tolerance = velocity_tolerance
        
        # Scan history buffer
        self.scan_history: deque = deque(maxlen=20)
        self.detection_history: deque = deque(maxlen=20)
    
    def add_scan(self, 
                timestamp: str,
                azimuths: np.ndarray,
                velocities: np.ndarray,
                couplet_data: Dict,
                confidence: float = 0.0) -> ScanData:
        """
        Add a new scan to the tracking history
        
        Args:
            timestamp: Scan timestamp
            azimuths: Azimuth angles
            velocities: Velocity measurements
            couplet_data: Couplet analysis results
            confidence: Detection confidence score
            
        Returns:
            ScanData object with extracted information
        """
        # Extract couplet information
        couplet_detected = couplet_data.get('detected', False)
        pos_az = couplet_data.get('positive_azimuth', 0.0)
        neg_az = couplet_data.get('negative_azimuth', 0.0)
        pos_range = couplet_data.get('positive_range', 0.0)
        neg_range = couplet_data.get('negative_range', 0.0)
        vel_diff = couplet_data.get('velocity_difference', 0.0)
        
        scan_data = ScanData(
            timestamp=timestamp,
            azimuths=azimuths,
            velocities=velocities,
            couplet_detected=couplet_detected,
            positive_azimuth=pos_az,
            negative_azimuth=neg_az,
            positive_range=pos_range,
            negative_range=neg_range,
            velocity_difference=vel_diff,
            confidence=confidence
        )
        
        # Add to history
        self.scan_history.append(scan_data)
        self.detection_history.append(couplet_detected)
        
        return scan_data
    
    def check_persistence(self) -> Tuple[bool, TemporalPersistenceMetrics]:
        """
        Check if detections show temporal persistence
        
        Returns:
            Tuple of (is_persistent, metrics)
        """
        if len(self.scan_history) < self.min_scans:
            # Not enough scans to evaluate
            metrics = TemporalPersistenceMetrics(
                is_persistent=False,
                scan_count=len(self.scan_history),
                consecutive_scans=0,
                average_velocity_diff=0.0,
                velocity_diff_std=0.0,
                position_stability=0.0,
                velocity_stability=0.0,
                detection_history=list(self.detection_history)
            )
            return False, metrics
        
        # Get recent scans
        recent_scans = list(self.scan_history)[-self.min_scans:]
        recent_detections = list(self.detection_history)[-self.min_scans:]
        
        # Check if all recent scans have detections
        all_detected = all(recent_detections)
        
        if not all_detected:
            # Calculate longest consecutive streak
            consecutive = self._find_longest_consecutive(recent_detections)
        else:
            consecutive = self.min_scans
        
        # Calculate metrics if we have consecutive detections
        if consecutive >= self.min_scans:
            # Calculate velocity difference statistics
            vel_diffs = [s.velocity_difference for s in recent_scans]
            avg_vel_diff = np.mean(vel_diffs)
            std_vel_diff = np.std(vel_diffs)
            
            # Calculate position stability
            position_changes = []
            velocity_changes = []
            
            for i in range(1, len(recent_scans)):
                prev = recent_scans[i-1]
                curr = recent_scans[i]
                
                # Azimuth change
                az_change = self._calculate_angular_distance(
                    prev.positive_azimuth, curr.positive_azimuth
                )
                az_change += self._calculate_angular_distance(
                    prev.negative_azimuth, curr.negative_azimuth
                )
                position_changes.append(az_change)
                
                # Range change
                range_change = abs(prev.positive_range - curr.positive_range)
                range_change += abs(prev.negative_range - curr.negative_range)
                position_changes.append(range_change)
                
                # Velocity change (normalized)
                vel_change = abs(prev.velocity_difference - curr.velocity_difference) / 100.0
                velocity_changes.append(vel_change)
            
            # Calculate stability scores (higher = more stable)
            avg_position_change = np.mean(position_changes) if position_changes else 0.0
            avg_velocity_change = np.mean(velocity_changes) if velocity_changes else 0.0
            
            position_stability = max(0, 1.0 - (avg_position_change / self.position_tolerance))
            velocity_stability = max(0, 1.0 - (avg_velocity_change / self.velocity_tolerance))
            
            is_persistent = (
                consecutive >= self.min_scans and
                position_stability > 0.5 and
                velocity_stability > 0.5
            )
            
            metrics = TemporalPersistenceMetrics(
                is_persistent=is_persistent,
                scan_count=len(self.scan_history),
                consecutive_scans=consecutive,
                average_velocity_diff=avg_vel_diff,
                velocity_diff_std=std_vel_diff,
                position_stability=position_stability,
                velocity_stability=velocity_stability,
                detection_history=recent_detections
            )
        else:
            metrics = TemporalPersistenceMetrics(
                is_persistent=False,
                scan_count=len(self.scan_history),
                consecutive_scans=consecutive,
                average_velocity_diff=0.0,
                velocity_diff_std=0.0,
                position_stability=0.0,
                velocity_stability=0.0,
                detection_history=recent_detections
            )
        
        return is_persistent, metrics
    
    def _find_longest_consecutive(self, detections: List[bool]) -> int:
        """Find longest sequence of consecutive True detections"""
        max_consecutive = 0
        current_consecutive = 0
        
        for detected in detections:
            if detected:
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
            else:
                current_consecutive = 0
        
        return max_consecutive
    
    def _calculate_angular_distance(self, angle1: float, angle2: float) -> float:
        """Calculate shortest angular distance between two angles (0-360°)"""
        distance = abs(angle1 - angle2)
        if distance > 180:
            distance = 360 - distance
        return distance
    
    def reset(self):
        """Clear scan history"""
        self.scan_history.clear()
        self.detection_history.clear()
    
    def get_tracker_params(self) -> Dict:
        """Get current tracker parameters"""
        return {
            'min_scans': self.min_scans,
            'position_tolerance': self.position_tolerance,
            'velocity_tolerance': self.velocity_tolerance
        }
    
    def set_tracker_params(self,
                          min_scans: Optional[int] = None,
                          position_tolerance: Optional[float] = None,
                          velocity_tolerance: Optional[float] = None):
        """Update tracker parameters"""
        if min_scans is not None:
            self.min_scans = min_scans
        if position_tolerance is not None:
            self.position_tolerance = position_tolerance
        if velocity_tolerance is not None:
            self.velocity_tolerance = velocity_tolerance


class BatchTemporalTracker:
    """
    Track multiple events simultaneously for batch evaluation
    
    Maintains separate trackers for each event being processed
    """
    
    def __init__(self, min_scans: int = 3):
        self.min_scans = min_scans
        self.trackers: Dict[str, TemporalPersistenceTracker] = {}
    
    def get_tracker(self, event_id: str) -> TemporalPersistenceTracker:
        """Get or create tracker for specific event"""
        if event_id not in self.trackers:
            self.trackers[event_id] = TemporalPersistenceTracker(
                min_scans=self.min_scans
            )
        return self.trackers[event_id]
    
    def add_scan(self,
                event_id: str,
                timestamp: str,
                azimuths: np.ndarray,
                velocities: np.ndarray,
                couplet_data: Dict,
                confidence: float = 0.0):
        """Add scan to specific event tracker"""
        tracker = self.get_tracker(event_id)
        tracker.add_scan(timestamp, azimuths, velocities, couplet_data, confidence)
    
    def check_all_persistence(self) -> Dict[str, Tuple[bool, TemporalPersistenceMetrics]]:
        """Check persistence for all tracked events"""
        results = {}
        for event_id, tracker in self.trackers.items():
            is_persistent, metrics = tracker.check_persistence()
            results[event_id] = (is_persistent, metrics)
        return results
    
    def reset_event(self, event_id: str):
        """Reset tracker for specific event"""
        if event_id in self.trackers:
            self.trackers[event_id].reset()
    
    def reset_all(self):
        """Reset all trackers"""
        for tracker in self.trackers.values():
            tracker.reset()


def create_temporal_detection_wrapper(
    tracker: TemporalPersistenceTracker,
    min_scans: int = 3
) -> callable:
    """
    Create a detection wrapper that applies temporal persistence check
    
    Args:
        tracker: TemporalPersistenceTracker instance
        min_scans: Minimum scans required for persistence
        
    Returns:
        Function that wraps detection with temporal check
    """
    def wrapped_detection(event_file: str, 
                         params: Dict,
                         ground_truth: bool,
                         scan_data: Dict) -> bool:
        """
        Add temporal persistence check to detection
        
        Args:
            event_file: Radar file path
            params: Detection parameters
            ground_truth: Ground truth label
            scan_data: Current scan data with couplet information
            
        Returns:
            True if detection passes temporal persistence check
        """
        # Add scan to tracker
        tracker.add_scan(
            timestamp=scan_data.get('timestamp', ''),
            azimuths=scan_data.get('azimuths', np.array([])),
            velocities=scan_data.get('velocities', np.array([])),
            couplet_data=scan_data.get('couplet', {}),
            confidence=scan_data.get('confidence', 0.0)
        )
        
        # Check persistence
        is_persistent, _ = tracker.check_persistence()
        
        # Only return True if persistent
        return is_persistent
    
    return wrapped_detection
