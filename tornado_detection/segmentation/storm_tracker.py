"""
Temporal storm tracking using Hungarian algorithm with motion prediction.

Tracks storm cells across sequential radar scans with enhanced support for 
1-hour temporal windows, motion prediction, and feature-based matching.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import List, Dict, Optional, Tuple, Set
from dataclasses import dataclass, field
import logging

from .models import StormSegment, StormTrack

logger = logging.getLogger(__name__)


class StormTracker:
    """
    Enhanced storm tracker for 1-hour temporal windows with motion prediction.
    
    Features:
    - Hungarian algorithm for optimal assignment
    - Kalman-like motion prediction for long gaps
    - Feature-based matching (size, intensity, velocity patterns)
    - Trajectory tracking with speed, direction, and lifetime metrics
    
    Args:
        max_displacement: Maximum pixel displacement for matching (increased for 1-hr windows)
        size_similarity_threshold: Minimum area ratio for valid match
        track_timeout: Number of scans to keep orphaned track
        motion_prediction_window: Number of scans to predict ahead
        feature_weights: Weights for feature-based matching
    """
    
    def __init__(
        self,
        max_displacement: float = 300.0,    # Increased for 1-hour windows (storms can move 50-100km)
        size_similarity_threshold: float = 0.0,  # Removed hard cutoff - use soft cost instead
        track_timeout: int = 3,             # Number of scans to keep orphaned track
        motion_prediction_window: int = 4,  # scans to predict ahead
        feature_weights: Optional[Dict[str, float]] = None
    ):
        self.max_displacement = max_displacement
        self.size_similarity_threshold = size_similarity_threshold
        self.track_timeout = track_timeout
        self.motion_prediction_window = motion_prediction_window
        self.feature_weights = feature_weights or {
            'centroid_distance': 0.5,
            'area_similarity': 0.2,
            'reflectivity_similarity': 0.2,
            'velocity_similarity': 0.1
        }
        
        self._track_id_counter = 0
        self._active_tracks: Dict[int, StormTrack] = {}
        self._completed_tracks: List[StormTrack] = []
        self._scan_index = 0
        self._scan_timestamps: Dict[int, float] = {}
    
    def track(
        self,
        segments: List[StormSegment],
        timestamp: Optional[float] = None
    ) -> List[StormTrack]:
        """
        Track storms across time, updating existing tracks and creating new ones.
        
        Args:
            segments: List of StormSegment objects from current scan
            timestamp: Current scan timestamp (Unix timestamp or scan index)
        
        Returns:
            List of updated StormTrack objects
        """
        if timestamp is not None:
            self._scan_timestamps[self._scan_index] = timestamp
        
        if not segments:
            # No storms in current scan, mark all tracks as inactive
            self._deactivate_all_tracks()
            return list(self._active_tracks.values())
        
        # Get active tracks from previous scan
        active_tracks = list(self._active_tracks.values())
        
        if not active_tracks:
            # No previous tracks, create new tracks for all current segments
            for segment in segments:
                track = self._create_new_track(segment)
                self._active_tracks[track.track_id] = track
            self._scan_index += 1
            return list(self._active_tracks.values())
        
        # Build cost matrix with motion prediction and feature matching
        cost_matrix, match_scores = self._build_cost_matrix(active_tracks, segments)
        
        # Hungarian algorithm for optimal assignment
        try:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
        except ValueError as e:
            # Cost matrix is infeasible - fall back to creating new tracks
            logger.warning(f"Hungarian algorithm failed: {e}. Creating new tracks for {len(segments)} segments.")
            for segment in segments:
                track = self._create_new_track(segment)
                self._active_tracks[track.track_id] = track
            self._scan_index += 1
            return list(self._active_tracks.values())
        
        # Update tracks based on assignment
        matched_segment_ids = set()
        updated_tracks = []
        
        for i, j in zip(row_ind, col_ind):
            track = active_tracks[i]
            segment = segments[j]
            self._update_track(track, segment)
            matched_segment_ids.add(segment.storm_id)
            updated_tracks.append(track)
        
        # Create new tracks for unmatched segments
        for segment in segments:
            if segment.storm_id not in matched_segment_ids:
                track = self._create_new_track(segment)
                self._active_tracks[track.track_id] = track
                updated_tracks.append(track)
        
        # Mark unmatched previous tracks as inactive
        for track in active_tracks:
            if track.track_id not in [t.track_id for t in updated_tracks]:
                track.is_active = False
        
        self._scan_index += 1
        return list(self._active_tracks.values())
    
    def _build_cost_matrix(
        self,
        active_tracks: List[StormTrack],
        segments: List[StormSegment]
    ) -> Tuple[np.ndarray, Dict]:
        """
        Build cost matrix with motion prediction and feature-based matching.
        
        Uses soft cost function to ensure matrix is never fully infeasible.
        Returns:
            Tuple of (cost_matrix, match_scores)
        """
        n_tracks = len(active_tracks)
        n_segments = len(segments)
        
        cost_matrix = np.zeros((n_tracks, n_segments))
        match_scores = {}
        
        for i, track in enumerate(active_tracks):
            # Get predicted position for long gaps
            predicted_centroid = None
            if len(track.segment_history) >= 2:
                predicted_centroid = self._predict_position(track)
            
            last_segment = track.segment_history[-1]
            prev_centroid = np.array(last_segment.centroid)
            
            for j, segment in enumerate(segments):
                curr_centroid = np.array(segment.centroid)
                
                # Compute distance metric (use predicted if available for long gaps)
                if predicted_centroid is not None:
                    pred_centroid = np.array(predicted_centroid)
                    pred_dist = np.linalg.norm(curr_centroid - pred_centroid)
                    act_dist = np.linalg.norm(curr_centroid - prev_centroid)
                    
                    # Use predicted distance if time gap is large
                    time_gap = self._compute_time_gap(track)
                    if time_gap > 1800:  # > 30 minutes
                        dist = pred_dist
                    else:
                        dist = act_dist
                else:
                    dist = np.linalg.norm(curr_centroid - prev_centroid)
                
                # Feature-based similarity scoring - SOFT COST FUNCTION
                # Always compute a finite cost, but penalize large distances
                similarity_score = self._compute_similarity_score(track, segment, dist)
                
                # Soft cost: distance normalized + similarity penalty
                # Normalize distance to 0-1 range (0 = perfect match, 1 = max displacement)
                normalized_dist = min(dist / self.max_displacement, 1.0)
                
                # Cost = normalized distance * (1 - similarity)
                # Low distance + high similarity = low cost (good match)
                # High distance + low similarity = high cost (bad match)
                cost = normalized_dist * (1 - similarity_score)
                
                # Add large penalty if distance exceeds threshold (but still finite)
                if dist > self.max_displacement:
                    cost += 10.0  # Large penalty but still solvable
                
                cost_matrix[i, j] = cost
                match_scores[(i, j)] = similarity_score
        
        return cost_matrix, match_scores
    
    def _predict_position(self, track: StormTrack) -> Tuple[float, float]:
        """
        Predict storm position using linear motion model.
        
        For 1-hour windows, extrapolate from recent motion trend.
        
        Args:
            track: StormTrack to predict position for
            
        Returns:
            Predicted (y, x) centroid or None if insufficient history
        """
        if len(track.segment_history) < 2:
            return None
        
        last_segment = track.segment_history[-1]
        prev_segment = track.segment_history[-2]
        
        last_centroid = np.array(last_segment.centroid)
        prev_centroid = np.array(prev_segment.centroid)
        
        # Compute motion vector
        motion_vector = last_centroid - prev_centroid
        
        # Extrapolate forward based on time gap
        time_gap = self._compute_time_gap(track)
        if time_gap == 0:
            return tuple(last_centroid)
        
        # Assuming regular scan intervals (default 900s = 15 min)
        scan_interval = 900
        extrapolation_factor = time_gap / scan_interval
        
        # Limit extrapolation to prevent unrealistic predictions
        extrapolation_factor = min(extrapolation_factor, 4.0)  # Max 1 hour ahead
        
        predicted = last_centroid + motion_vector * extrapolation_factor
        return tuple(predicted)
    
    def _compute_time_gap(self, track: StormTrack) -> float:
        """Compute time gap between last scan and current scan."""
        if len(track.segment_history) < 1:
            return 0
        
        last_segment = track.segment_history[-1]
        last_timestamp = last_segment.timestamp or 0
        
        # Get current timestamp from scan_index
        current_timestamp = self._scan_timestamps.get(self._scan_index, self._scan_index * 900)
        
        return current_timestamp - last_timestamp
    
    def _compute_similarity_score(
        self,
        track: StormTrack,
        segment: StormSegment,
        centroid_dist: float
    ) -> float:
        """
        Compute overall similarity score based on multiple features.
        
        Args:
            track: Existing StormTrack
            segment: New StormSegment to match
            centroid_dist: Distance between centroids
            
        Returns:
            Similarity score between 0 and 1
        """
        last_segment = track.segment_history[-1]
        
        # Centroid distance score (closer = better)
        dist_score = max(0, 1 - (centroid_dist / self.max_displacement))
        
        # Area similarity (ratio, closer to 1 = better)
        last_area = last_segment.area
        curr_area = segment.area
        if last_area > 0 and curr_area > 0:
            area_ratio = min(last_area, curr_area) / max(last_area, curr_area)
        else:
            area_ratio = 0
        area_score = area_ratio
        
        # Reflectivity similarity
        last_ref = last_segment.max_reflectivity
        curr_ref = segment.max_reflectivity
        if last_ref > 0 and curr_ref > 0:
            ref_ratio = min(last_ref, curr_ref) / max(last_ref, curr_ref)
        else:
            ref_ratio = 0
        ref_score = ref_ratio
        
        # Velocity similarity
        last_vel = last_segment.max_velocity
        curr_vel = segment.max_velocity
        if last_vel > 0 and curr_vel > 0:
            vel_ratio = min(last_vel, curr_vel) / max(last_vel, curr_vel)
        else:
            vel_ratio = 0
        vel_score = vel_ratio
        
        # Weighted combination
        total_score = (
            self.feature_weights['centroid_distance'] * dist_score +
            self.feature_weights['area_similarity'] * area_score +
            self.feature_weights['reflectivity_similarity'] * ref_score +
            self.feature_weights['velocity_similarity'] * vel_score
        )
        
        return total_score
    
    def _create_new_track(self, segment: StormSegment) -> StormTrack:
        """Create a new storm track."""
        track = StormTrack(
            track_id=self._track_id_counter,
            segment_history=[segment],
            first_seen_scan=self._scan_index,
            last_seen_scan=self._scan_index,
            total_scans=1,
            is_active=True
        )
        
        self._track_id_counter += 1
        return track
    
    def _update_track(self, track: StormTrack, segment: StormSegment):
        """
        Update an existing storm track with new scan data.
        
        Args:
            track: StormTrack to update
            segment: New StormSegment to add
        """
        # Compute motion metrics if we have previous state
        if len(track.segment_history) > 0:
            last_segment = track.segment_history[-1]
            last_centroid = np.array(last_segment.centroid)
            curr_centroid = np.array(segment.centroid)
            
            displacement = curr_centroid - last_centroid
            
            # Compute time delta
            time_delta = segment.timestamp - last_segment.timestamp if last_segment.timestamp and segment.timestamp else 900
            
            if time_delta > 0:
                # Compute velocity (pixels to km, assuming 1 km/pixel)
                distance_pixels = np.linalg.norm(displacement)
                distance_km = distance_pixels  # 1 pixel = 1 km
                track.velocity_magnitude = distance_km / time_delta * 1000  # m/s
                
                # Compute direction (degrees from north, clockwise)
                angle_rad = np.arctan2(displacement[1], displacement[0])
                angle_deg = np.degrees(angle_rad)
                track.velocity_direction = (90 - angle_deg) % 360
                
                # Compute acceleration if we have 2+ previous states
                if len(track.segment_history) >= 2:
                    prev_prev_segment = track.segment_history[-2]
                    if last_segment.timestamp and prev_prev_segment.timestamp:
                        prev_time_delta = last_segment.timestamp - prev_prev_segment.timestamp
                        if prev_time_delta > 0:
                            prev_velocity = distance_pixels / prev_time_delta * 1000
                            track.acceleration = (track.velocity_magnitude - prev_velocity) / time_delta
                
                # Update trajectory
                track.trajectory_points.append((curr_centroid[1], curr_centroid[0]))  # (x, y)
                
                # Update average velocity
                velocities = [s.max_velocity for s in track.segment_history]
                track.average_velocity = np.mean(velocities) if velocities else 0
                
                # Compute trends
                self._compute_trends(track)
            
            # Update predicted position
            track.predicted_centroid = self._predict_position(track)
        
        # Add segment to history
        track.segment_history.append(segment)
        track.last_seen_scan = self._scan_index
        track.total_scans += 1
        
        # Update lifetime
        if len(track.segment_history) > 1:
            first_timestamp = track.segment_history[0].timestamp or 0
            last_timestamp = track.segment_history[-1].timestamp or 0
            track.total_lifetime_seconds = last_timestamp - first_timestamp
    
    def _compute_trends(self, track: StormTrack):
        """Compute feature trends over time."""
        if len(track.segment_history) < 2:
            return
        
        first_segment = track.segment_history[0]
        last_segment = track.segment_history[-1]
        
        time_delta_minutes = (last_segment.timestamp - first_segment.timestamp) / 60 if first_segment.timestamp and last_segment.timestamp else 0
        if time_delta_minutes <= 0:
            return
        
        # Reflectivity trend
        ref_delta = last_segment.max_reflectivity - first_segment.max_reflectivity
        track.reflectivity_trend = ref_delta / time_delta_minutes
        
        # Velocity trend
        vel_delta = last_segment.max_velocity - first_segment.max_velocity
        track.velocity_trend = vel_delta / time_delta_minutes
        
        # Area trend
        area_delta = last_segment.area - first_segment.area
        track.area_trend = area_delta / time_delta_minutes
    
    def _deactivate_all_tracks(self):
        """Mark all tracks as inactive (no storms in current scan)."""
        for track in self._active_tracks.values():
            track.is_active = False
    
    def get_active_tracks(self) -> List[StormTrack]:
        """Return only active tracks."""
        return [t for t in self._active_tracks.values() if t.is_active]
    
    def get_track_statistics(self) -> Dict:
        """Get statistics about all tracks."""
        active_tracks = self.get_active_tracks()
        
        return {
            'total_tracks': len(self._active_tracks),
            'active_tracks': len(active_tracks),
            'inactive_tracks': len(self._active_tracks) - len(active_tracks),
            'avg_lifetime_scans': np.mean([t.total_scans for t in self._active_tracks]) if self._active_tracks else 0,
            'avg_lifetime_seconds': np.mean([t.total_lifetime_seconds for t in active_tracks]) if active_tracks else 0,
            'avg_velocity': np.mean([t.velocity_magnitude for t in active_tracks if t.velocity_magnitude]) if active_tracks else 0,
            'avg_velocity_direction': np.mean([t.velocity_direction for t in active_tracks if t.velocity_direction]) if active_tracks else 0
        }
    
    def get_track_continuity(self) -> Dict[int, int]:
        """
        Get track continuity information.
        
        Returns:
            Dict mapping track_id to number of consecutive scans
        """
        return {track_id: track.total_scans for track_id, track in self._active_tracks.items()}
    
    def reset(self):
        """Reset tracker state."""
        self._active_tracks.clear()
        self._completed_tracks.clear()
        self._track_id_counter = 0
        self._scan_index = 0
        self._scan_timestamps.clear()
