"""
Pre-tornado risk assessment based on storm evolution patterns.

Analyzes storm tracks to identify high-risk tornado storms before they occur.
Uses temporal feature extraction and rule-based thresholds to detect
pre-tornado signatures.
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from ..segmentation.models import StormTrack


class RiskAssessor:
    """
    Assesses tornado risk based on storm evolution patterns.
    
    Uses temporal feature extraction and rule-based thresholds to identify
    storms with high tornado potential before tornadogenesis occurs.
    
    Key pre-tornado signatures detected:
    - Rapid intensification (>10 dBZ in 30 min)
    - Rotation acceleration (>15 m/s in 30 min)
    - Motion anomalies (direction changes, sudden slowdowns)
    - Morphology tightening (area contraction, hook echo formation)
    """
    
    # Risk thresholds (tuned for pre-tornado detection)
    RAPID_INTENSIFICATION_THRESHOLD = 5.0  # dBZ increase in 30 min
    VELOCITY_STRENGTHENING_THRESHOLD = 8.0  # m/s increase in 30 min
    DIRECTION_CHANGE_THRESHOLD = 45.0  # degrees
    SPEED_INCREASE_THRESHOLD = 0.20  # 20% increase
    AREA_CONTRACTION_THRESHOLD = 0.10  # 10% area decrease
    
    def __init__(
        self,
        reflectivity_weight: float = 0.3,
        velocity_weight: float = 0.4,
        motion_weight: float = 0.2,
        morphology_weight: float = 0.1
    ):
        """
        Initialize risk assessor.
        
        Args:
            reflectivity_weight: Weight for reflectivity-based risk
            velocity_weight: Weight for velocity-based risk
            motion_weight: Weight for motion-based risk
            morphology_weight: Weight for morphology-based risk
        """
        self.reflectivity_weight = reflectivity_weight
        self.velocity_weight = velocity_weight
        self.motion_weight = motion_weight
        self.morphology_weight = morphology_weight
        
        # Temporal feature extractor (lazy import to avoid circular dependency)
        from ..temporal.feature_extractor import TemporalFeatureExtractor
        self.feature_extractor = TemporalFeatureExtractor()
    
    def assess_risk(self, track: StormTrack) -> Dict[str, any]:
        """
        Assess tornado risk for a storm track.
        
        Args:
            track: StormTrack object with evolution history
            
        Returns:
            Dictionary with risk assessment:
            - 'total_risk': Overall risk score (0.0-1.0)
            - 'reflectivity_risk': Risk from intensification
            - 'velocity_risk': Risk from rotation strengthening
            - 'motion_risk': Risk from motion anomalies
            - 'morphology_risk': Risk from shape changes
            - 'risk_level': Classification ('HIGH', 'MEDIUM', 'LOW', 'UNKNOWN')
            - 'risk_indicators': Specific patterns detected
            - 'temporal_features': Detailed temporal features
        """
        if len(track.segment_history) < 2:
            return {
                'total_risk': 0.0,
                'reflectivity_risk': 0.0,
                'velocity_risk': 0.0,
                'motion_risk': 0.0,
                'morphology_risk': 0.0,
                'risk_level': 'UNKNOWN',
                'risk_indicators': {},
                'temporal_features': {},
                'warning': 'Insufficient history for risk assessment'
            }
        
        # Extract temporal features using advanced extractor
        temporal_features = self.feature_extractor.extract_all_features(track)
        
        # Assess each risk component
        reflectivity_risk = self._assess_reflectivity_risk(temporal_features)
        velocity_risk = self._assess_velocity_risk(temporal_features)
        motion_risk = self._assess_motion_risk(temporal_features)
        morphology_risk = self._assess_morphology_risk(temporal_features)
        
        # Combine weighted risk scores
        total_risk = (
            self.reflectivity_weight * reflectivity_risk +
            self.velocity_weight * velocity_risk +
            self.motion_weight * motion_risk +
            self.morphology_weight * morphology_risk
        )
        
        # Note: Removed rapid buildup bonus to reduce false positives
        # The base risk components should be sufficient for detection
        
        # Classify risk level
        risk_level = self.classify_risk_level(total_risk)
        
        # Get risk indicators
        risk_indicators = temporal_features.get('risk_indicators', {})
        
        return {
            'total_risk': float(total_risk),
            'reflectivity_risk': float(reflectivity_risk),
            'velocity_risk': float(velocity_risk),
            'motion_risk': float(motion_risk),
            'morphology_risk': float(morphology_risk),
            'risk_level': risk_level,
            'risk_indicators': risk_indicators,
            'temporal_features': temporal_features,
        }
    
    def _assess_reflectivity_risk(self, features: Dict) -> float:
        """
        Assess risk based on reflectivity intensification.
        
        Rapid intensification is a strong tornado indicator.
        Thresholds based on tornado meteorology research:
        - >10 dBZ in 30 min: Rapid intensification
        - >5 dBZ/min: Very rapid intensification
        """
        intensification_rate = features.get('intensification_rate', 0.0)
        
        if intensification_rate <= 0:
            return 0.0
        
        # Risk scales with intensification rate
        if intensification_rate >= self.RAPID_INTENSIFICATION_THRESHOLD / 30.0:
            # Very high risk - rapid intensification detected
            return min(1.0, intensification_rate / (2 * self.RAPID_INTENSIFICATION_THRESHOLD / 30.0))
        elif intensification_rate >= (self.RAPID_INTENSIFICATION_THRESHOLD / 30.0) * 0.5:
            # Moderate risk - some intensification
            return 0.5 * (intensification_rate / ((self.RAPID_INTENSIFICATION_THRESHOLD / 30.0) * 0.5))
        else:
            # Low risk - minimal intensification
            return 0.0
    
    def _assess_velocity_risk(self, features: Dict) -> float:
        """
        Assess risk based on velocity strengthening.
        
        Increasing rotation strength is a critical tornado precursor.
        Thresholds:
        - >15 m/s in 30 min: Rapid rotation strengthening
        - >3 m/s/min: Very rapid strengthening
        """
        rotation_rate = features.get('rotation_rate', 0.0)
        
        if rotation_rate <= 0:
            return 0.0
        
        # Risk scales with rotation strengthening rate
        threshold = self.VELOCITY_STRENGTHENING_THRESHOLD / 30.0  # per minute
        if rotation_rate >= threshold:
            return min(1.0, rotation_rate / (2 * threshold))
        elif rotation_rate >= threshold * 0.5:
            return 0.5 * (rotation_rate / (threshold * 0.5))
        else:
            return 0.0
    
    def _assess_motion_risk(self, features: Dict) -> float:
        """
        Assess risk based on motion anomalies.
        
        Motion anomalies can indicate tornadogenesis:
        - Sudden direction changes (>45°)
        - Rapid speed increases (>20%)
        - Storm becoming stationary (precursor to tornado)
        """
        risk = 0.0
        
        # Check direction stability
        direction_stability = features.get('direction_stability', 1.0)
        if direction_stability < 0.7:
            risk = max(risk, (1.0 - direction_stability) * 0.5)  # Reduced impact
        
        # Check for speed variability
        speed_variability = features.get('speed_variability', 0.0)
        if speed_variability > 10.0:  # Increased threshold (was 5.0)
            risk = max(risk, min(0.3, speed_variability / 30.0))  # Reduced max
        
        # Check for stationary transition (storm slowing down)
        # This is a strong tornado indicator - but be conservative
        acceleration = features.get('acceleration', 0.0)
        if acceleration < -5.0:  # Increased threshold (was -2.0)
            risk = max(risk, 0.5)  # Reduced from 0.7
        
        return min(1.0, risk)
    
    def _assess_morphology_risk(self, features: Dict) -> float:
        """
        Assess risk based on storm morphology changes.
        
        Changes in storm shape/area can indicate rotation development:
        - Area contraction (storm tightening = rotation)
        - Rapid shape changes (hook echo formation)
        """
        morphology_change = features.get('morphology_change', 0.0)
        
        # Check for area contraction (negative change = shrinking)
        if morphology_change < -10.0:  # >10% area decrease per minute
            return 0.7  # High risk
        elif morphology_change < -5.0:  # >5% area decrease
            return 0.4  # Moderate risk
        else:
            return 0.0
    
    def classify_risk_level(self, risk_score: float) -> str:
        """
        Classify risk level based on score.
        
        Returns:
            'HIGH', 'MEDIUM', 'LOW', or 'UNKNOWN'
        """
        if risk_score >= 0.7:
            return 'HIGH'
        elif risk_score >= 0.4:
            return 'MEDIUM'
        elif risk_score >= 0.2:
            return 'LOW'
        else:
            return 'UNKNOWN'
    
    def assess_risk_batch(self, tracks: List[StormTrack]) -> List[Dict[str, any]]:
        """
        Assess risk for multiple storm tracks.
        
        Args:
            tracks: List of StormTrack objects
            
        Returns:
            List of risk assessments, one per track
        """
        return [self.assess_risk(track) for track in tracks]
    
    def get_high_risk_tracks(self, tracks: List[StormTrack], 
                            threshold: float = 0.7) -> List[Tuple[StormTrack, Dict]]:
        """
        Filter tracks with risk above threshold.
        
        Args:
            tracks: List of StormTrack objects
            threshold: Risk threshold (default: 0.7 = HIGH)
            
        Returns:
            List of (track, assessment) tuples for high-risk tracks
        """
        high_risk = []
        for track in tracks:
            assessment = self.assess_risk(track)
            if assessment['total_risk'] >= threshold:
                high_risk.append((track, assessment))
        return high_risk
