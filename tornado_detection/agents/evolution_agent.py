"""
Time-Series Evolution Agent - Tracks rotation signature evolution over time.
Detects tightening, descending, intensifying, and persisting patterns.
"""
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple
import numpy as np
from enum import Enum


class EvolutionTrend(Enum):
    INTENSIFYING = "intensifying"
    WEAKENING = "weakening"
    STABLE = "stable"
    EMERGING = "emerging"
    DISSIPATING = "dissipating"


class EvolutionPattern(Enum):
    TIGHTENING = "tightening"  # Horizontal contraction
    DESCENDING = "descending"  # Vertical descent
    INTENSIFYING = "intensifying"  # Velocity increase
    PERSISTING = "persisting"  # Sustained rotation
    RAPID_DEVELOPMENT = "rapid_development"  # Sudden onset
    GRADUAL_DEVELOPMENT = "gradual_development"


@dataclass
class EvolutionState:
    """State of a signature at a point in time."""
    timestamp: float
    velocity: float
    shear: float
    horizontal_extent: float  # Width
    vertical_extent: float  # Depth
    altitude: float
    location: tuple
    signature_type: str


@dataclass
class EvolutionAnalysis:
    """Analysis of signature evolution."""
    trends: Dict[EvolutionTrend, float]  # Trend -> confidence
    patterns: List[EvolutionPattern]
    evolution_score: float  # 0-1, higher = more concerning
    risk_assessment: str
    evidence: dict
    time_series: List[EvolutionState]


class EvolutionAgent:
    """
    Tracks and analyzes time-series evolution of tornadic signatures.
    Identifies patterns indicating increasing or decreasing tornado potential.
    """
    
    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self._signature_history: Dict[str, List[EvolutionState]] = {}
        self._initialize_thresholds()
    
    def _initialize_thresholds(self):
        """Set evolution thresholds from config or defaults."""
        defaults = {
            # Rate thresholds (per minute)
            "velocity_increase_threshold": 2.0,  # m/s per minute
            "velocity_decrease_threshold": -2.0,
            "shear_increase_threshold": 0.002,  # s^-1 per minute
            "extent_decrease_threshold": -0.1,  # km per minute
            
            # Pattern detection windows
            "min_samples_for_pattern": 3,
            "rapid_development_window_min": 10,
            "persistent_window_min": 20,
            
            # Trend confidence thresholds
            "strong_trend_threshold": 0.7,
            "moderate_trend_threshold": 0.4,
            
            # Evolution score weights
            "velocity_weight": 0.35,
            "shear_weight": 0.25,
            "tightening_weight": 0.20,
            "descending_weight": 0.15,
            "persistence_weight": 0.05,
        }
        self.thresholds = {**defaults, **self.config.get("thresholds", {})}
    
    def update(self, detection: dict, timestamp: float):
        """
        Update signature state for evolution tracking.
        
        Args:
            detection: Detection result with signature data
            timestamp: Current timestamp
        """
        # Create key for this signature location
        location = detection.get("location", (0, 0, 0))
        signature_type = detection.get("signature_type", "unknown")
        key = f"{signature_type}_{location}"
        
        # Extract state
        evidence = detection.get("evidence", {})
        state = EvolutionState(
            timestamp=timestamp,
            velocity=detection.get("intensity", 0),
            shear=evidence.get("shear", 0),
            horizontal_extent=evidence.get("width", 0),
            vertical_extent=evidence.get("depth", 0),
            altitude=location[2] if isinstance(location, (list, tuple)) and len(location) > 2 else (location.get("alt", 0) if isinstance(location, dict) else 0),
            location=location,
            signature_type=signature_type
        )
        
        # Add to history
        if key not in self._signature_history:
            self._signature_history[key] = []
        
        self._signature_history[key].append(state)
    
    def analyze(self, signature_key: str) -> Optional[EvolutionAnalysis]:
        """
        Analyze evolution for a signature.
        
        Args:
            signature_key: Key identifying the signature
            
        Returns:
            EvolutionAnalysis or None if insufficient data
        """
        if signature_key not in self._signature_history:
            return None
        
        history = self._signature_history[signature_key]
        
        if len(history) < self.thresholds["min_samples_for_pattern"]:
            return None
        
        # Sort by timestamp
        history = sorted(history, key=lambda x: x.timestamp)
        
        # Calculate trends
        trends = self._calculate_trends(history)
        
        # Detect patterns
        patterns = self._detect_patterns(history)
        
        # Calculate evolution score
        evolution_score = self._calculate_evolution_score(history, trends, patterns)
        
        # Assess risk
        risk_assessment = self._assess_risk(evolution_score, trends, patterns)
        
        # Build evidence
        evidence = {
            "num_samples": len(history),
            "time_span_sec": history[-1].timestamp - history[0].timestamp if len(history) > 1 else 0,
            "velocity_change": history[-1].velocity - history[0].velocity if len(history) > 1 else 0,
            "shear_change": history[-1].shear - history[0].shear if len(history) > 1 else 0,
            "extent_change": (history[-1].horizontal_extent - history[0].horizontal_extent 
                            if history[0].horizontal_extent > 0 else 0),
            "altitude_change": history[-1].altitude - history[0].altitude if len(history) > 1 else 0,
        }
        
        return EvolutionAnalysis(
            trends=trends,
            patterns=patterns,
            evolution_score=evolution_score,
            risk_assessment=risk_assessment,
            evidence=evidence,
            time_series=history
        )
    
    def _calculate_trends(self, history: List[EvolutionState]) -> Dict[EvolutionTrend, float]:
        """Calculate trend confidence for different evolution directions."""
        trends = {}
        
        if len(history) < 2:
            return {trend: 0.0 for trend in EvolutionTrend}
        
        # Calculate rates of change
        time_delta = history[-1].timestamp - history[0].timestamp
        if time_delta <= 0:
            return {trend: 0.0 for trend in EvolutionTrend}
        
        time_delta_min = time_delta / 60.0  # Convert to minutes
        
        # Velocity trend
        velocity_change = (history[-1].velocity - history[0].velocity) / time_delta_min
        velocity_trend = self._classify_trend(velocity_change, 
                                              self.thresholds["velocity_increase_threshold"],
                                              self.thresholds["velocity_decrease_threshold"])
        trends[EvolutionTrend.INTENSIFYING] = velocity_trend if velocity_change > 0 else 0.0
        trends[EvolutionTrend.WEAKENING] = abs(velocity_trend) if velocity_change < 0 else 0.0
        
        # Shear trend
        shear_change = (history[-1].shear - history[0].shear) / time_delta_min
        shear_trend = self._classify_trend(shear_change,
                                          self.thresholds["shear_increase_threshold"],
                                          -self.thresholds["shear_increase_threshold"])
        if shear_change > 0:
            trends[EvolutionTrend.INTENSIFYING] = max(trends[EvolutionTrend.INTENSIFYING], shear_trend)
        else:
            trends[EvolutionTrend.WEAKENING] = max(trends[EvolutionTrend.WEAKENING], abs(shear_trend))
        
        # Extent trend (tightening = decreasing width)
        if history[0].horizontal_extent > 0:
            extent_change = (history[-1].horizontal_extent - history[0].horizontal_extent) / time_delta_min
            extent_trend = self._classify_trend(extent_change,
                                              -self.thresholds["extent_decrease_threshold"],
                                              self.thresholds["extent_decrease_threshold"])
            if extent_change < 0:  # Tightening
                trends[EvolutionTrend.INTENSIFYING] = max(trends[EvolutionTrend.INTENSIFYING], abs(extent_trend))
            else:
                trends[EvolutionTrend.WEAKENING] = max(trends[EvolutionTrend.WEAKENING], extent_trend)
        
        # Altitude trend (descending = decreasing altitude)
        if len(history) > 1:
            altitude_change = (history[-1].altitude - history[0].altitude) / time_delta_min
            if altitude_change < 0:  # Descending
                trends[EvolutionTrend.INTENSIFYING] = max(trends[EvolutionTrend.INTENSIFYING], 0.5)
        
        # Persistence check
        if len(history) >= self.thresholds["min_samples_for_pattern"]:
            # Check if signature has persisted
            persistence_duration = time_delta / 60.0  # minutes
            if persistence_duration >= self.thresholds["persistent_window_min"]:
                trends[EvolutionTrend.STABLE] = min(persistence_duration / 30, 1.0)  # 30 min = strong persistence
        
        return trends
    
    def _classify_trend(self, rate: float, positive_threshold: float, 
                       negative_threshold: float) -> float:
        """Classify trend rate into confidence score."""
        if rate > positive_threshold:
            return min(rate / (positive_threshold * 2), 1.0)
        elif rate < negative_threshold:
            return min(abs(rate) / (abs(negative_threshold) * 2), 1.0)
        else:
            return 0.0
    
    def _detect_patterns(self, history: List[EvolutionState]) -> List[EvolutionPattern]:
        """Detect evolution patterns in history."""
        patterns = []
        
        if len(history) < self.thresholds["min_samples_for_pattern"]:
            return patterns
        
        # Calculate time span
        time_span = history[-1].timestamp - history[0].timestamp
        time_span_min = time_span / 60.0
        
        # Velocity changes
        velocity_changes = [history[i].velocity - history[i-1].velocity 
                          for i in range(1, len(history))]
        avg_velocity_change = np.mean(velocity_changes)
        
        # Detect intensifying
        if avg_velocity_change > self.thresholds["velocity_increase_threshold"]:
            patterns.append(EvolutionPattern.INTENSIFYING)
        
        # Detect tightening (decreasing width)
        if history[0].horizontal_extent > 0:
            width_changes = [history[i].horizontal_extent - history[i-1].horizontal_extent 
                           for i in range(1, len(history))]
            avg_width_change = np.mean(width_changes)
            if avg_width_change < -0.05:  # Decreasing width
                patterns.append(EvolutionPattern.TIGHTENING)
        
        # Detect descending
        if history[0].altitude > 0:
            altitude_changes = [history[i].altitude - history[i-1].altitude 
                              for i in range(1, len(history))]
            avg_altitude_change = np.mean(altitude_changes)
            if avg_altitude_change < -100:  # Descending 100m per sample
                patterns.append(EvolutionPattern.DESCENDING)
        
        # Detect persistence
        if time_span_min >= self.thresholds["persistent_window_min"]:
            patterns.append(EvolutionPattern.PERSISTING)
        
        # Detect rapid development
        if (time_span_min <= self.thresholds["rapid_development_window_min"] and 
            len(velocity_changes) >= 2):
            # Check for sudden velocity increase
            max_velocity_increase = max(velocity_changes)
            if max_velocity_increase > self.thresholds["velocity_increase_threshold"] * 2:
                patterns.append(EvolutionPattern.RAPID_DEVELOPMENT)
        
        # Detect gradual development
        if (time_span_min > self.thresholds["persistent_window_min"] and
            EvolutionPattern.RAPID_DEVELOPMENT not in patterns):
            if EvolutionPattern.INTENSIFYING in patterns:
                patterns.append(EvolutionPattern.GRADUAL_DEVELOPMENT)
        
        return patterns
    
    def _calculate_evolution_score(self, history: List[EvolutionState],
                                  trends: Dict[EvolutionTrend, float],
                                  patterns: List[EvolutionPattern]) -> float:
        """Calculate overall evolution score (0-1)."""
        score = 0.0
        
        # Velocity contribution
        velocity_change = history[-1].velocity - history[0].velocity if len(history) > 1 else 0
        velocity_score = min(abs(velocity_change) / 50, 1.0)  # 50 m/s change = full score
        score += velocity_score * self.thresholds["velocity_weight"]
        
        # Shear contribution
        shear_change = history[-1].shear - history[0].shear if len(history) > 1 else 0
        shear_score = min(abs(shear_change) / 0.05, 1.0)  # 0.05 s^-1 change = full score
        score += shear_score * self.thresholds["shear_weight"]
        
        # Tightening contribution
        if EvolutionPattern.TIGHTENING in patterns:
            score += 0.3 * self.thresholds["tightening_weight"]
        
        # Descending contribution
        if EvolutionPattern.DESCENDING in patterns:
            score += 0.3 * self.thresholds["descending_weight"]
        
        # Persistence contribution
        if EvolutionPattern.PERSISTING in patterns:
            time_span = history[-1].timestamp - history[0].timestamp
            persistence_score = min(time_span / 1800, 1.0)  # 30 min = full score
            score += persistence_score * self.thresholds["persistence_weight"]
        
        # Rapid development bonus
        if EvolutionPattern.RAPID_DEVELOPMENT in patterns:
            score += 0.2
        
        return min(score, 1.0)
    
    def _assess_risk(self, evolution_score: float,
                    trends: Dict[EvolutionTrend, float],
                    patterns: List[EvolutionPattern]) -> str:
        """Assess tornado risk based on evolution."""
        if evolution_score < 0.3:
            return "low"
        
        # Check for concerning patterns
        has_tightening = EvolutionPattern.TIGHTENING in patterns
        has_descending = EvolutionPattern.DESCENDING in patterns
        has_rapid = EvolutionPattern.RAPID_DEVELOPMENT in patterns
        has_intensifying = EvolutionPattern.INTENSIFYING in patterns
        
        if has_tightening and has_descending and has_intensifying:
            return "critical"
        elif (has_tightening or has_descending) and has_intensifying:
            return "high"
        elif has_rapid or has_intensifying:
            return "moderate"
        elif evolution_score >= 0.5:
            return "moderate"
        else:
            return "low"
    
    def get_all_evolution_analyses(self) -> Dict[str, Optional[EvolutionAnalysis]]:
        """Get evolution analysis for all tracked signatures."""
        results = {}
        for key in self._signature_history.keys():
            results[key] = self.analyze(key)
        return results
    
    def clear_history(self, signature_key: Optional[str] = None):
        """Clear signature history."""
        if signature_key:
            if signature_key in self._signature_history:
                del self._signature_history[signature_key]
        else:
            self._signature_history.clear()
