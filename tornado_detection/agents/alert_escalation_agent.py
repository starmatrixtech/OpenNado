"""
Alert Escalation Agent - Manages alert levels and escalation logic.
"""
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple
from enum import Enum
import numpy as np
from datetime import datetime

from .detection_agent import DetectionResult, DetectionConfidence
from .physics_agent import PhysicsValidationResult
from .false_positive_agent import FilteringDecision


class AlertLevel(Enum):
    NO_ALERT = "no_alert"
    MONITOR = "monitor"  # Enhanced monitoring
    ADVISORY = "advisory"  # Tornado advisory
    WARNING = "warning"  # Tornado warning
    IMMEDIATE = "immediate"  # Immediate danger


@dataclass
class AlertContext:
    """Context for alert decision."""
    detections: List[DetectionResult]
    physics_validations: List[PhysicsValidationResult]
    filter_decisions: List[FilteringDecision]
    timestamp: float
    location: tuple
    environmental_data: Optional[dict] = None


@dataclass
class AlertDecision:
    """Result from alert escalation agent."""
    alert_level: AlertLevel
    confidence: float  # 0-1
    reasons: List[str]
    recommended_actions: List[str]
    evidence_summary: dict
    time_to_escalate: Optional[float] = None  # Seconds until next escalation check
    historical_comparison: Optional[dict] = None


class AlertEscalationAgent:
    """
    Manages alert levels based on multi-agent inputs.
    Implements escalation logic for increasing tornadic potential.
    """
    
    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self._initialize_thresholds()
        self._alert_history: Dict[str, List[AlertDecision]] = {}  # location -> history
    
    def _initialize_thresholds(self):
        """Set escalation thresholds from config or defaults."""
        defaults = {
            # Confidence thresholds for escalation
            "warning_confidence_threshold": 0.7,
            "advisory_confidence_threshold": 0.5,
            "monitor_confidence_threshold": 0.3,
            
            # Detection requirements
            "min_detections_for_warning": 2,
            "min_detections_for_advisory": 1,
            
            # Signature type multipliers
            "debris_ball_multiplier": 1.3,  # Debris ball is strongest indicator
            "tvs_multiplier": 1.2,
            "mesocyclone_multiplier": 1.0,
            
            # Time-based escalation
            "rapid_escalation_window_sec": 300,  # 5 minutes
            "persistent_warning_duration_sec": 900,  # 15 minutes
            
            # Environmental factors
            "high_cape_threshold": 2500,  # J/kg
            "high_shear_threshold": 30,  # m/s (6km)
            "high_srh_threshold": 250,  # m²/s²
        }
        self.thresholds = {**defaults, **self.config.get("thresholds", {})}
    
    def evaluate(self, context: AlertContext) -> AlertDecision:
        """
        Evaluate alert level based on multi-agent inputs.
        
        Args:
            context: AlertContext with all agent outputs
            
        Returns:
            AlertDecision with recommended alert level
        """
        reasons = []
        actions = []
        evidence = {}
        
        # Calculate composite confidence score
        base_confidence, det_reasons = self._calculate_base_confidence(context)
        reasons.extend(det_reasons)
        evidence["base_confidence"] = base_confidence
        
        # Apply physics validation adjustments
        phys_conf, phys_reasons = self._apply_physics_adjustments(context, base_confidence)
        reasons.extend(phys_reasons)
        evidence["physics_adjustment"] = phys_conf - base_confidence
        base_confidence = phys_conf
        
        # Apply false-positive filtering adjustments
        filter_conf, filter_reasons = self._apply_filter_adjustments(context, base_confidence)
        reasons.extend(filter_reasons)
        evidence["filter_adjustment"] = filter_conf - base_confidence
        base_confidence = filter_conf
        
        # Apply environmental adjustments
        env_conf, env_reasons = self._apply_environmental_adjustments(context, base_confidence)
        reasons.extend(env_reasons)
        evidence["environmental_adjustment"] = env_conf - base_confidence
        base_confidence = env_conf
        
        # Check for rapid escalation
        location_key = str(context.location)
        rapid_escalation = self._check_rapid_escalation(location_key, base_confidence, context.timestamp)
        if rapid_escalation:
            reasons.append("Rapid confidence increase detected")
            base_confidence = min(base_confidence + 0.15, 1.0)
        
        # Determine alert level
        alert_level = self._determine_alert_level(base_confidence, context)
        
        # Generate recommended actions
        actions = self._generate_actions(alert_level, context)
        
        # Calculate time to next escalation check
        time_to_escalate = self._calculate_escalation_time(alert_level, base_confidence)
        
        # Store in history
        if location_key not in self._alert_history:
            self._alert_history[location_key] = []
        self._alert_history[location_key].append(AlertDecision(
            alert_level=alert_level,
            confidence=base_confidence,
            reasons=reasons.copy(),
            recommended_actions=actions,
            evidence_summary=evidence,
            time_to_escalate=time_to_escalate
        ))
        
        return AlertDecision(
            alert_level=alert_level,
            confidence=base_confidence,
            reasons=reasons,
            recommended_actions=actions,
            evidence_summary=evidence,
            time_to_escalate=time_to_escalate
        )
    
    def _calculate_base_confidence(self, context: AlertContext) -> Tuple[float, List[str]]:
        """Calculate base confidence from detections."""
        reasons = []
        
        if not context.detections:
            return 0.0, ["No detections"]
        
        # Get highest confidence detection with signature type weighting
        max_confidence = 0.0
        best_detection = None
        
        for detection in context.detections:
            # Map confidence enum to numeric
            conf_map = {
                "very_high": 0.95,
                "high": 0.8,
                "medium": 0.6,
                "low": 0.4
            }
            conf_value = conf_map.get(
                detection.confidence.value if hasattr(detection.confidence, 'value') else "medium",
                0.5
            )
            
            # Apply signature type multiplier
            multiplier = self.thresholds.get(
                f"{detection.signature_type}_multiplier",
                1.0
            )
            weighted_conf = conf_value * multiplier
            
            if weighted_conf > max_confidence:
                max_confidence = weighted_conf
                best_detection = detection
        
        reasons.append(f"Best detection: {best_detection.signature_type} with confidence {max_confidence:.2f}")
        
        # Bonus for multiple detections
        if len(context.detections) >= self.thresholds["min_detections_for_warning"]:
            bonus = 0.1
            max_confidence = min(max_confidence + bonus, 1.0)
            reasons.append(f"Multiple detections ({len(context.detections)}) - bonus +{bonus}")
        
        # Check for debris ball (strongest indicator)
        has_debris = any(d.signature_type == "debris_ball" for d in context.detections)
        if has_debris:
            max_confidence = min(max_confidence * 1.2, 1.0)
            reasons.append("Debris ball detected - strong tornado indicator")
        
        return min(max_confidence, 1.0), reasons
    
    def _apply_physics_adjustments(self, context: AlertContext, 
                                   current_confidence: float) -> Tuple[float, List[str]]:
        """Apply physics validation adjustments."""
        reasons = []
        
        if not context.physics_validations:
            return current_confidence, ["No physics validation"]
        
        # Average validation impact
        total_adjustment = 0.0
        valid_count = 0
        
        for validation in context.physics_validations:
            if validation.validation_status.value == "impossible":
                total_adjustment -= 0.4
                reasons.append("Physics: impossible configuration detected")
            elif validation.validation_status.value == "suspicious":
                total_adjustment -= 0.15
                reasons.append("Physics: suspicious configuration")
            else:
                total_adjustment += 0.05  # Small boost for valid
                valid_count += 1
        
        avg_adjustment = total_adjustment / len(context.physics_validations)
        adjusted_confidence = current_confidence + avg_adjustment
        
        if valid_count == len(context.physics_validations):
            reasons.append("All detections pass physics validation")
        
        return max(min(adjusted_confidence, 1.0), 0.0), reasons
    
    def _apply_filter_adjustments(self, context: AlertContext,
                                  current_confidence: float) -> Tuple[float, List[str]]:
        """Apply false-positive filter adjustments."""
        reasons = []
        
        if not context.filter_decisions:
            return current_confidence, ["No filter decisions"]
        
        # Check for filtered detections
        filtered_count = sum(1 for d in context.filter_decisions if d.should_filter)
        
        if filtered_count > 0:
            penalty = filtered_count * 0.2
            adjusted_confidence = current_confidence - penalty
            reasons.append(f"{filtered_count} detection(s) flagged for filtering - penalty {penalty:.2f}")
        else:
            adjusted_confidence = current_confidence
            reasons.append("No detections flagged for filtering")
        
        # Check for high-confidence filters
        for decision in context.filter_decisions:
            if decision.confidence > 0.8 and decision.should_filter:
                adjusted_confidence -= 0.15
                reasons.append(f"High-confidence filter rejection (-0.15)")
                break
        
        return max(min(adjusted_confidence, 1.0), 0.0), reasons
    
    def _apply_environmental_adjustments(self, context: AlertContext,
                                         current_confidence: float) -> Tuple[float, List[str]]:
        """Apply environmental condition adjustments."""
        reasons = []
        
        if not context.environmental_data:
            return current_confidence, ["No environmental data"]
        
        env = context.environmental_data
        adjustment = 0.0
        
        # CAPE
        cape = env.get("cape", 0)
        if cape > self.thresholds["high_cape_threshold"]:
            adjustment += 0.1
            reasons.append(f"High CAPE ({cape:.0f} J/kg) - favorable")
        
        # Shear
        shear = env.get("shear_6km", 0)
        if shear > self.thresholds["high_shear_threshold"]:
            adjustment += 0.1
            reasons.append(f"Strong 6km shear ({shear:.0f} m/s) - favorable")
        
        # Storm Relative Helicity
        srh = env.get("srh_1km", 0)
        if srh > self.thresholds["high_srh_threshold"]:
            adjustment += 0.15
            reasons.append(f"High SRH ({srh:.0f} m²/s²) - highly favorable for rotation")
        
        adjusted_confidence = min(current_confidence + adjustment, 1.0)
        return adjusted_confidence, reasons
    
    def _check_rapid_escalation(self, location_key: str, 
                                current_confidence: float,
                                timestamp: float) -> bool:
        """Check for rapid confidence escalation."""
        if location_key not in self._alert_history:
            return False
        
        history = self._alert_history[location_key]
        if len(history) < 2:
            return False
        
        # Check if confidence increased rapidly in recent entries
        # Use last 3 entries to check for rapid escalation
        recent = history[-3:]
        
        if len(recent) < 2:
            return False
        
        # Check if confidence increased rapidly
        confidence_increases = []
        for i in range(1, len(recent)):
            increase = recent[i].confidence - recent[i-1].confidence
            confidence_increases.append(increase)
        
        avg_increase = np.mean(confidence_increases) if confidence_increases else 0
        return avg_increase > 0.15  # 15% increase per check
    
    def _determine_alert_level(self, confidence: float, context: AlertContext) -> AlertLevel:
        """Determine alert level based on confidence and context."""
        # Check for immediate threat indicators
        has_debris = any(d.signature_type == "debris_ball" for d in context.detections)
        multiple_tvss = sum(1 for d in context.detections if d.signature_type == "tvs") >= 2
        
        if has_debris and confidence >= 0.7:
            return AlertLevel.IMMEDIATE
        elif multiple_tvss and confidence >= 0.75:
            return AlertLevel.IMMEDIATE
        elif confidence >= self.thresholds["warning_confidence_threshold"]:
            return AlertLevel.WARNING
        elif confidence >= self.thresholds["advisory_confidence_threshold"]:
            return AlertLevel.ADVISORY
        elif confidence >= self.thresholds["monitor_confidence_threshold"]:
            return AlertLevel.MONITOR
        else:
            return AlertLevel.NO_ALERT
    
    def _generate_actions(self, alert_level: AlertLevel, 
                         context: AlertContext) -> List[str]:
        """Generate recommended actions for alert level."""
        actions = []
        
        if alert_level == AlertLevel.IMMEDIATE:
            actions = [
                "Issue immediate tornado warning",
                "Activate emergency alert systems",
                "Notify local emergency management",
                "Track tornado trajectory",
                "Monitor for debris ball evolution"
            ]
        elif alert_level == AlertLevel.WARNING:
            actions = [
                "Issue tornado warning",
                "Monitor signature evolution closely",
                "Prepare for potential escalation",
                "Coordinate with spotters"
            ]
        elif alert_level == AlertLevel.ADVISORY:
            actions = [
                "Issue tornado advisory",
                "Enhance monitoring frequency",
                "Alert storm chasers and spotters",
                "Track mesocyclone development"
            ]
        elif alert_level == AlertLevel.MONITOR:
            actions = [
                "Increase scan frequency",
                "Monitor for signature tightening",
                "Track environmental parameters",
                "Prepare for potential advisory"
            ]
        else:
            actions = ["Continue routine monitoring"]
        
        return actions
    
    def _calculate_escalation_time(self, alert_level: AlertLevel, 
                                   confidence: float) -> Optional[float]:
        """Calculate time until next escalation check."""
        if alert_level == AlertLevel.IMMEDIATE:
            return 60  # Check every minute
        elif alert_level == AlertLevel.WARNING:
            return 120  # 2 minutes
        elif alert_level == AlertLevel.ADVISORY:
            return 180  # 3 minutes
        elif alert_level == AlertLevel.MONITOR:
            return 300  # 5 minutes
        else:
            return None  # No escalation needed
    
    def get_alert_history(self, location: tuple) -> List[AlertDecision]:
        """Get alert history for a location."""
        key = str(location)
        return self._alert_history.get(key, [])
    
    def clear_history(self, location: Optional[tuple] = None):
        """Clear alert history."""
        if location:
            key = str(location)
            if key in self._alert_history:
                del self._alert_history[key]
        else:
            self._alert_history.clear()
