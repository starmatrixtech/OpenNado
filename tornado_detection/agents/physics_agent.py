"""
Physics Agent - Validates detections against physical constraints and tornado dynamics.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from enum import Enum

from .detection_agent import DetectionResult


class PhysicsValidation(Enum):
    VALID = "valid"
    SUSPICIOUS = "suspicious"
    IMPOSSIBLE = "impossible"


@dataclass
class PhysicsValidationResult:
    """Result from physics validation."""
    is_valid: bool
    validation_status: PhysicsValidation
    confidence_adjustment: float  # -1.0 to 1.0
    reasons: List[str]
    physical_evidence: dict


@dataclass
class KinematicState:
    """State of kinematic variables for trend analysis."""
    velocity: float
    shear: float
    rotation_direction: str  # "cyclonic" or "anticyclonic"
    altitude: float
    horizontal_extent: float
    vertical_extent: float


class PhysicsAgent:
    """
    Validates tornadic signatures against physical constraints.
    Checks for physically impossible configurations and assesses plausibility.
    """
    
    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self._initialize_constraints()
        self._previous_states: dict = {}  # Track state over time
    
    def _initialize_constraints(self):
        """Set physical constraints from config or defaults."""
        defaults = {
            # Tornado velocity limits (m/s)
            "max_tornado_velocity": 125.0,  # ~280 mph (EF5)
            "min_tornado_velocity": 15.0,  # ~35 mph (EF0)
            
            # Size constraints (meters)
            "min_tornado_width": 50,
            "max_tornado_width": 4000,  # 4 km (exceptional)
            "min_vortex_depth": 500,
            "max_vortex_depth": 15000,  # 15 km
            
            # Shear constraints (s^-1)
            "max_shear": 0.5,
            "min_significant_shear": 0.02,
            
            # Rotation constraints
            "cyclonic_sign": -1,  # Negative in Northern Hemisphere
            "anticyclonic_sign": 1,
            
            # Environmental constraints
            "max_vertical_velocity": 50.0,  # m/s
        }
        self.constraints = {**defaults, **self.config.get("constraints", {})}
    
    def validate(self, detection: DetectionResult, 
                 environmental_data: Optional[dict] = None) -> PhysicsValidationResult:
        """
        Validate a detection against physical constraints.
        
        Args:
            detection: DetectionResult from detection agent
            environmental_data: Optional environmental context (CAPE, wind shear, etc.)
            
        Returns:
            PhysicsValidationResult with validation status
        """
        reasons = []
        confidence_adj = 0.0
        physical_evidence = {}
        
        # Get detection properties
        signature_type = detection.signature_type
        intensity = detection.intensity
        evidence = detection.evidence
        
        # Validate based on signature type
        if signature_type == "tvs":
            validation, reasons, conf_adj, phys_evidence = self._validate_tvs_physics(evidence)
        elif signature_type == "mesocyclone":
            validation, reasons, conf_adj, phys_evidence = self._validate_meso_physics(evidence)
        elif signature_type == "debris_ball":
            validation, reasons, conf_adj, phys_evidence = self._validate_debris_physics(evidence)
        else:
            validation = PhysicsValidation.SUSPICIOUS
            reasons = [f"Unknown signature type: {signature_type}"]
            conf_adj = -0.3
        
        # Additional validation if environmental data available
        if environmental_data:
            env_validation, env_reasons, env_conf_adj = self._validate_environmental(
                detection, environmental_data
            )
            reasons.extend(env_reasons)
            confidence_adj += env_conf_adj
        
        # Determine overall validation status
        is_valid = validation in [PhysicsValidation.VALID, PhysicsValidation.SUSPICIOUS]
        
        return PhysicsValidationResult(
            is_valid=is_valid,
            validation_status=validation,
            confidence_adjustment=confidence_adj,
            reasons=reasons,
            physical_evidence=physical_evidence
        )
    
    def _validate_tvs_physics(self, evidence: dict) -> Tuple[PhysicsValidation, List[str], float, dict]:
        """Validate TVS against physical constraints."""
        reasons = []
        confidence_adj = 0.0
        physical_evidence = {}
        
        # Extract values
        max_vel = evidence.get("max_velocity", 0)
        shear = evidence.get("shear", 0)
        width = evidence.get("width", 0)
        depth = evidence.get("depth", 0)
        
        # Check velocity limits
        if max_vel > self.constraints["max_tornado_velocity"]:
            reasons.append(f"Velocity {max_vel:.1f} m/s exceeds physical maximum")
            validation = PhysicsValidation.IMPOSSIBLE
        elif max_vel < self.constraints["min_tornado_velocity"]:
            reasons.append(f"Velocity {max_vel:.1f} m/s below tornado threshold")
            validation = PhysicsValidation.SUSPICIOUS
            confidence_adj -= 0.2
        else:
            validation = PhysicsValidation.VALID
        
        # Check width constraints
        if width > 0:
            if width < self.constraints["min_tornado_width"]:
                reasons.append(f"Width {width:.0f}m below minimum tornado size")
                confidence_adj -= 0.15
            elif width > self.constraints["max_tornado_width"]:
                reasons.append(f"Width {width:.0f}m exceeds typical tornado size")
                confidence_adj -= 0.1
            physical_evidence["width_valid"] = True
            
        # Check depth constraints
        if depth > 0:
            if depth < self.constraints["min_vortex_depth"]:
                reasons.append(f"Depth {depth:.0f}m too shallow for tornado")
                confidence_adj -= 0.2
            elif depth > self.constraints["max_vortex_depth"]:
                reasons.append(f"Depth {depth:.0f}m unusually deep")
            physical_evidence["depth_valid"] = True
            
        # Check shear
        if shear > self.constraints["max_shear"]:
            reasons.append(f"Shear {shear:.4f} s^-1 exceeds physical maximum")
            validation = PhysicsValidation.IMPOSSIBLE
        elif shear < self.constraints["min_significant_shear"]:
            reasons.append(f"Shear {shear:.4f} s^-1 below significant threshold")
            confidence_adj -= 0.25
            
        return validation, reasons, confidence_adj, physical_evidence
    
    def _validate_meso_physics(self, evidence: dict) -> Tuple[PhysicsValidation, List[str], float, dict]:
        """Validate mesocyclone against physical constraints."""
        reasons = []
        confidence_adj = 0.0
        physical_evidence = {}
        
        max_vel = evidence.get("max_velocity", 0)
        duration = evidence.get("duration", 0)
        depth = evidence.get("depth", 0)
        
        # Mesocyclones typically have lower velocities than tornadoes
        if max_vel > 50:  # m/s - very strong mesocyclone
            reasons.append(f"Velocity {max_vel:.1f} m/s suggests possible tornado")
            confidence_adj += 0.15  # This is actually good for tornado detection
            validation = PhysicsValidation.VALID
        elif max_vel < 15:
            reasons.append(f"Velocity {max_vel:.1f} m/s below mesocyclone threshold")
            confidence_adj -= 0.3
            validation = PhysicsValidation.SUSPICIOUS
        else:
            validation = PhysicsValidation.VALID
        
        # Duration check
        if duration > 0 and duration < 10:  # minutes
            reasons.append(f"Duration {duration:.0f}min too short for confirmed mesocyclone")
            confidence_adj -= 0.2
        
        # Depth check - mesocyclones extend through storm depth
        if depth > 0 and depth < 3000:  # 3 km
            reasons.append(f"Depth {depth:.0f}m shallower than typical mesocyclone")
            confidence_adj -= 0.15
        
        physical_evidence["duration_valid"] = duration >= 10 if duration > 0 else True
        
        return validation, reasons, confidence_adj, physical_evidence
    
    def _validate_debris_physics(self, evidence: dict) -> Tuple[PhysicsValidation, List[str], float, dict]:
        """Validate debris ball against physical constraints."""
        reasons = []
        confidence_adj = 0.0
        physical_evidence = {}
        
        correlation = evidence.get("correlation", 1.0)
        diff_polarization = evidence.get("diff_polarization", 0)
        area = evidence.get("area", 0)
        
        # Correlation coefficient should be LOW for debris (not uniform)
        if correlation > 0.7:
            reasons.append(f"Correlation {correlation:.2f} too high for debris signature")
            confidence_adj -= 0.3
            validation = PhysicsValidation.SUSPICIOUS
        elif correlation < 0.3:
            reasons.append(f"Correlation {correlation:.2f} very low - strong debris signature")
            confidence_adj += 0.2
            validation = PhysicsValidation.VALID
        else:
            validation = PhysicsValidation.VALID
        
        # Differential polarization should be HIGH for debris (varied shapes)
        if diff_polarization < 1.0:
            reasons.append(f"Diff pol {diff_polarization:.2f} dB low for debris")
            confidence_adj -= 0.2
        elif diff_polarization > 2.5:
            reasons.append(f"Diff pol {diff_polarization:.2f} dB very high - strong debris")
            confidence_adj += 0.15
        
        # Area constraints
        if area > 0 and area < 5:  # km^2
            reasons.append(f"Area {area:.1f}km² very small - may be noise")
            confidence_adj -= 0.25
        
        physical_evidence["correlation_valid"] = correlation < 0.7
        physical_evidence["diff_p_valid"] = diff_polarization > 1.0
        
        return validation, reasons, confidence_adj, physical_evidence
    
    def _validate_environmental(self, detection: DetectionResult, 
                               env_data: dict) -> Tuple[PhysicsValidation, List[str], float]:
        """Validate detection against environmental conditions."""
        reasons = []
        confidence_adj = 0.0
        
        # Check CAPE (Convective Available Potential Energy)
        cape = env_data.get("cape", 0)
        if cape > 0:
            if cape < 500:
                reasons.append(f"Low CAPE ({cape:.0f} J/kg) - weak instability")
                confidence_adj -= 0.1
            elif cape > 4000:
                reasons.append(f"Very high CAPE ({cape:.0f} J/kg) - highly unstable")
                confidence_adj += 0.1
        
        # Check bulk shear
        shear_6km = env_data.get("shear_6km", 0)
        if shear_6km > 0:
            if shear_6km < 20:  # m/s
                reasons.append(f"Low 6km shear ({shear_6km:.0f} m/s) - less favorable")
                confidence_adj -= 0.15
            elif shear_6km > 40:
                reasons.append(f"Strong 6km shear ({shear_6km:.0f} m/s) - favorable")
                confidence_adj += 0.1
        
        # Check storm relative helicity
        srh = env_data.get("srh_1km", 0)
        if srh > 0:
            if srh < 100:  # m²/s²
                reasons.append(f"Low SRH ({srh:.0f} m²/s²) - less rotation potential")
                confidence_adj -= 0.1
            elif srh > 300:
                reasons.append(f"High SRH ({srh:.0f} m²/s²) - highly favorable")
                confidence_adj += 0.15
        
        return PhysicsValidation.VALID, reasons, confidence_adj
    
    def update_state(self, detection: DetectionResult, state: KinematicState):
        """Update kinematic state tracking for trend analysis."""
        key = f"{detection.signature_type}_{detection.location}"
        self._previous_states[key] = {
            "state": state,
            "timestamp": detection.timestamp
        }
    
    def get_state_history(self, detection: DetectionResult) -> List[KinematicState]:
        """Get history of states for a detection location."""
        key = f"{detection.signature_type}_{detection.location}"
        history = []
        
        if key in self._previous_states:
            history.append(self._previous_states[key]["state"])
        
        return history
