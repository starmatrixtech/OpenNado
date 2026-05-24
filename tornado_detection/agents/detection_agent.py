"""
Detection Agent - Identifies potential tornado signatures in radar data.
"""
from dataclasses import dataclass
from typing import List, Optional
from enum import Enum
import numpy as np

from ..detection.signatures import (
    SignatureType,
    DetectedSignature,
    VelocityCoupletDetector,
    MesocycloneDetector,
    DebrisSignatureDetector,
    get_detector,
)
from ..models.radar import RadarVolume, RadarSlice


class DetectionConfidence(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


@dataclass
class DetectionResult:
    """Result from detection agent."""
    signature_type: str  # "tvs", "mesocyclone", "debris_ball"
    confidence: DetectionConfidence
    location: tuple  # (lat, lon, altitude)
    intensity: float  # Velocity or correlation coefficient
    timestamp: float
    evidence: dict  # Supporting evidence details
    false_positive_likelihood: float = 0.0  # 0-1 probability


class DetectionAgent:
    """
    Primary detection agent that identifies tornadic signatures.
    Combines multiple detection methods for robust identification.
    """
    
    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self._initialize_thresholds()
    
    def _initialize_thresholds(self):
        """Set detection thresholds from config or defaults."""
        defaults = {
            "tvs_velocity_threshold": 25.0,  # m/s (reduced for real-world data with limited coverage)
            "tvs_shear_threshold": 0.02,  # s^-1 (reduced for real data)
            "meso_velocity_threshold": 15.0,  # m/s (reduced from 30.0)
            "meso_shear_threshold": 0.002,  # s^-1 (reduced from 0.003)
            "debris_correlation_threshold": 0.6,  # (increased from 0.5)
            "debris_diff_polarization_threshold": 1.8,  # (increased from 1.5)
            "mesocyclone_velocity": 12.0,  # Reduced from 20 for better sensitivity
        }
        self.thresholds = {**defaults, **self.config.get("thresholds", {})}
    
    def analyze(self, radar_data: dict) -> List[DetectionResult]:
        """
        Analyze radar data for tornadic signatures.
        
        Args:
            radar_data: Dictionary containing radar measurements including:
                - velocity: Velocity data array
                - correlation: Correlation coefficient data
                - diff_polarization: Differential polarization data
                - reflectivity: Reflectivity data array (optional)
                - location: Radar location info
                - timestamp: Current timestamp
                - range_gate: Range gate information
                
        Returns:
            List of DetectionResult objects for detected signatures
        """
        results = []
        
        # Extract data
        velocity = radar_data.get("velocity", np.array([]))
        correlation = radar_data.get("correlation", np.array([]))
        diff_polarization = radar_data.get("diff_polarization", np.array([]))
        reflectivity = radar_data.get("reflectivity", None)
        location = radar_data.get("location", (0, 0, 0))
        timestamp = radar_data.get("timestamp", 0)
        
        # Detect TVS (Tornado Vortex Signature)
        tvs_results = self._detect_tvs(velocity, reflectivity, location, timestamp)
        results.extend(tvs_results)
        
        # Detect Mesocyclone
        meso_results = self._detect_mesocyclone(velocity, reflectivity, location, timestamp)
        results.extend(meso_results)
        
        # Detect Debris Ball
        if len(correlation) > 0 and len(diff_polarization) > 0:
            debris_results = self._detect_debris_ball(
                correlation, diff_polarization, location, timestamp
            )
            results.extend(debris_results)
        
        return results
    
    def _detect_tvs(self, velocity: np.ndarray, reflectivity: np.ndarray, location: tuple, timestamp: float) -> List[DetectionResult]:
        """Detect Tornado Vortex Signatures using velocity couplet detection."""
        results = []
        
        if len(velocity) == 0:
            return results
        
        # Filter out invalid values (missing data, ground clutter, etc.)
        # Valid velocity is typically > -1000 m/s (NEXRAD missing value is -32000)
        valid_mask = velocity > -1000
        valid_velocity = velocity[valid_mask]
        
        if len(valid_velocity) == 0:
            return results
        
        # Simple velocity couplet detection
        # Look for adjacent gates with strong velocity differences
        velocity_diff = np.abs(np.diff(valid_velocity.flatten()))
        max_diff_idx = np.argmax(velocity_diff)
        max_diff = velocity_diff[max_diff_idx]
        
        # Threshold for TVS detection (can be tuned)
        # Use the configured tvs_velocity_threshold or default to 25 m/s (reduced for real data)
        tvs_threshold = self.thresholds.get("tvs_velocity_threshold", 25)
        
        if max_diff > tvs_threshold:
            # Calculate metrics using only valid velocity data
            max_inbound = np.min(valid_velocity)
            max_outbound = np.max(valid_velocity)
            velocity_difference = max_outbound - max_inbound
            
            # Calculate shear properly: velocity gradient (s⁻¹)
            # Shear = velocity difference / distance (in meters)
            # Gate spacing is ~250m, so shear = velocity_diff / 250m = velocity_diff / 250 s⁻¹
            gate_spacing_m = 250  # Typical NEXRAD gate spacing in meters
            shear = velocity_difference / gate_spacing_m if gate_spacing_m > 0 else 0
            
            # CRITICAL: Check if there's significant reflectivity (storm structure)
            # If reflectivity data is available, verify the couplet is in a real storm
            if reflectivity is not None:
                valid_ref_mask = reflectivity > -1000  # Valid reflectivity
                valid_ref = reflectivity[valid_ref_mask]
                
                if len(valid_ref) > 0:
                    # Check if there's significant storm structure
                    # For real-world NEXRAD data with limited coverage, use a more lenient threshold
                    # Require at least 0.05% of points with reflectivity > 20 dBZ (was 1%)
                    high_ref_count = np.sum(valid_ref > 20)
                    total_valid = len(valid_ref)
                    
                    if total_valid > 0 and (high_ref_count / total_valid) < 0.0005:
                        # Less than 0.05% of valid points have significant reflectivity
                        # This is likely noise, not a real storm
                        return results
                    
                    # Also check if the velocity couplet locations have significant reflectivity
                    # Find max/min velocity positions in the original array
                    valid_indices = np.where(valid_mask)[0] if hasattr(valid_mask, '__len__') else np.arange(len(valid_mask))
                    if len(valid_indices) > 0:
                        max_vel_idx = valid_indices[np.argmax(valid_velocity)]
                        min_vel_idx = valid_indices[np.argmin(valid_velocity)]
                        
                        # Check reflectivity at these positions
                        ref_at_max = reflectivity.flat[max_vel_idx] if max_vel_idx < reflectivity.size else -999
                        ref_at_min = reflectivity.flat[min_vel_idx] if min_vel_idx < reflectivity.size else -999
                        
                        # If BOTH locations have very low reflectivity (< 10 dBZ), it might be noise
                        # But allow detection if there's any storm structure elsewhere
                        if ref_at_max < 10 and ref_at_min < 10 and high_ref_count < 100:
                            return results
            
            confidence = self._assess_tvs_confidence(
                {"max_velocity": max_outbound, "shear": shear, "width": 2, "depth": 1},
                valid_velocity
            )
            false_positive_prob = self._estimate_tvs_false_positive(
                {"max_velocity": max_outbound, "shear": shear}
            )
            
            result = DetectionResult(
                signature_type="tvs",
                confidence=confidence,
                location=location,
                intensity=max_outbound,
                timestamp=timestamp,
                evidence={
                    "max_velocity": float(max_outbound),
                    "shear": float(shear),
                    "width": 2.0,
                    "depth": 1.0,
                    "velocity_difference": float(velocity_difference),
                },
                false_positive_likelihood=false_positive_prob
            )
            results.append(result)
        
        return results
    
    def _detect_mesocyclone(self, velocity: np.ndarray, reflectivity: np.ndarray = None, location: tuple = None, timestamp: float = None) -> List[DetectionResult]:
        """Detect Mesocyclone signatures using rotation detection."""
        results = []
        
        if len(velocity) == 0:
            return results
        
        # Filter out invalid values
        valid_mask = velocity > -1000
        valid_velocity = velocity[valid_mask]
        
        if len(valid_velocity) == 0:
            return results
        
        # Check reflectivity filter if available
        if reflectivity is not None:
            valid_ref = reflectivity[reflectivity > -1000]
            if len(valid_ref) > 0:
                high_ref_count = np.sum(valid_ref > 20)
                total_valid = len(valid_ref)
                
                if total_valid > 0 and (high_ref_count / total_valid) < 0.01:
                    # Less than 1% of valid points have significant reflectivity
                    # This is likely noise, not a real storm
                    return results
        
        # Use the MesocycloneDetector from signatures
        try:
            detector = get_detector(SignatureType.MESOCYCLONE)
            # For now, create a simple mock volume - in production this would be a real RadarVolume
            # This is a simplified detection based on velocity shear
            max_velocity = np.max(np.abs(valid_velocity))  # Use filtered velocity
            meso_threshold = self.thresholds.get("mesocyclone_velocity", 20)
            
            if max_velocity > meso_threshold:
                # Simple mesocyclone detection based on velocity magnitude
                confidence = self._assess_meso_confidence({
                    "max_velocity": max_velocity,
                    "shear": max_velocity * 0.5,
                    "duration": 0,
                    "depth": 1
                })
                
                result = DetectionResult(
                    signature_type="mesocyclone",
                    confidence=confidence,
                    location=location,
                    intensity=max_velocity,
                    timestamp=timestamp,
                    evidence={
                        "max_velocity": float(max_velocity),
                        "shear": float(max_velocity * 0.5),
                        "duration": 0.0,
                        "depth": 1.0,
                    },
                    false_positive_likelihood=0.2
                )
                results.append(result)
        except Exception:
            # Fallback: simple mesocyclone detection
            max_velocity = np.max(np.abs(velocity))
            meso_threshold = self.thresholds.get("mesocyclone_velocity", 20)
            
            if max_velocity > meso_threshold:
                confidence = self._assess_meso_confidence({
                    "max_velocity": max_velocity,
                    "shear": max_velocity * 0.5
                })
                
                result = DetectionResult(
                    signature_type="mesocyclone",
                    confidence=confidence,
                    location=location,
                    intensity=max_velocity,
                    timestamp=timestamp,
                    evidence={
                        "max_velocity": float(max_velocity),
                        "shear": float(max_velocity * 0.5),
                        "duration": 0.0,
                        "depth": 1.0,
                    },
                    false_positive_likelihood=0.2
                )
                results.append(result)
        
        return results
    
    def _detect_debris_ball(self, correlation: np.ndarray, diff_polarization: np.ndarray, 
                          location: tuple, timestamp: float) -> List[DetectionResult]:
        """Detect debris balls indicating tornado debris."""
        results = []
        
        if len(correlation) == 0 or len(diff_polarization) == 0:
            return results
        
        # Debris signature: low correlation, high reflectivity, near-zero ZDR
        # Simplified detection based on correlation threshold
        debris_threshold = self.thresholds.get("debris_correlation", 0.85)
        
        # Find regions with low correlation (potential debris)
        low_correlation_mask = correlation < debris_threshold
        debris_area = np.sum(low_correlation_mask)
        
        if debris_area > 0:
            # Calculate debris metrics
            mean_correlation = np.mean(correlation[low_correlation_mask])
            mean_diff_pol = np.mean(diff_polarization[low_correlation_mask]) if len(diff_polarization) > 0 else 0
            
            confidence = self._assess_debris_confidence({
                "correlation": mean_correlation,
                "diff_polarization": mean_diff_pol,
                "area": debris_area
            })
            
            result = DetectionResult(
                signature_type="debris",
                confidence=confidence,
                location=location,
                intensity=1 - mean_correlation,  # Higher intensity for lower correlation
                timestamp=timestamp,
                evidence={
                    "mean_correlation": float(mean_correlation),
                    "mean_diff_polarization": float(mean_diff_pol),
                    "debris_area": float(debris_area),
                },
                false_positive_likelihood=0.15
            )
            results.append(result)
        
        return results
    
    def _assess_tvs_confidence(self, detection: dict, velocity: np.ndarray) -> DetectionConfidence:
        """Assess confidence level for TVS detection."""
        velocity_threshold = self.thresholds["tvs_velocity_threshold"]
        shear_threshold = self.thresholds["tvs_shear_threshold"]
        
        max_vel = detection.get("max_velocity", 0)
        shear = detection.get("shear", 0)
        
        if max_vel >= velocity_threshold * 1.5 and shear >= shear_threshold * 1.5:
            return DetectionConfidence.VERY_HIGH
        elif max_vel >= velocity_threshold and shear >= shear_threshold:
            return DetectionConfidence.HIGH
        elif max_vel >= velocity_threshold * 0.8 or shear >= shear_threshold * 0.8:
            return DetectionConfidence.MEDIUM
        else:
            return DetectionConfidence.LOW
    
    def _assess_meso_confidence(self, detection: dict) -> DetectionConfidence:
        """Assess confidence level for mesocyclone detection."""
        velocity_threshold = self.thresholds["meso_velocity_threshold"]
        duration = detection.get("duration", 0)
        
        max_vel = detection.get("max_velocity", 0)
        
        if max_vel >= velocity_threshold * 1.5 and duration >= 30:  # 30 min
            return DetectionConfidence.VERY_HIGH
        elif max_vel >= velocity_threshold and duration >= 20:
            return DetectionConfidence.HIGH
        elif max_vel >= velocity_threshold * 0.8:
            return DetectionConfidence.MEDIUM
        else:
            return DetectionConfidence.LOW
    
    def _assess_debris_confidence(self, detection: dict) -> DetectionConfidence:
        """Assess confidence level for debris ball detection."""
        corr_threshold = self.thresholds["debris_correlation_threshold"]
        diff_p_threshold = self.thresholds["debris_diff_polarization_threshold"]
        
        corr = detection.get("correlation", 0)
        diff_p = detection.get("diff_polarization", 0)
        
        if corr <= corr_threshold * 0.7 and diff_p >= diff_p_threshold * 1.5:
            return DetectionConfidence.VERY_HIGH
        elif corr <= corr_threshold and diff_p >= diff_p_threshold:
            return DetectionConfidence.HIGH
        elif corr <= corr_threshold * 1.2 or diff_p >= diff_p_threshold * 0.8:
            return DetectionConfidence.MEDIUM
        else:
            return DetectionConfidence.LOW
    
    def _estimate_tvs_false_positive(self, detection: dict) -> float:
        """Estimate probability of TVS being a false positive."""
        # Factors that increase false positive likelihood:
        # - Very narrow width (could be noise)
        # - Edge of radar beam
        # - Single gate detection
        width = detection.get("width", 0)
        depth = detection.get("depth", 0)
        
        fp_prob = 0.0
        
        # Very narrow signatures may be noise
        if width < 200:  # meters
            fp_prob += 0.3
        
        # Shallow depth may indicate artifact
        if depth < 500:  # meters
            fp_prob += 0.2
        
        return min(fp_prob, 1.0)
    
    def _estimate_meso_false_positive(self, detection: dict) -> float:
        """Estimate probability of mesocyclone being a false positive."""
        fp_prob = 0.0
        
        # Short duration mesocyclones are less reliable
        duration = detection.get("duration", 0)
        if duration < 10:  # minutes
            fp_prob += 0.3
        
        return min(fp_prob, 1.0)
    
    def _estimate_debris_false_positive(self, detection: dict) -> float:
        """Estimate probability of debris ball being a false positive."""
        fp_prob = 0.0
        
        # Small area detections may be noise
        area = detection.get("area", 0)
        if area < 10:  # km^2
            fp_prob += 0.25
        
        return min(fp_prob, 1.0)
