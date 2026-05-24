"""
False-Positive Filtering Agent - Identifies and filters radar artifacts.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from enum import Enum


class ArtifactType(Enum):
    GEOMETRY = "geometry"  # Beam geometry artifacts
    RANGE_FOLDING = "range_folding"  # Velocity aliasing
    NOISE = "noise"  # Random noise
    TERRAIN = "terrain"  # Terrain blockage
    ANOMALOUS_PROPAGATION = "anomalous_propagation"  # AP
    GROUND_CLUTTER = "ground_clutter"
    UNKNOWN = "unknown"


@dataclass
class ArtifactDetection:
    """Detected radar artifact."""
    artifact_type: ArtifactType
    severity: float  # 0-1, higher = more severe
    location: tuple
    evidence: dict
    description: str


@dataclass
class FilteringDecision:
    """Decision about whether to filter a detection."""
    should_filter: bool
    confidence: float  # 0-1, confidence in the decision
    reasons: List[str]
    artifacts: List[ArtifactDetection]
    adjusted_confidence: float  # Original confidence after filtering


class FalsePositiveFilterAgent:
    """
    Filters out false positive detections caused by radar artifacts.
    Uses multiple criteria to identify non-meteorological signatures.
    """
    
    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self._initialize_thresholds()
    
    def _initialize_thresholds(self):
        """Set filtering thresholds from config or defaults."""
        defaults = {
            # Range-based thresholds
            "max_reliable_range_km": 230,  # Beyond this, artifacts more likely
            "min_elevation_angle": 0.5,  # degrees
            "beam_spreading_factor": 1.2,
            
            # Velocity thresholds for aliasing
            "nyquist_velocity": 30.0,  # m/s
            "aliasing_threshold": 0.8,  # % of nyquist
            
            # Correlation thresholds for clutter
            "clutter_correlation_threshold": 0.95,
            "clutter_diff_polarization_threshold": 0.5,
            
            # Geometry thresholds
            "beam_height_min_km": 1.0,
            "beam_height_max_km": 20.0,
            
            # Noise thresholds
            "signal_to_noise_min_db": 18,
        }
        self.thresholds = {**defaults, **self.config.get("thresholds", {})}
    
    def evaluate(self, detection, radar_context: dict) -> FilteringDecision:
        """
        Evaluate whether a detection is likely a false positive.
        
        Args:
            detection: DetectionResult from detection agent
            radar_context: Radar context including:
                - range_km: Distance from radar
                - elevation_angle: Elevation angle in degrees
                - beam_height_km: Height of radar beam
                - signal_to_noise: Signal to noise ratio in dB
                - velocity: Velocity data
                - correlation: Correlation coefficient
                - diff_polarization: Differential polarization
                
        Returns:
            FilteringDecision with filtering recommendation
        """
        artifacts = []
        reasons = []
        confidence_reduction = 0.0
        
        # Check range-related artifacts
        range_km = radar_context.get("range_km", 0)
        if range_km is not None and (isinstance(range_km, (int, float)) and range_km > 0 or 
                                      hasattr(range_km, '__len__') and len(range_km) > 0):
            range_artifacts, range_reasons = self._check_range_artifacts(
                detection, radar_context
            )
            artifacts.extend(range_artifacts)
            reasons.extend(range_reasons)
            confidence_reduction += sum(a.severity * 0.3 for a in range_artifacts)
        
        # Check geometry artifacts
        geom_artifacts, geom_reasons = self._check_geometry_artifacts(radar_context)
        artifacts.extend(geom_artifacts)
        reasons.extend(geom_reasons)
        confidence_reduction += sum(a.severity * 0.25 for a in geom_artifacts)
        
        # Check noise
        noise_artifacts, noise_reasons = self._check_noise_artifacts(radar_context)
        artifacts.extend(noise_artifacts)
        reasons.extend(noise_reasons)
        confidence_reduction += sum(a.severity * 0.2 for a in noise_artifacts)
        
        # Check terrain blockage
        terrain_artifacts, terrain_reasons = self._check_terrain_artifacts(radar_context)
        artifacts.extend(terrain_artifacts)
        reasons.extend(terrain_reasons)
        confidence_reduction += sum(a.severity * 0.3 for a in terrain_artifacts)
        
        # Check velocity aliasing
        alias_artifacts, alias_reasons = self._check_velocity_aliasing(radar_context)
        artifacts.extend(alias_artifacts)
        reasons.extend(alias_reasons)
        confidence_reduction += sum(a.severity * 0.35 for a in alias_artifacts)
        
        # Determine if should filter
        should_filter = confidence_reduction > 0.6
        
        # Convert DetectionConfidence enum to string, then to numeric value
        conf_enum = detection.confidence.value if hasattr(detection.confidence, 'value') else detection.confidence
        if isinstance(conf_enum, str):
            conf_str = conf_enum
        else:
            conf_str = str(conf_enum)
        
        confidence_map = {
            "very_high": 0.95,
            "high": 0.8,
            "medium": 0.6,
            "low": 0.4,
            "DetectionConfidence.VERY_HIGH": 0.95,
            "DetectionConfidence.HIGH": 0.8,
            "DetectionConfidence.MEDIUM": 0.6,
            "DetectionConfidence.LOW": 0.4,
        }
        original_conf = confidence_map.get(conf_str, 0.6)
        adjusted_confidence = original_conf * (1 - confidence_reduction)
        
        decision_confidence = 1.0 - min(confidence_reduction, 0.9)
        
        return FilteringDecision(
            should_filter=should_filter,
            confidence=decision_confidence,
            reasons=reasons,
            artifacts=artifacts,
            adjusted_confidence=adjusted_confidence
        )
    
    def _check_range_artifacts(self, detection, radar_context: dict) -> Tuple[List[ArtifactDetection], List[str]]:
        """Check for range-related artifacts."""
        artifacts = []
        reasons = []
        
        range_km = radar_context.get("range_km", 0)
        max_reliable = self.thresholds["max_reliable_range_km"]
        
        # Handle array vs scalar
        if hasattr(range_km, '__len__'):
            max_range = float(np.max(range_km)) if len(range_km) > 0 else 0
        else:
            max_range = float(range_km) if range_km else 0
        
        if max_range > max_reliable:
            # Beyond reliable range - beam spreading and attenuation
            severity = min((max_range - max_reliable) / 100, 0.8)
            artifacts.append(ArtifactDetection(
                artifact_type=ArtifactType.GEOMETRY,
                severity=severity,
                location=detection.location,
                evidence={"range_km": max_range, "max_reliable_km": max_reliable},
                description=f"Beyond reliable range ({max_range:.0f}km > {max_reliable}km)"
            ))
            reasons.append(f"Detection beyond reliable range: {max_range:.0f}km")
        
        return artifacts, reasons
    
    def _check_geometry_artifacts(self, radar_context: dict) -> Tuple[List[ArtifactDetection], List[str]]:
        """Check for beam geometry artifacts."""
        artifacts = []
        reasons = []
        
        beam_height_km = radar_context.get("beam_height_km", 0)
        elevation_angle = radar_context.get("elevation_angle", 0)
        
        # Handle array vs scalar for elevation_angle
        if hasattr(elevation_angle, '__len__'):
            min_elevation = float(np.min(elevation_angle)) if len(elevation_angle) > 0 else 0
        else:
            min_elevation = float(elevation_angle) if elevation_angle else 0
        
        # Low elevation angles prone to AP and ground clutter
        if min_elevation < self.thresholds["min_elevation_angle"]:
            severity = 0.4 if min_elevation < 0.3 else 0.2
            artifacts.append(ArtifactDetection(
                artifact_type=ArtifactType.ANOMALOUS_PROPAGATION,
                severity=severity,
                location=(0, 0, 0),
                evidence={"elevation_angle": min_elevation},
                description=f"Very low elevation angle ({min_elevation:.2f}°)"
            ))
            reasons.append(f"Low elevation angle ({min_elevation:.2f}°) increases AP risk")
        
        # Handle array vs scalar for beam_height_km
        if hasattr(beam_height_km, '__len__'):
            max_beam_height = float(np.max(beam_height_km)) if len(beam_height_km) > 0 else 0
        else:
            max_beam_height = float(beam_height_km) if beam_height_km else 0
        
        # Beam height constraints
        if max_beam_height > 0:
            if max_beam_height < self.thresholds["beam_height_min_km"]:
                artifacts.append(ArtifactDetection(
                    artifact_type=ArtifactType.GROUND_CLUTTER,
                    severity=0.3,
                    location=(0, 0, 0),
                    evidence={"beam_height_km": max_beam_height},
                    description=f"Beam too low ({max_beam_height:.1f}km)"
                ))
                reasons.append(f"Low beam height ({max_beam_height:.1f}km) - ground clutter risk")
            elif max_beam_height > self.thresholds["beam_height_max_km"]:
                artifacts.append(ArtifactDetection(
                    artifact_type=ArtifactType.GEOMETRY,
                    severity=0.2,
                    location=(0, 0, 0),
                    evidence={"beam_height_km": max_beam_height},
                    description=f"Beam too high ({max_beam_height:.1f}km)"
                ))
                reasons.append(f"High beam height ({max_beam_height:.1f}km) - may miss low-level features")
        
        return artifacts, reasons
    
    def _check_noise_artifacts(self, radar_context: dict) -> Tuple[List[ArtifactDetection], List[str]]:
        """Check for noise-related artifacts."""
        artifacts = []
        reasons = []
        
        snr = radar_context.get("signal_to_noise", 0)
        min_snr = self.thresholds["signal_to_noise_min_db"]
        
        # Handle array vs scalar
        if hasattr(snr, '__len__'):
            min_snr_val = float(np.min(snr)) if len(snr) > 0 else 0
        else:
            min_snr_val = float(snr) if snr else 0
        
        if min_snr_val > 0 and min_snr_val < min_snr:
            severity = min((min_snr - min_snr_val) / 10, 0.7)
            artifacts.append(ArtifactDetection(
                artifact_type=ArtifactType.NOISE,
                severity=severity,
                location=(0, 0, 0),
                evidence={"signal_to_noise": min_snr_val, "min_snr": min_snr},
                description=f"Low signal-to-noise ratio ({min_snr_val:.1f}dB)"
            ))
            reasons.append(f"Low SNR ({min_snr_val:.1f}dB) - possible noise artifact")
        
        return artifacts, reasons
    
    def _check_terrain_artifacts(self, radar_context: dict) -> Tuple[List[ArtifactDetection], List[str]]:
        """Check for terrain-related artifacts."""
        artifacts = []
        reasons = []
        
        terrain_blockage = radar_context.get("terrain_blockage", 0)
        
        if terrain_blockage > 0.3:
            severity = min(terrain_blockage, 0.8)
            artifacts.append(ArtifactDetection(
                artifact_type=ArtifactType.TERRAIN,
                severity=severity,
                location=(0, 0, 0),
                evidence={"terrain_blockage": terrain_blockage},
                description=f"Terrain blockage ({terrain_blockage:.1%})"
            ))
            reasons.append(f"Terrain blockage ({terrain_blockage:.1%}) affects signal quality")
        
        return artifacts, reasons
    
    def _check_velocity_aliasing(self, radar_context: dict) -> Tuple[List[ArtifactDetection], List[str]]:
        """Check for velocity aliasing (folding)."""
        artifacts = []
        reasons = []
        
        velocity = radar_context.get("velocity", np.array([]))
        nyquist = self.thresholds["nyquist_velocity"]
        aliasing_threshold = self.thresholds["aliasing_threshold"]
        
        if len(velocity) > 0:
            max_vel = np.max(np.abs(velocity))
            aliasing_ratio = max_vel / nyquist if nyquist > 0 else 0
            
            if aliasing_ratio > aliasing_threshold:
                severity = min((aliasing_ratio - aliasing_threshold) / 0.5, 0.7)
                artifacts.append(ArtifactDetection(
                    artifact_type=ArtifactType.RANGE_FOLDING,
                    severity=severity,
                    location=(0, 0, 0),
                    evidence={
                        "max_velocity": max_vel,
                        "nyquist_velocity": nyquist,
                        "aliasing_ratio": aliasing_ratio
                    },
                    description=f"Possible velocity aliasing (ratio: {aliasing_ratio:.2f})"
                ))
                reasons.append(f"Possible velocity aliasing (max {max_vel:.1f}m/s vs nyquist {nyquist}m/s)")
        
        return artifacts, reasons
    
    def filter_detection_batch(self, detections: List, radar_contexts: List[dict]) -> List[FilteringDecision]:
        """Evaluate multiple detections."""
        decisions = []
        for detection, context in zip(detections, radar_contexts):
            decision = self.evaluate(detection, context)
            decisions.append(decision)
        return decisions
