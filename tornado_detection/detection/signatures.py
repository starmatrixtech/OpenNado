"""Radar signature definitions and detection interfaces.

Each signature type represents a known tornadic precursor identifiable
from polarimetric radar data. The interface is designed so rule-based
and ML-based detectors can both implement the same contract.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

import numpy as np

from tornado_detection.models.radar import (
    DetectedSignature,
    RadarField,
    RadarSlice,
    RadarVolume,
)


class SignatureType(str, Enum):
    """Types of tornadic radar signatures.

    Early indicators (preferred for lead time):
        VELOCITY_COUPLET — Adjacent inbound/outbound velocities indicating rotation
        ROTATION_SHEAR — High velocity shear in a localized region
        MESOCYCLONE — Persistent mid-level rotation (>10 min)
        HOOK_ECHO — Reflectivity hook pattern wrapping around rotation
        BWER — Bounded weak echo region indicating strong updraft

    Confirmation indicators (lower lead time but high confidence):
        DEBRIS_SIGNATURE — Dual-pol debris ball (low rho_hV, high DBZ, near-zero ZDR)
    """

    VELOCITY_COUPLET = "velocity_couplet"
    ROTATION_SHEAR = "rotation_shear"
    MESOCYCLONE = "mesocyclone"
    HOOK_ECHO = "hook_echo"
    BWER = "bwer"
    DEBRIS_SIGNATURE = "debris_signature"


# ---------------------------------------------------------------------------
# Signature-specific metric containers
# ---------------------------------------------------------------------------

@dataclass
class VelocityCoupletMetrics:
    """Metrics for a velocity couplet detection.

    Attributes:
        max_inbound: Maximum inbound velocity (negative, m/s).
        max_outbound: Maximum outbound velocity (positive, m/s).
        velocity_difference: Difference between max outbound and inbound (m/s).
        separation_km: Distance between inbound and outbound maxima (km).
        estimated_rotation_rate: Vortex rotation rate (1/s).
        estimated_vorticity: Estimated vorticity (1/s).
        elevation: Elevation angle where detected (degrees).
        gate_count: Number of gates in the couplet.
    """

    max_inbound: float = 0.0
    max_outbound: float = 0.0
    velocity_difference: float = 0.0
    separation_km: float = 0.0
    estimated_rotation_rate: float = 0.0
    estimated_vorticity: float = 0.0
    elevation: float = 0.0
    gate_count: int = 0

    def to_dict(self) -> dict[str, float]:
        return {k: float(v) if isinstance(v, (int, float)) else v
                for k, v in self.__dict__.items()}


@dataclass
class HookEchoMetrics:
    """Metrics for a hook echo detection.

    Attributes:
        hook_angle: Angular extent of the hook in degrees.
        hook_reflectivity: Mean reflectivity in the hook region (dBZ).
        core_reflectivity: Mean reflectivity in the storm core (dBZ).
        wrap_angle: How far the hook wraps around the rotation center (degrees).
        rdb: Reflectivity difference between hook and opposite side (dBZ).
    """

    hook_angle: float = 0.0
    hook_reflectivity: float = 0.0
    core_reflectivity: float = 0.0
    wrap_angle: float = 0.0
    rdb: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {k: float(v) if isinstance(v, (int, float)) else v
                for k, v in self.__dict__.items()}


@dataclass
class BWERMetrics:
    """Metrics for a Bounded Weak Echo Region.

    Attributes:
        weak_echo_max_dbz: Maximum reflectivity in the weak echo region (dBZ).
        surrounding_min_dbz: Minimum reflectivity in the surrounding region (dBZ).
        contrast_dbz: Reflectivity contrast between surrounding and weak echo (dBZ).
        weak_echo_area_km2: Area of the weak echo region (km²).
        height_base_km: Base height of the BWER (km AGL).
        height_top_km: Top height of the BWER (km AGL).
    """

    weak_echo_max_dbz: float = 0.0
    surrounding_min_dbz: float = 0.0
    contrast_dbz: float = 0.0
    weak_echo_area_km2: float = 0.0
    height_base_km: float = 0.0
    height_top_km: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {k: float(v) if isinstance(v, (int, float)) else v
                for k, v in self.__dict__.items()}


@dataclass
class DebrisSignatureMetrics:
    """Metrics for a dual-pol debris signature.

    Attributes:
        mean_rho_hv: Mean correlation coefficient in the debris region.
        min_rho_hv: Minimum correlation coefficient in the debris region.
        mean_dbz: Mean reflectivity in the debris region (dBZ).
        max_dbz: Maximum reflectivity in the debris region (dBZ).
        mean_zdr: Mean differential reflectivity in the debris region (dB).
        debris_area_km2: Area of the debris signature (km²).
        edrx: Enhanced Debris eXtreme index (composite score).
    """

    mean_rho_hv: float = 1.0
    min_rho_hv: float = 1.0
    mean_dbz: float = 0.0
    max_dbz: float = 0.0
    mean_zdr: float = 0.0
    debris_area_km2: float = 0.0
    edrx: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {k: float(v) if isinstance(v, (int, float)) else v
                for k, v in self.__dict__.items()}


@dataclass
class RotationShearMetrics:
    """Metrics for rotation shear detection.

    Attributes:
        shear_rate: Velocity shear rate (1/s).
        area_km2: Area of the shear region (km²).
        max_velocity: Maximum velocity in the region (m/s).
        min_velocity: Minimum velocity in the region (m/s).
        persistence_minutes: How long the shear has been present (min).
    """

    shear_rate: float = 0.0
    area_km2: float = 0.0
    max_velocity: float = 0.0
    min_velocity: float = 0.0
    persistence_minutes: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {k: float(v) if isinstance(v, (int, float)) else v
                for k, v in self.__dict__.items()}


# ---------------------------------------------------------------------------
# Threshold configuration
# ---------------------------------------------------------------------------

@dataclass
class DetectionThresholds:
    """Configurable thresholds for signature detection.

    These values are starting points based on operational radar algorithms
    (NSSL EDTH, EDSD, TSR). They should be tuned on TorNet data.
    """

    # Velocity couplet
    vc_min_velocity_diff: float = 20.0  # m/s difference
    vc_max_separation: float = 16.0     # km between maxima
    vc_min_vorticity: float = 1e-3      # 1/s

    # Rotation shear
    rs_min_shear: float = 0.005         # 1/s
    rs_min_area: float = 5.0            # km²

    # Mesocyclone
    mc_min_duration: float = 10.0       # minutes of persistence
    mc_min_vorticity: float = 0.5e-3    # 1/s

    # Hook echo
    he_min_wrap_angle: float = 30.0     # degrees
    he_min_rdb: float = 10.0           # dBZ contrast

    # BWER
    bwer_min_contrast: float = 15.0     # dBZ contrast
    bwer_max_weak_echo: float = 20.0    # dBZ max in weak region

    # Debris signature
    ds_max_rho_hv: float = 0.85         # correlation coefficient threshold
    ds_min_dbz: float = 30.0            # dBZ minimum
    ds_zdr_range: tuple[float, float] = (-2.0, 2.0)  # dB range for near-zero ZDR


# ---------------------------------------------------------------------------
# Signature detector interface
# ---------------------------------------------------------------------------

class SignatureDetector(abc.ABC):
    """Abstract base class for radar signature detectors.

    Each detector looks for one type of tornadic signature.
    Implementations can be rule-based, ML-based, or hybrid.
    """

    signature_type: SignatureType

    @abc.abstractmethod
    def detect(
        self,
        volume: RadarVolume,
        thresholds: DetectionThresholds | None = None,
    ) -> list[DetectedSignature]:
        """Run detection on a single radar volume.

        Args:
            volume: Complete radar volume with all fields and elevations.
            thresholds: Optional custom thresholds. Uses defaults if None.

        Returns:
            List of detected signatures (may be empty).
        """
        ...

    def detect_sequence(
        self,
        volumes: list[RadarVolume],
        thresholds: DetectionThresholds | None = None,
    ) -> list[list[DetectedSignature]]:
        """Run detection on a sequence of volumes (time series).

        Default implementation calls detect() on each volume independently.
        Subclasses can override to use temporal information.

        Args:
            volumes: Ordered list of radar volumes.
            thresholds: Optional custom thresholds.

        Returns:
            List of detection results, one per volume.
        """
        return [self.detect(v, thresholds) for v in volumes]

    def compute_metrics(self, signature: DetectedSignature) -> dict[str, float]:
        """Compute detailed metrics for a detected signature.

        Override to provide signature-specific metric computation.

        Args:
            signature: A detected signature with basic information.

        Returns:
            Dictionary of metric name to value.
        """
        return signature.metrics


# ---------------------------------------------------------------------------
# Concrete detectors (stubs — implementations come later)
# ---------------------------------------------------------------------------

class VelocityCoupletDetector(SignatureDetector):
    """Detect velocity couplets in radial velocity data.

    A velocity couplet consists of adjacent inbound (negative) and
    outbound (positive) velocity maxima separated by a zero-velocity
    line, indicating rotation in the storm.

    Detection strategy:
    1. Scan low-elevation velocity slices (0.5°-1.5°)
    2. Find local velocity extrema within search windows
    3. Check separation, velocity difference, and estimated vorticity
    4. Filter by thresholds
    """

    signature_type = SignatureType.VELOCITY_COUPLET

    def detect(
        self,
        volume: RadarVolume,
        thresholds: DetectionThresholds | None = None,
    ) -> list[DetectedSignature]:
        # TODO: Implement velocity couplet detection algorithm
        return []


class RotationShearDetector(SignatureDetector):
    """Detect rotation shear patterns in radial velocity.

    Computes azimuthal and range shear to identify rotating updrafts.
    """

    signature_type = SignatureType.ROTATION_SHEAR

    def detect(
        self,
        volume: RadarVolume,
        thresholds: DetectionThresholds | None = None,
    ) -> list[DetectedSignature]:
        # TODO: Implement rotation shear detection
        return []


class MesocycloneDetector(SignatureDetector):
    """Detect persistent mesocyclones across time.

    A mesocyclone is a sustained mid-level rotation lasting at least
    10 minutes. Requires temporal tracking across volumes.
    """

    signature_type = SignatureType.MESOCYCLONE

    def detect(
        self,
        volume: RadarVolume,
        thresholds: DetectionThresholds | None = None,
    ) -> list[DetectedSignature]:
        # TODO: Implement mesocyclone detection
        return []


class HookEchoDetector(SignatureDetector):
    """Detect hook echo patterns in reflectivity data.

    A hook echo appears as a reflectivity maximum wrapping around
    the rotation center, typically at low elevations.
    """

    signature_type = SignatureType.HOOK_ECHO

    def detect(
        self,
        volume: RadarVolume,
        thresholds: DetectionThresholds | None = None,
    ) -> list[DetectedSignature]:
        # TODO: Implement hook echo detection
        return []


class BWERDetector(SignatureDetector):
    """Detect Bounded Weak Echo Regions.

    A BWER appears as a region of weak reflectivity surrounded by
    a ring of stronger reflectivity, indicating a strong updraft
    carrying the radar beam above precipitating regions.
    """

    signature_type = SignatureType.BWER

    def detect(
        self,
        volume: RadarVolume,
        thresholds: DetectionThresholds | None = None,
    ) -> list[DetectedSignature]:
        # TODO: Implement BWER detection
        return []


class DebrisSignatureDetector(SignatureDetector):
    """Detect dual-pol debris signatures.

    A debris signature shows:
    - Low correlation coefficient (rho_hV < 0.85)
    - High reflectivity (DBZ > 30)
    - Near-zero differential reflectivity (ZDR ~ 0 dB)

    This confirms a tornado is on the ground but has low lead time.
    """

    signature_type = SignatureType.DEBRIS_SIGNATURE

    def detect(
        self,
        volume: RadarVolume,
        thresholds: DetectionThresholds | None = None,
    ) -> list[DetectedSignature]:
        # TODO: Implement debris signature detection
        return []


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

# Map of signature types to their detector classes
DETECTOR_REGISTRY: dict[SignatureType, type[SignatureDetector]] = {
    SignatureType.VELOCITY_COUPLET: VelocityCoupletDetector,
    SignatureType.ROTATION_SHEAR: RotationShearDetector,
    SignatureType.MESOCYCLONE: MesocycloneDetector,
    SignatureType.HOOK_ECHO: HookEchoDetector,
    SignatureType.BWER: BWERDetector,
    SignatureType.DEBRIS_SIGNATURE: DebrisSignatureDetector,
}


def get_detector(sig_type: SignatureType) -> SignatureDetector:
    """Get an instance of the detector for a signature type."""
    cls = DETECTOR_REGISTRY[sig_type]
    return cls()


def get_all_detectors() -> list[SignatureDetector]:
    """Get instances of all registered detectors."""
    return [cls() for cls in DETECTOR_REGISTRY.values()]
