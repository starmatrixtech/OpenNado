"""Core data models for radar data and detection results.

This module defines the fundamental data structures used throughout
the tornado detection system. All radar data flows through these
models before reaching detection algorithms.
"""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator, field_validator


class RadarField(str, enum.Enum):
    """Standard NEXRAD polarimetric radar fields."""

    REFLECTIVITY = "REF"
    VELOCITY = "VEL"
    SPECTRUM_WIDTH = "SW"
    CORRELATION_COEFFICIENT = "RHOHV"
    DIFFERENTIAL_REFLECTIVITY = "ZDR"
    DIFFERENTIAL_PHASE = "KDP"
    SPECIFIC_DIFFERENTIAL_PHASE = "KDP"


class AlertState(str, enum.Enum):
    """Progressive alert states — never binary 'tornado detected'."""

    MONITORING = "monitoring"       # Storm under observation
    WATCH = "watch"                 # Tornadic signatures emerging
    WARNING = "warning"             # Strong tornadic signatures confirmed
    CONFIRMED = "confirmed"         # Debris signature present (tornado on ground)


class RadarSlice(BaseModel):
    """A single PPI (Plan Position Indicator) radar slice at one elevation.

    Attributes:
        field: The radar variable (reflectivity, velocity, etc.).
        elevation: Elevation angle in degrees.
        data: 2D array of shape (azimuths, ranges). Values in native units.
        azimuths: Array of azimuth angles in degrees (0-360).
        ranges: Array of range gates in km from radar.
        valid_mask: Boolean array — True where data is valid (not missing/bad).
        missing_value: Fill value for missing data (field-dependent).
        timestamp: Time this slice was collected.
        radar_id: NEXRAD site identifier (e.g., 'KTXL').
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    field: RadarField
    elevation: float = Field(description="Elevation angle in degrees")
    data: np.ndarray = Field(description="2D array (azimuths, ranges)")
    azimuths: np.ndarray | None = Field(default=None, description="Azimuth angles in degrees")
    ranges: np.ndarray | None = Field(default=None, description="Range gates in km")
    valid_mask: np.ndarray | None = Field(default=None, description="True where data is valid")
    missing_value: float = Field(description="Fill value for missing data")
    timestamp: datetime = Field(description="Collection time")
    radar_id: str = Field(description="NEXRAD site ID, e.g. KTXL")

    @model_validator(mode="after")
    def set_defaults(self):
        """Set default values for optional fields based on data."""
        if self.azimuths is None:
            self.azimuths = np.arange(self.data.shape[0], dtype=np.float32)
        if self.ranges is None:
            self.ranges = np.arange(self.data.shape[1], dtype=np.float32)
        if self.valid_mask is None:
            self.valid_mask = ~np.isnan(self.data) & (self.data != self.missing_value)
        return self

    @property
    def shape(self) -> tuple[int, int]:
        return self.data.shape

    def to_dict(self) -> dict[str, Any]:
        """Export to a JSON-serializable dict (numpy arrays as lists)."""
        return {
            "field": self.field.value,
            "elevation": self.elevation,
            "data": self.data.tolist(),
            "azimuths": self.azimuths.tolist(),
            "ranges": self.ranges.tolist(),
            "valid_mask": self.valid_mask.tolist(),
            "missing_value": self.missing_value,
            "timestamp": self.timestamp.isoformat(),
            "radar_id": self.radar_id,
        }


class RadarVolume(BaseModel):
    """A complete radar volume scan with multiple elevations and fields.

    A volume contains all elevation sweeps for a single VCP (Volume
    Coverage Pattern) scan. Each field has its own set of elevation
    slices.

    Attributes:
        radar_id: NEXRAD site identifier.
        timestamp: Start time of the volume scan.
        slices: Dictionary mapping RadarField to list of RadarSlice
                objects, one per elevation.
        latitude: Radar site latitude in degrees.
        longitude: Radar site longitude in degrees.
        altitude: Radar site altitude in meters MSL.
        vcp: Volume Coverage Pattern number.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    radar_id: str
    timestamp: datetime
    slices: dict[RadarField, list[RadarSlice]] = Field(default_factory=dict)
    latitude: float = Field(description="Radar site latitude")
    longitude: float = Field(description="Radar site longitude")
    altitude: float = Field(description="Radar site altitude (m MSL)")
    vcp: int | None = Field(default=None, description="VCP number")
    station_id: str = Field(default="", description="Alias for radar_id")

    @field_validator("station_id", mode="before")
    @classmethod
    def set_station_id_from_radar_id(cls, v, info):
        """Set station_id to radar_id if not provided."""
        if v == "" and info.data.get("radar_id"):
            return info.data["radar_id"]
        return v or ""

    def add_slice(self, slice_obj: RadarSlice) -> None:
        """Add a slice to the volume."""
        if slice_obj.field not in self.slices:
            self.slices[slice_obj.field] = []
        self.slices[slice_obj.field].append(slice_obj)

    def has_field(self, field: RadarField) -> bool:
        """Check if volume has slices for a field."""
        return field in self.slices and len(self.slices[field]) > 0

    def get_slice(
        self,
        field: RadarField,
        elevation: float | None = None,
        tolerance: float = 0.5,
    ) -> RadarSlice | None:
        """Get a slice for a field, optionally at a specific elevation.

        Args:
            field: The radar field to retrieve.
            elevation: Target elevation angle (degrees). If None, returns
                       the first available slice for that field.
            tolerance: Maximum elevation difference to accept a match.
        """
        if field not in self.slices:
            return None

        if elevation is None:
            return self.slices[field][0] if self.slices[field] else None

        best: RadarSlice | None = None
        best_diff = float("inf")
        for s in self.slices[field]:
            diff = abs(s.elevation - elevation)
            if diff < best_diff and diff <= tolerance:
                best = s
                best_diff = diff
        return best

    def get_slices_at_elevation(
        self, elevation: float, tolerance: float = 0.5
    ) -> dict[RadarField, RadarSlice]:
        """Get all field slices at approximately the same elevation."""
        result = {}
        for field, slices in self.slices.items():
            for s in slices:
                if abs(s.elevation - elevation) <= tolerance:
                    result[field] = s
                    break
        return result

    @property
    def elevations(self) -> list[float]:
        """Get unique elevation angles across all fields."""
        elevs: set[float] = set()
        for slices in self.slices.values():
            for s in slices:
                elevs.add(round(s.elevation, 2))
        return sorted(elevs)

    def get_elevations(self) -> list[float]:
        """Get unique elevation angles across all fields (method version)."""
        return self.elevations


class StormCell(BaseModel):
    """A tracked storm cell identified from radar reflectivity.

    Attributes:
        cell_id: Unique identifier for this cell across time steps.
        volume_time: Timestamp of the volume this cell was extracted from.
        centroid_lat: Geographic latitude of the cell centroid.
        centroid_lon: Geographic longitude of the cell centroid.
        reflectivity_threshold: DBZ threshold used for cell identification.
        max_reflectivity: Peak reflectivity value in dBZ.
        mean_reflectivity: Mean reflectivity within the cell mask in dBZ.
        area_km2: Area of the cell in square kilometers.
        bounds_lat: (min_lat, max_lat) bounding box.
        bounds_lon: (min_lon, max_lon) bounding box.
        cell_mask: 2D boolean array identifying cell pixels in radar coords.
        quality: Cell quality score (0-1) based on data completeness.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    cell_id: str
    volume_time: datetime
    centroid_lat: float
    centroid_lon: float
    reflectivity_threshold: float = Field(default=35.0)
    max_reflectivity: float = Field(description="Peak reflectivity in dBZ")
    mean_reflectivity: float = Field(description="Mean reflectivity in dBZ")
    area_km2: float = Field(description="Cell area in km²")
    bounds_lat: tuple[float, float]
    bounds_lon: tuple[float, float]
    cell_mask: np.ndarray | None = Field(default=None)
    quality: float = Field(ge=0.0, le=1.0, default=1.0)


class DetectedSignature(BaseModel):
    """A single radar signature detected by a rule-based algorithm.

    Attributes:
        signature_type: Type of signature (velocity_couplet, hook_echo, etc.).
        confidence: Detection confidence score (0-1).
        location_lat: Latitude of the signature center.
        location_lon: Longitude of the signature center.
        location_alt: Estimated altitude AGL in meters.
        elevation_angle: Elevation angle where signature was found.
        metrics: Field-specific metrics (e.g., rotation rate, separation).
        timestamp: Time of detection.
    """

    signature_type: str
    confidence: float = Field(ge=0.0, le=1.0)
    location_lat: float
    location_lon: float
    location_alt: float | None = Field(default=None)
    elevation_angle: float
    metrics: dict[str, float] = Field(default_factory=dict)
    timestamp: datetime


class DetectionResult(BaseModel):
    """Complete output from the tornado detection system.

    This is the primary output of the system. It provides a probability
    score with explainable evidence, not a binary alert.

    Attributes:
        storm_id: Identifier for the storm being analyzed.
        timestamp: Time of the analysis.
        tornado_probability: Probability that a tornado is present or imminent (0-1).
        confidence: Model confidence in this probability estimate (0-1).
        alert_state: Progressive alert level.
        lead_time_minutes: Estimated minutes until potential touchdown (None if N/A).
        signatures: List of detected radar signatures with details.
        feature_importance: Ranked features contributing to the probability.
        radar_evidence: Free-text explanation of radar evidence.
        false_positive_flags: Flags indicating potential false positive conditions.
        agent_votes: Votes from each verification agent.
    """

    storm_id: str
    timestamp: datetime
    tornado_probability: float = Field(
        ge=0.0, le=1.0,
        description="Probability of tornado presence or imminent formation"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence in the probability estimate"
    )
    alert_state: AlertState = AlertState.MONITORING
    lead_time_minutes: float | None = Field(
        default=None,
        description="Estimated minutes until potential touchdown"
    )
    signatures: list[DetectedSignature] = Field(default_factory=list)
    feature_importance: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Ranked features: [{'name': str, 'contribution': float}]"
    )
    radar_evidence: str = Field(
        default="",
        description="Human-readable explanation of radar evidence"
    )
    false_positive_flags: list[str] = Field(
        default_factory=list,
        description="Conditions that may indicate a false positive"
    )
    agent_votes: dict[str, str] = Field(
        default_factory=dict,
        description="Verification agent votes: {agent_name: 'approve'|'reject'|'uncertain'}"
    )

    @property
    def probability(self) -> float:
        """Alias for tornado_probability for test compatibility."""
        return self.tornado_probability

    def summary(self) -> str:
        """Generate a human-readable summary of the detection result."""
        parts = [
            f"Storm {self.storm_id} — {self.alert_state.value.upper()}",
            f"Tornado probability: {self.tornado_probability:.1%} "
            f"(confidence: {self.confidence:.1%})",
        ]
        if self.lead_time_minutes is not None:
            parts.append(f"Estimated lead time: {self.lead_time_minutes:.0f} min")
        if self.signatures:
            sig_types = [s.signature_type for s in self.signatures]
            parts.append(f"Signatures: {', '.join(sig_types)}")
        if self.radar_evidence:
            parts.append(f"Evidence: {self.radar_evidence}")
        return " | ".join(parts)
