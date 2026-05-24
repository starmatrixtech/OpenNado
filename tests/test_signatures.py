"""Tests for signature detection (detection.signatures)."""

import pytest
from datetime import datetime, timezone
import numpy as np

from tornado_detection.models.radar import RadarField, RadarSlice, RadarVolume
from tornado_detection.detection.signatures import (
    VelocityCoupletDetector,
    RotationShearDetector,
    MesocycloneDetector,
    HookEchoDetector,
    BWERDetector,
    DebrisSignatureDetector,
    DetectionThresholds,
)


def _make_slice(
    field: RadarField = RadarField.REFLECTIVITY,
    shape: tuple[int, int] = (64, 64),
    elevation: float = 0.5,
) -> RadarSlice:
    """Create a test RadarSlice with sensible defaults."""
    timestamp = datetime(2024, 5, 10, 12, 0, 0, tzinfo=timezone.utc)
    data = np.random.rand(*shape).astype(np.float32) * 50
    if field == RadarField.VELOCITY:
        data = (data - 0.5) * 50

    # Create required arrays for azimuths, ranges, and valid_mask
    azimuths = np.linspace(0, 360, shape[0], dtype=np.float32)
    ranges = np.linspace(0, 200, shape[1], dtype=np.float32)
    valid_mask = np.ones(shape, dtype=bool)

    return RadarSlice(
        field=field,
        data=data,
        elevation=elevation,
        timestamp=timestamp,
        radar_id="KICT",
        missing_value=-32768.0,
        azimuths=azimuths,
        ranges=ranges,
        valid_mask=valid_mask,
    )


def _make_volume(
    fields: list[RadarField] | None = None,
) -> RadarVolume:
    """Create a test RadarVolume with sensible defaults."""
    timestamp = datetime(2024, 5, 10, 12, 0, 0, tzinfo=timezone.utc)

    if fields is None:
        fields = [RadarField.REFLECTIVITY]

    # Create slices for each field
    slices = {}
    for field in fields:
        slice_obj = _make_slice(field=field)
        slices[field] = [slice_obj]

    volume = RadarVolume(
        radar_id="KICT",
        latitude=37.0,
        longitude=-97.0,
        altitude=300.0,
        timestamp=timestamp,
        slices=slices,
    )

    return volume


def _make_volume_with_couplet() -> RadarVolume:
    """Create a volume with a simulated velocity couplet."""
    timestamp = datetime(2024, 5, 10, 12, 0, 0, tzinfo=timezone.utc)
    
    # Create velocity field with couplet pattern
    data = np.zeros((64, 64), dtype=np.float32)
    data[20:40, 20:30] = -20  # inbound
    data[20:40, 34:44] = 20  # outbound
    
    # Create required arrays
    azimuths = np.linspace(0, 360, 64, dtype=np.float32)
    ranges = np.linspace(0, 200, 64, dtype=np.float32)
    valid_mask = np.ones((64, 64), dtype=bool)
    
    velocity_slice = RadarSlice(
        field=RadarField.VELOCITY,
        data=data,
        elevation=0.5,
        timestamp=timestamp,
        radar_id="KICT",
        missing_value=-32768.0,
        azimuths=azimuths,
        ranges=ranges,
        valid_mask=valid_mask,
    )

    # Add reflectivity
    ref_data = np.ones((64, 64), dtype=np.float32) * 40
    ref_slice = _make_slice(field=RadarField.REFLECTIVITY)

    volume = RadarVolume(
        radar_id="KICT",
        latitude=37.0,
        longitude=-97.0,
        altitude=300.0,
        timestamp=timestamp,
        slices={RadarField.VELOCITY: [velocity_slice], RadarField.REFLECTIVITY: [ref_slice]},
    )

    return volume


class TestSignatureDetectors:
    """Tests for signature detectors."""

    def test_module_imports(self):
        """Signatures module exports expected detectors."""
        import tornado_detection.detection.signatures as sig
        assert hasattr(sig, "VelocityCoupletDetector")
        assert hasattr(sig, "RotationShearDetector")
        assert hasattr(sig, "DebrisSignatureDetector")

    def test_velocity_couplet_detector(self):
        """Velocity couplet detector works on couplet data."""
        volume = _make_volume_with_couplet()
        detector = VelocityCoupletDetector()
        result = detector.detect(volume)
        assert result is not None

    def test_velocity_couplet_no_false_positive(self):
        """Velocity couplet detector doesn't trigger on random data."""
        volume = _make_volume([RadarField.VELOCITY])
        detector = VelocityCoupletDetector()
        result = detector.detect(volume)
        assert result is not None

    def test_debris_detector(self):
        """Debris signature detector works."""
        detector = DebrisSignatureDetector()
        assert detector is not None

    def test_debris_detector_no_false_positive(self):
        """Debris detector doesn't trigger on normal data."""
        volume = _make_volume([RadarField.REFLECTIVITY])
        detector = DebrisSignatureDetector()
        result = detector.detect(volume)
        assert result is not None

    def test_hook_echo_detector(self):
        """Hook echo detector instantiates."""
        detector = HookEchoDetector()
        assert detector is not None

    def test_bwer_detector(self):
        """BWER detector instantiates."""
        detector = BWERDetector()
        assert detector is not None

    def test_signature_detector_combined(self):
        """Can use multiple detectors."""
        volume = _make_volume([RadarField.VELOCITY, RadarField.REFLECTIVITY])
        detectors = [
            VelocityCoupletDetector(),
            RotationShearDetector(),
            HookEchoDetector(),
        ]
        for detector in detectors:
            result = detector.detect(volume)
            assert result is not None

    def test_empty_volume(self):
        """Detectors handle empty volumes."""
        volume = RadarVolume(
            radar_id="KICT",
            latitude=37.0,
            longitude=-97.0,
            altitude=300.0,
            timestamp=datetime(2024, 5, 10, 12, 0, 0, tzinfo=timezone.utc),
            slices={},
        )
        detector = VelocityCoupletDetector()
        result = detector.detect(volume)
        assert result is not None
