"""Tests for tornado probability detection (detection.probability)."""

import pytest
from datetime import datetime, timezone
import numpy as np

from tornado_detection.models.radar import RadarField, RadarSlice, RadarVolume
from tornado_detection.detection.probability import TornadoDetector


def _make_volume(
    fields: list[RadarField] | None = None,
) -> RadarVolume:
    """Create a test RadarVolume with sensible defaults."""
    timestamp = datetime(2024, 5, 10, 12, 0, 0, tzinfo=timezone.utc)

    if fields is None:
        fields = [RadarField.REFLECTIVITY]

    volume = RadarVolume(
        radar_id="KICT",
        station_id="KICT",
        latitude=37.0,
        longitude=-97.0,
        altitude=300.0,
        timestamp=timestamp,
    )

    for field in fields:
        data = np.random.rand(64, 64).astype(np.float32) * 50
        if field == RadarField.VELOCITY:
            data = (data - 0.5) * 50

        slice_obj = RadarSlice(
            field=field,
            data=data,
            elevation=0.5,
            timestamp=timestamp,
            radar_id="KICT",
            missing_value=-32768.0,
        )
        volume.add_slice(slice_obj)

    return volume


class TestProbabilityModule:
    """Tests for TornadoDetector class."""

    def test_module_imports(self):
        """Probability module exports TornadoDetector."""
        import tornado_detection.detection.probability as probability
        assert hasattr(probability, "TornadoDetector")

    def test_estimator_instantiation(self):
        """Can instantiate TornadoDetector."""
        detector = TornadoDetector()
        assert detector is not None

    def test_estimate_on_empty_volume(self):
        """Detector handles empty volume."""
        volume = RadarVolume(
            radar_id="KICT",
            station_id="KICT",
            latitude=37.0,
            longitude=-97.0,
            altitude=300.0,
            timestamp=datetime(2024, 5, 10, 12, 0, 0, tzinfo=timezone.utc),
        )
        detector = TornadoDetector()
        result = detector.analyze(volume)
        assert result is not None
        assert getattr(result, 'probability', 0.0) == 0.0

    def test_estimate_on_normal_volume(self):
        """Detector processes normal volume."""
        volume = _make_volume([RadarField.REFLECTIVITY, RadarField.VELOCITY])
        detector = TornadoDetector()
        result = detector.analyze(volume)
        assert result is not None
        assert hasattr(result, 'probability')

    def test_estimate_has_components(self):
        """Detection result has expected components."""
        volume = _make_volume([RadarField.REFLECTIVITY, RadarField.VELOCITY])
        detector = TornadoDetector()
        result = detector.analyze(volume)
        assert hasattr(result, 'probability')
        assert hasattr(result, 'signatures')

    def test_batch_estimate(self):
        """Can process multiple volumes."""
        volumes = [_make_volume([RadarField.REFLECTIVITY]) for _ in range(3)]
        detector = TornadoDetector()
        results = [detector.analyze(v) for v in volumes]
        assert len(results) == 3
        for result in results:
            assert result is not None
