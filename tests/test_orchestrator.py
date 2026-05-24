"""Tests for pipeline orchestration (pipeline.orchestrator)."""

import pytest
from datetime import datetime, timezone
import numpy as np

from tornado_detection.models.radar import RadarField, RadarSlice, RadarVolume
from tornado_detection.pipeline.orchestrator import DetectionPipeline, DetectionResult, create_pipeline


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

    # Create required arrays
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


class TestDetectionResult:
    """Tests for DetectionResult class."""

    def test_basic_creation(self):
        """Can create a DetectionResult."""
        volume = _make_volume([RadarField.REFLECTIVITY])
        result = DetectionResult(
            volume=volume,
            probability=0.5,
            signatures=[],
            features={},
        )
        assert result.volume == volume
        assert result.probability == 0.5

    def test_tornado_confirmed(self):
        """High probability is tornado confirmed."""
        volume = _make_volume([RadarField.REFLECTIVITY])
        result = DetectionResult(
            volume=volume,
            probability=0.85,
            signatures=[],
            features={},
        )
        assert result.is_tornado_confirmed is True

    def test_no_tornado(self):
        """Low probability is no tornado."""
        volume = _make_volume([RadarField.REFLECTIVITY])
        result = DetectionResult(
            volume=volume,
            probability=0.1,
            signatures=[],
            features={},
        )
        assert result.is_tornado_likely is False

    def test_summary(self):
        """Result has summary string."""
        volume = _make_volume([RadarField.REFLECTIVITY])
        result = DetectionResult(
            volume=volume,
            probability=0.3,
            signatures=[],
            features={},
        )
        summary = result.summary()
        assert "station" in summary.lower() or "KICT" in summary


class TestDetectionPipeline:
    """Tests for DetectionPipeline class."""

    def test_create_pipeline(self):
        """Can create pipeline via factory."""
        pipeline = create_pipeline()
        assert pipeline is not None

    def test_default_pipeline(self):
        """Default pipeline has expected configuration."""
        pipeline = DetectionPipeline()
        assert pipeline.preprocess is True
        assert pipeline.probability_threshold == 0.5

    def test_custom_pipeline(self):
        """Can customize pipeline configuration."""
        pipeline = DetectionPipeline(
            preprocess=False,
            probability_threshold=0.7,
        )
        assert pipeline.preprocess is False
        assert pipeline.probability_threshold == 0.7

    def test_run_single_volume(self):
        """Pipeline can run on single volume."""
        volume = _make_volume([RadarField.REFLECTIVITY, RadarField.VELOCITY])
        pipeline = DetectionPipeline()
        result = pipeline.run(volume)
        assert result is not None
        assert result.probability >= 0.0
        assert result.probability <= 1.0

    def test_run_empty_volume(self):
        """Pipeline handles empty volume."""
        volume = RadarVolume(
            radar_id="KICT",
            latitude=37.0,
            longitude=-97.0,
            altitude=300.0,
            timestamp=datetime(2024, 5, 10, 12, 0, 0, tzinfo=timezone.utc),
            slices={},
        )
        pipeline = DetectionPipeline()
        result = pipeline.run(volume)
        assert result is not None

    def test_run_batch(self):
        """Pipeline can run on batch."""
        volumes = [_make_volume([RadarField.REFLECTIVITY]) for _ in range(3)]
        pipeline = DetectionPipeline()
        results = pipeline.run_batch(volumes)
        assert len(results) == 3
        for result in results:
            assert result is not None

    def test_run_minimal_pipeline(self):
        """Pipeline with preprocess=False works."""
        pipeline = DetectionPipeline(preprocess=False)
        volume = _make_volume([RadarField.REFLECTIVITY])
        result = pipeline.run(volume)
        assert result is not None

    def test_result_metadata(self):
        """Result includes metadata."""
        volume = _make_volume(list(RadarField))
        pipeline = DetectionPipeline()
        result = pipeline.run(volume)
        assert result.metadata is not None
        assert "station_id" in result.metadata
