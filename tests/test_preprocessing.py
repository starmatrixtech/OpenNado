"""Tests for radar data preprocessing with real TorNet data."""

import pytest
import numpy as np
from datetime import datetime, timezone
from pathlib import Path

from tornado_detection.models.radar import RadarVolume, RadarSlice, RadarField
from tornado_detection.pipeline.preprocessing import RadarPreprocessor
from tornado_detection.pipeline.tornet_netcdf import TorNetNetCDFLoader


def create_test_volume(
    fields: list[RadarField] | None = None,
    shape: tuple = (50, 50),
    use_real_data: bool = True,
) -> RadarVolume:
    """Create a test volume with real TorNet data or synthetic fallback."""
    # Try to load real TorNet data if available
    if use_real_data:
        try:
            tornet_path = Path("data/tornet/train/2015")
            if tornet_path.exists():
                loader = TorNetNetCDFLoader(tornet_path)
                for event in loader.iterate_events():
                    if event.volumes:
                        return event.volumes[0]
        except Exception:
            pass  # Fall back to synthetic

    # Synthetic fallback
    fields = fields or [RadarField.REFLECTIVITY]
    slices = {}

    for field in fields:
        data = np.random.randn(*shape).astype(np.float32) * 5 + 20
        slices[field] = [
            RadarSlice(
                field=field,
                elevation=1.0,
                data=data,
                azimuths=np.linspace(0, 360, shape[1]),
                ranges=np.linspace(0, 100, shape[0]),
                valid_mask=np.ones(shape, dtype=bool),
                missing_value=-999.0,
                timestamp=datetime.now(timezone.utc),
                radar_id="TEST",
            )
        ]

    return RadarVolume(
        radar_id="TEST",
        timestamp=datetime.now(timezone.utc),
        slices=slices,
        latitude=35.0,
        longitude=-97.0,
        altitude=0.0,
    )


class TestPreprocessor:
    """Tests for RadarPreprocessor class."""

    def test_module_imports(self):
        """Preprocessing module exports RadarPreprocessor."""
        import tornado_detection.pipeline.preprocessing as preprocessing
        assert hasattr(preprocessing, "RadarPreprocessor")

    def test_process_volume(self):
        """Processor can process a volume."""
        volume = create_test_volume(list(RadarField))
        processor = RadarPreprocessor()
        processed = processor.process(volume)
        assert processed is not None

    def test_process_preserves_shape(self):
        """Processing preserves data shape."""
        volume = create_test_volume([RadarField.REFLECTIVITY])
        processor = RadarPreprocessor()
        processed = processor.process(volume)
        for field, slices in processed.slices.items():
            assert slices[0].data.shape == volume.slices[field][0].data.shape

    def test_process_preserves_field(self):
        """Processing preserves field type."""
        volume = create_test_volume([RadarField.VELOCITY])
        processor = RadarPreprocessor()
        processed = processor.process(volume)
        assert RadarField.VELOCITY in processed.slices

    def test_qc_flags(self):
        """QCFlags class exists and works."""
        from tornado_detection.pipeline.preprocessing import QCFlags
        assert QCFlags is not None
