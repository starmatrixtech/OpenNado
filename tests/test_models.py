"""Tests for radar data models (models.radar)."""

import pytest
from datetime import datetime, timezone
import numpy as np

from tornado_detection.models.radar import RadarField, RadarSlice, RadarVolume


class TestRadarField:
    """Tests for RadarField enum."""

    def test_all_fields_exist(self):
        """All expected radar fields are defined."""
        assert RadarField.REFLECTIVITY.value == "REF"
        assert RadarField.VELOCITY.value == "VEL"
        assert RadarField.SPECTRUM_WIDTH.value == "SW"
        assert RadarField.CORRELATION_COEFFICIENT.value == "RHOHV"
        assert RadarField.DIFFERENTIAL_REFLECTIVITY.value == "ZDR"

    def test_field_value(self):
        """Fields have correct string values."""
        assert RadarField.REFLECTIVITY.value == "REF"
        assert RadarField.VELOCITY.value == "VEL"
        assert RadarField.CORRELATION_COEFFICIENT.value == "RHOHV"
        assert RadarField.DIFFERENTIAL_REFLECTIVITY.value == "ZDR"


def _make_slice(
    field: RadarField = RadarField.REFLECTIVITY,
    shape: tuple[int, int] = (64, 64),
    elevation: float = 0.5,
    timestamp: datetime | None = None,
    radar_id: str = "KICT",
) -> RadarSlice:
    """Create a test RadarSlice with sensible defaults."""
    if timestamp is None:
        timestamp = datetime(2024, 5, 10, 12, 0, 0, tzinfo=timezone.utc)

    data = np.random.rand(*shape).astype(np.float32)
    if field == RadarField.VELOCITY:
        data = (data - 0.5) * 50  # -25 to 25 m/s

    return RadarSlice(
        field=field,
        data=data,
        elevation=elevation,
        timestamp=timestamp,
        radar_id=radar_id,
        missing_value=-32768.0,
    )


def _make_volume(
    fields: list[RadarField] | None = None,
    station_id: str = "KICT",
    timestamp: datetime | None = None,
) -> RadarVolume:
    """Create a test RadarVolume with sensible defaults."""
    if timestamp is None:
        timestamp = datetime(2024, 5, 10, 12, 0, 0, tzinfo=timezone.utc)

    if fields is None:
        fields = [RadarField.REFLECTIVITY]

    volume = RadarVolume(
        radar_id=station_id,
        station_id=station_id,
        latitude=37.0,
        longitude=-97.0,
        altitude=300.0,
        timestamp=timestamp,
    )

    for field in fields:
        slice_obj = _make_slice(field=field, radar_id=station_id, timestamp=timestamp)
        volume.add_slice(slice_obj)

    return volume


class TestRadarSlice:
    """Tests for RadarSlice class."""

    def test_basic_creation(self):
        """Can create a basic RadarSlice."""
        slice_obj = _make_slice()
        assert slice_obj.field == RadarField.REFLECTIVITY
        assert slice_obj.data.shape == (64, 64)
        assert slice_obj.elevation == 0.5
        assert slice_obj.radar_id == "KICT"
        assert slice_obj.missing_value == -32768.0

    def test_creation_with_missing_values(self):
        """Can create a slice with missing values."""
        data = np.ones((32, 32), dtype=np.float32)
        data[0, 0] = -32768.0  # missing
        slice_obj = RadarSlice(
            field=RadarField.REFLECTIVITY,
            data=data,
            elevation=1.5,
            timestamp=datetime(2024, 5, 10, 12, 0, 0, tzinfo=timezone.utc),
            radar_id="KICT",
            missing_value=-32768.0,
        )
        assert slice_obj.missing_value == -32768.0
        assert slice_obj.data[0, 0] == -32768.0

    def test_velocity_slice(self):
        """Can create a velocity slice."""
        slice_obj = _make_slice(field=RadarField.VELOCITY)
        assert slice_obj.field == RadarField.VELOCITY
        assert slice_obj.data.shape == (64, 64)


class TestRadarVolume:
    """Tests for RadarVolume class."""

    def test_empty_volume(self):
        """Can create an empty volume."""
        volume = RadarVolume(
            radar_id="KICT",
            station_id="KICT",
            latitude=37.0,
            longitude=-97.0,
            altitude=300.0,
            timestamp=datetime(2024, 5, 10, 12, 0, 0, tzinfo=timezone.utc),
        )
        assert volume.radar_id == "KICT"
        assert volume.station_id == "KICT"
        assert len(volume.slices) == 0

    def test_add_slices(self):
        """Can add slices to a volume."""
        volume = _make_volume([RadarField.REFLECTIVITY])
        assert RadarField.REFLECTIVITY in volume.slices

    def test_get_slice(self):
        """Can get a slice by field."""
        volume = _make_volume([RadarField.REFLECTIVITY, RadarField.VELOCITY])
        assert RadarField.REFLECTIVITY in volume.slices
        assert RadarField.VELOCITY in volume.slices

    def test_has_field(self):
        """Can check if volume has a field."""
        volume = _make_volume([RadarField.REFLECTIVITY])
        assert volume.has_field(RadarField.REFLECTIVITY)
        assert not volume.has_field(RadarField.VELOCITY)

    def test_get_elevations(self):
        """Can get elevation angles from volume."""
        volume = _make_volume([RadarField.REFLECTIVITY])
        elevations = volume.get_elevations()
        assert len(elevations) > 0

    def test_multi_field_volume(self):
        """Can create volume with multiple fields."""
        volume = _make_volume(list(RadarField))
        for field in RadarField:
            assert volume.has_field(field)
