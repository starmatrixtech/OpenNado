"""Tests for the feature extractor pipeline module."""

import numpy as np
import pytest

from tornado_detection.models.radar import (
    RadarField,
    RadarSlice,
    RadarVolume,
)
from tornado_detection.pipeline.features import (
    FeatureExtractor,
    ExtractedFeatures,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_volume(
    fields: list[RadarField] | None = None,
    num_elevations: int = 1,
    shape: tuple[int, int] = (50, 180),
) -> RadarVolume:
    """Create a test volume with synthetic data for the requested fields."""
    if fields is None:
        fields = [RadarField.REFLECTIVITY]

    ranges = np.arange(1, shape[0] + 1, dtype=np.float32) * 0.25
    azimuths = np.linspace(0, 360, shape[1], dtype=np.float32)
    
    # Build slices dictionary
    slices: dict[RadarField, list[RadarSlice]] = {}
    
    for rf in fields:
        slices[rf] = []
        for elev in [i * 0.5 for i in range(1, num_elevations + 1)]:
            if rf == RadarField.REFLECTIVITY:
                data = np.random.rand(*shape).astype(np.float32) * 60
            elif rf == RadarField.VELOCITY:
                data = (np.random.rand(*shape).astype(np.float32) - 0.5) * 100
            elif rf == RadarField.SPECTRUM_WIDTH:
                data = np.random.rand(*shape).astype(np.float32) * 8
            elif rf == RadarField.CORRELATION_COEFFICIENT:
                data = np.random.rand(*shape).astype(np.float32)  # 0-1
            elif rf == RadarField.DIFFERENTIAL_REFLECTIVITY:
                data = (np.random.rand(*shape).astype(np.float32) - 0.5) * 6
            else:
                data = np.random.rand(*shape).astype(np.float32)

            valid = np.ones(shape, dtype=bool)

            slice_obj = RadarSlice(
                field=rf,
                data=data,
                valid_mask=valid,
                ranges=ranges,
                azimuths=azimuths,
                elevation=elev,
                missing_value=-9999.0,
                timestamp="2024-05-10T12:00:00Z",
                radar_id="KICT",
            )
            slices[rf].append(slice_obj)

    volume = RadarVolume(
        radar_id="KICT",
        timestamp="2024-05-10T12:00:00Z",
        slices=slices,
        latitude=35.0,
        longitude=-97.0,
        altitude=300.0,
    )

    return volume


# ---------------------------------------------------------------------------
# ExtractedFeatures tests
# ---------------------------------------------------------------------------

class TestExtractedFeatures:
    def test_empty(self):
        ef = ExtractedFeatures()
        assert ef.feature_dict == {}
        assert ef.feature_array is None
        assert ef.feature_names == []

    def test_to_array(self):
        ef = ExtractedFeatures(feature_dict={"a": 1.0, "b": 2.0, "c": 3.0})
        arr, names = ef.to_array()
        assert names == ["a", "b", "c"]
        np.testing.assert_array_equal(arr, [1.0, 2.0, 3.0])

    def test_merge(self):
        ef1 = ExtractedFeatures(feature_dict={"a": 1.0, "b": 2.0})
        ef2 = ExtractedFeatures(feature_dict={"c": 3.0})
        merged = ef1.merge(ef2)
        assert merged.feature_dict == {"a": 1.0, "b": 2.0, "c": 3.0}


# ---------------------------------------------------------------------------
# FeatureExtractor tests
# ---------------------------------------------------------------------------

class TestFeatureExtractor:
    def setup_method(self):
        self.extractor = FeatureExtractor()

    # -- reflectivity --

    def test_reflectivity_features(self):
        volume = _make_volume(fields=[RadarField.REFLECTIVITY])
        features = self.extractor.extract(volume)

        assert any(k.startswith("ref_") for k in features)
        assert "ref_max_e0.5" in features
        assert "ref_mean_e0.5" in features
        assert "ref_std_e0.5" in features
        assert features["ref_max_e0.5"] > 0

    def test_reflectivity_coverage(self):
        volume = _make_volume(fields=[RadarField.REFLECTIVITY])
        features = self.extractor.extract(volume)
        assert "ref_coverage_e0.5" in features
        assert 0 <= features["ref_coverage_e0.5"] <= 1

    def test_reflectivity_area_thresholds(self):
        volume = _make_volume(fields=[RadarField.REFLECTIVITY])
        features = self.extractor.extract(volume)
        for t in [35, 45, 50, 55]:
            assert f"ref_area_gt{t}_e0.5" in features

    # -- velocity --

    def test_velocity_features(self):
        volume = _make_volume(fields=[RadarField.VELOCITY])
        features = self.extractor.extract(volume)

        assert "vel_max_e0.5" in features
        assert "vel_min_e0.5" in features
        assert "vel_range_e0.5" in features
        assert "vel_abs_max_e0.5" in features

    def test_velocity_shear(self):
        volume = _make_volume(fields=[RadarField.VELOCITY])
        features = self.extractor.extract(volume)
        # Check that shear features are computed (azimuthal shear is always present)
        assert "vel_az_shear_max_e0.5" in features
        assert "vel_az_shear_mean_e0.5" in features

    # -- spectrum width --

    def test_spectrum_width_features(self):
        volume = _make_volume(fields=[RadarField.SPECTRUM_WIDTH])
        features = self.extractor.extract(volume)

        assert "sw_max_e0.5" in features
        assert "sw_mean_e0.5" in features
        assert "sw_high_area_e0.5" in features

    # -- dual-pol --

    def test_rho_hv_features(self):
        volume = _make_volume(fields=[RadarField.CORRELATION_COEFFICIENT])
        features = self.extractor.extract(volume)

        assert "rho_min_e0.5" in features
        assert "rho_mean_e0.5" in features
        assert "rho_low_area_e0.5" in features
        assert "rho_very_low_area_e0.5" in features

    def test_zdr_features(self):
        volume = _make_volume(fields=[RadarField.DIFFERENTIAL_REFLECTIVITY])
        features = self.extractor.extract(volume)

        assert "zdr_min_e0.5" in features
        assert "zdr_mean_e0.5" in features
        assert "zdr_nearzero_area_e0.5" in features

    # -- composite --

    def test_debris_probability(self):
        volume = _make_volume(
            fields=[RadarField.REFLECTIVITY, RadarField.CORRELATION_COEFFICIENT]
        )
        features = self.extractor.extract(volume)
        assert "comp_debris_prob" in features
        assert "comp_debris_area" in features

    def test_rotation_strength(self):
        volume = _make_volume(
            fields=[RadarField.VELOCITY, RadarField.SPECTRUM_WIDTH]
        )
        features = self.extractor.extract(volume)
        assert "comp_rotation_strength" in features
        assert "comp_vel_range" in features
        assert "comp_sw_mean" in features

    def test_storm_intensity(self):
        volume = _make_volume(fields=[RadarField.REFLECTIVITY])
        features = self.extractor.extract(volume)
        assert "comp_storm_intensity" in features
        assert "comp_max_dbz" in features
        assert "comp_echo_coverage" in features

    # -- multi-field volume --

    def test_full_volume_extract(self):
        volume = _make_volume(
            fields=list(RadarField),
            num_elevations=2,
        )
        features = self.extractor.extract(volume)
        assert len(features) > 20

    # -- sequence / temporal --

    def test_extract_sequence(self):
        volumes = [
            _make_volume(fields=[RadarField.REFLECTIVITY]),
            _make_volume(fields=[RadarField.REFLECTIVITY]),
        ]
        all_features = self.extractor.extract_sequence(volumes)
        assert len(all_features) == 2
        # First volume should have no temporal features
        assert not any(k.startswith("dt_") for k in all_features[0])
        # Second volume should have temporal features
        assert any(k.startswith("dt_") for k in all_features[1])

    # -- radar patch extraction --

    def test_extract_radar_patch(self):
        volume = _make_volume(
            fields=[RadarField.REFLECTIVITY, RadarField.VELOCITY],
            shape=(100, 360),
        )
        patches = self.extractor.extract_radar_patch(
            volume,
            center_az_idx=180,
            center_range_idx=50,
            patch_size=64,
        )
        assert RadarField.REFLECTIVITY in patches
        assert RadarField.VELOCITY in patches
        # Note: patch_size=64 with center at index 50/180 gives 65x65 due to even/odd handling
        assert patches[RadarField.REFLECTIVITY].shape[0] == 65
        assert patches[RadarField.REFLECTIVITY].shape[1] == 65

    def test_patch_near_edge(self):
        volume = _make_volume(
            fields=[RadarField.REFLECTIVITY],
            shape=(50, 180),
        )
        patches = self.extractor.extract_radar_patch(
            volume,
            center_az_idx=5,
            center_range_idx=3,
            patch_size=64,
        )
        # Should not crash, patch just smaller
        assert RadarField.REFLECTIVITY in patches

    # -- edge cases --

    def test_empty_volume(self):
        volume = RadarVolume(
            radar_id="KICT",
            station_id="KICT",
            timestamp="2024-05-10T12:00:00Z",
            latitude=35.0,
            longitude=-97.0,
            altitude=300.0,
        )
        features = self.extractor.extract(volume)
        assert features == {}

    def test_volume_with_no_valid_data(self):
        shape = (50, 180)
        data = np.zeros(shape, dtype=np.float32)
        valid = np.zeros(shape, dtype=bool)
        ranges = np.arange(1, 51, dtype=np.float32) * 0.25
        azimuths = np.linspace(0, 360, 180, dtype=np.float32)
        
        slices = {
            RadarField.REFLECTIVITY: [
                RadarSlice(
                    field=RadarField.REFLECTIVITY,
                    data=data,
                    valid_mask=valid,
                    ranges=ranges,
                    azimuths=azimuths,
                    elevation=0.5,
                    missing_value=-9999.0,
                    timestamp="2024-05-10T12:00:00Z",
                    radar_id="KICT",
                )
            ]
        }
        
        volume = RadarVolume(
            radar_id="KICT",
            timestamp="2024-05-10T12:00:00Z",
            slices=slices,
            latitude=35.0,
            longitude=-97.0,
            altitude=300.0,
        )
        features = self.extractor.extract(volume)
        # Should return empty because no valid data
        assert not any(k.startswith("ref_") for k in features)
