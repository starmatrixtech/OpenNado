"""Feature extraction for ML models.

Extracts numerical features from radar data suitable for classical ML
models (Random Forest, XGBoost) and neural network inputs.

Features fall into categories:
1. **Reflectivity features** — intensity, coverage, structure
2. **Velocity features** — rotation, shear, divergence
3. **Dual-pol features** — particle type, debris indicators
4. **Temporal features** — evolution over time
5. **Composite features** — derived metrics combining fields
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage, stats

from tornado_detection.models.radar import (
    RadarField,
    RadarSlice,
    RadarVolume,
)


@dataclass
class ExtractedFeatures:
    """Container for extracted radar features.

    Attributes:
        feature_dict: Dictionary mapping feature names to float values.
        feature_array: 1D numpy array of all feature values (ordered).
        feature_names: Ordered list of feature names (matches feature_array).
    """

    feature_dict: dict[str, float] = field(default_factory=dict)
    feature_array: np.ndarray | None = None
    feature_names: list[str] = field(default_factory=list)

    def to_array(self) -> tuple[np.ndarray, list[str]]:
        """Convert to numpy array with ordered feature names."""
        self.feature_names = sorted(self.feature_dict.keys())
        self.feature_array = np.array(
            [self.feature_dict[name] for name in self.feature_names],
            dtype=np.float32,
        )
        return self.feature_array, self.feature_names

    def merge(self, other: ExtractedFeatures) -> ExtractedFeatures:
        """Merge features from another ExtractedFeatures object."""
        merged = ExtractedFeatures()
        merged.feature_dict = {**self.feature_dict, **other.feature_dict}
        return merged


class FeatureExtractor:
    """Extract features from radar volumes for ML models.

    Usage:
        extractor = FeatureExtractor()
        features = extractor.extract(volume)
        # For temporal features:
        features = extractor.extract_sequence(volumes)
    """

    # Prefix for feature names by category
    PREFIX_REF = "ref_"
    PREFIX_VEL = "vel_"
    PREFIX_SW = "sw_"
    PREFIX_RHO = "rho_"
    PREFIX_ZDR = "zdr_"
    PREFIX_COMP = "comp_"

    def extract(self, volume: RadarVolume) -> dict[str, float]:
        """Extract all features from a radar volume.

        Args:
            volume: Complete radar volume with all fields.

        Returns:
            Dictionary mapping feature names to float values.
        """
        features: dict[str, float] = {}

        # Extract from each available field
        if RadarField.REFLECTIVITY in volume.slices:
            features.update(self._extract_reflectivity_features(volume))

        if RadarField.VELOCITY in volume.slices:
            features.update(self._extract_velocity_features(volume))

        if RadarField.SPECTRUM_WIDTH in volume.slices:
            features.update(self._extract_spectrum_width_features(volume))

        if RadarField.CORRELATION_COEFFICIENT in volume.slices:
            features.update(self._extract_rho_hv_features(volume))

        if RadarField.DIFFERENTIAL_REFLECTIVITY in volume.slices:
            features.update(self._extract_zdr_features(volume))

        # Composite features (combine multiple fields)
        features.update(self._extract_composite_features(volume))

        return features

    def extract_sequence(
        self, volumes: list[RadarVolume]
    ) -> list[dict[str, float]]:
        """Extract features from a sequence of volumes, including temporal features.

        Args:
            volumes: Ordered list of radar volumes.

        Returns:
            List of feature dictionaries, one per volume.
        """
        all_features: list[dict[str, float]] = []

        for i, volume in enumerate(volumes):
            features = self.extract(volume)

            # Add temporal features if we have history
            if i > 0:
                features.update(
                    self._extract_temporal_features(all_features[i - 1], features)
                )

            all_features.append(features)

        return all_features

    def extract_radar_patch(
        self,
        volume: RadarVolume,
        center_az_idx: int,
        center_range_idx: int,
        patch_size: int = 64,
        elevation: float | None = None,
    ) -> dict[RadarField, np.ndarray]:
        """Extract a spatial patch around a point for CNN input.

        Args:
            volume: Radar volume.
            center_az_idx: Azimuth index of the patch center.
            center_range_idx: Range index of the patch center.
            patch_size: Size of the square patch (in gates).
            elevation: Elevation angle to use. Uses lowest if None.

        Returns:
            Dictionary mapping RadarField to 2D patch arrays.
        """
        patches: dict[RadarField, np.ndarray] = {}
        half = patch_size // 2

        for rf, slices in volume.slices.items():
            # Find the right elevation slice
            slice_obj = volume.get_slice(rf, elevation)
            if slice_obj is None:
                continue

            data = slice_obj.data.copy()  # Make copy to avoid read-only issues
            az_start = max(0, center_az_idx - half)
            az_end = min(data.shape[1], center_az_idx + half + 1)
            r_start = max(0, center_range_idx - half)
            r_end = min(data.shape[0], center_range_idx + half + 1)

            patch = data[r_start:r_end, az_start:az_end].copy()

            # Normalize: replace missing with 0, scale to 0-1
            valid = slice_obj.valid_mask[r_start:r_end, az_start:az_end]
            missing = slice_obj.missing_value

            if rf == RadarField.REFLECTIVITY:
                patch = np.clip(patch, 0, 75) / 75.0
            elif rf == RadarField.VELOCITY:
                patch = np.clip(patch, -75, 75) / 75.0
            elif rf == RadarField.CORRELATION_COEFFICIENT:
                patch = np.clip(patch, 0, 1)
            elif rf == RadarField.DIFFERENTIAL_REFLECTIVITY:
                patch = np.clip(patch, -8, 8) / 8.0

            patch[~valid] = 0.0
            patches[rf] = patch.astype(np.float32)

        return patches

    # ------------------------------------------------------------------
    # Reflectivity features
    # ------------------------------------------------------------------

    def _extract_reflectivity_features(
        self, volume: RadarVolume
    ) -> dict[str, float]:
        """Extract reflectivity-based features."""
        features: dict[str, float] = {}

        for slice_obj in volume.slices[RadarField.REFLECTIVITY]:
            elev_key = f"e{slice_obj.elevation:.1f}"
            data = np.asarray(slice_obj.data).copy()  # Convert to regular array and copy
            valid = np.asarray(slice_obj.valid_mask).copy()

            if valid.sum() < 10:
                continue

            valid_data = data[valid].copy()  # Make copy to ensure writeable

            features[f"{self.PREFIX_REF}max_{elev_key}"] = float(np.max(valid_data))
            features[f"{self.PREFIX_REF}mean_{elev_key}"] = float(np.mean(valid_data))
            features[f"{self.PREFIX_REF}std_{elev_key}"] = float(np.std(valid_data))
            features[f"{self.PREFIX_REF}median_{elev_key}"] = float(np.median(valid_data))
            features[f"{self.PREFIX_REF}p95_{elev_key}"] = float(np.percentile(valid_data, 95))
            features[f"{self.PREFIX_REF}coverage_{elev_key}"] = float(valid.mean())

            # Area above thresholds (echo top proxies)
            for threshold in [35, 45, 50, 55]:
                area = float((valid_data >= threshold).mean())
                features[f"{self.PREFIX_REF}area_gt{threshold}_{elev_key}"] = area

            # Echo concentration (spatial variance)
            if len(data.shape) >= 2 and data.shape[0] > 2 and data.shape[1] > 2:
                features[f"{self.PREFIX_REF}spatial_var_{elev_key}"] = float(
                    np.var(data[valid])
                )
            elif len(data.shape) == 1 and len(valid_data) > 2:
                # 1D case: use variance of valid values
                features[f"{self.PREFIX_REF}spatial_var_{elev_key}"] = float(
                    np.var(valid_data)
                )

        return features

    # ------------------------------------------------------------------
    # Velocity features
    # ------------------------------------------------------------------

    def _extract_velocity_features(self, volume: RadarVolume) -> dict[str, float]:
        """Extract velocity-based features for rotation detection."""
        features: dict[str, float] = {}

        for slice_obj in volume.slices[RadarField.VELOCITY]:
            elev_key = f"e{slice_obj.elevation:.1f}"
            data = slice_obj.data.copy()  # Make copy to avoid read-only issues
            valid = slice_obj.valid_mask

            if valid.sum() < 10:
                continue

            valid_data = data[valid]

            # Basic statistics
            features[f"{self.PREFIX_VEL}max_{elev_key}"] = float(np.max(valid_data))
            features[f"{self.PREFIX_VEL}min_{elev_key}"] = float(np.min(valid_data))
            features[f"{self.PREFIX_VEL}range_{elev_key}"] = float(
                np.max(valid_data) - np.min(valid_data)
            )
            features[f"{self.PREFIX_VEL}abs_max_{elev_key}"] = float(np.max(np.abs(valid_data)))

            # Velocity couplet indicators
            features.update(
                self._compute_couplet_features(data, valid, elev_key)
            )

            # Shear features
            features.update(
                self._compute_shear_features(data, valid, elev_key, slice_obj.ranges)
            )

        return features

    def _compute_couplet_features(
        self, data: np.ndarray, valid: np.ndarray, elev_key: str
    ) -> dict[str, float]:
        """Compute velocity couplet indicators."""
        features: dict[str, float] = {}

        # Find positive and negative velocity regions
        pos_mask = valid & (data > 5.0)
        neg_mask = valid & (data < -5.0)

        if pos_mask.sum() > 0 and neg_mask.sum() > 0:
            max_pos = float(np.max(data[pos_mask]))
            min_neg = float(np.min(data[neg_mask]))

            # Velocity difference (couplet strength)
            features[f"{self.PREFIX_VEL}couplet_delta_{elev_key}"] = max_pos - min_neg

            # Find closest positive-negative pair (separation)
            pos_indices = np.argwhere(pos_mask)
            neg_indices = np.argwhere(neg_mask)

            if len(pos_indices) > 0 and len(neg_indices) > 0:
                # Compute pairwise distances (limited to avoid O(n²))
                min_dist = float("inf")
                pos_subset = pos_indices[:200]
                neg_subset = neg_indices[:200]

                for p in pos_subset:
                    for n in neg_subset:
                        dist = np.sqrt(np.sum((p - n) ** 2))
                        if dist < min_dist:
                            min_dist = dist

                features[f"{self.PREFIX_VEL}couplet_sep_{elev_key}"] = min_dist

            # Estimated vorticity: ΔV / (2 * separation)
            if min_dist > 0:
                separation_km = min_dist * 0.25  # Assume 250m gates
                if separation_km > 0.5:  # Minimum meaningful separation
                    vorticity = (max_pos - min_neg) / (2 * separation_km * 1000)
                    features[f"{self.PREFIX_VEL}vorticity_{elev_key}"] = float(vorticity)

        return features

    def _compute_shear_features(
        self,
        data: np.ndarray,
        valid: np.ndarray,
        elev_key: str,
        ranges: np.ndarray,
    ) -> dict[str, float]:
        """Compute velocity shear features.
        
        Data shape is (azimuths, ranges) - i.e., (rays, gates).
        """
        features: dict[str, float] = {}

        # Range shear: dv/dr - gradient along axis=1 (ranges)
        if data.shape[1] > 2 and len(ranges) == data.shape[1]:
            range_grad = np.gradient(data, ranges, axis=1)
            valid_grad = valid & (np.abs(range_grad) > 0.001)
            if valid_grad.sum() > 0:
                features[f"{self.PREFIX_VEL}range_shear_max_{elev_key}"] = float(
                    np.max(np.abs(range_grad[valid_grad]))
                )
                features[f"{self.PREFIX_VEL}range_shear_mean_{elev_key}"] = float(
                    np.mean(np.abs(range_grad[valid_grad]))
                )

        # Azimuthal shear: dv/dθ - gradient along axis=0 (azimuths)
        if data.shape[0] > 2:
            az_grad = np.gradient(data, axis=0)
            valid_grad = valid & (np.abs(az_grad) > 0.001)
            if valid_grad.sum() > 0:
                features[f"{self.PREFIX_VEL}az_shear_max_{elev_key}"] = float(
                    np.max(np.abs(az_grad[valid_grad]))
                )
                features[f"{self.PREFIX_VEL}az_shear_mean_{elev_key}"] = float(
                    np.mean(np.abs(az_grad[valid_grad]))
                )

        return features

    # ------------------------------------------------------------------
    # Spectrum width features
    # ------------------------------------------------------------------

    def _extract_spectrum_width_features(
        self, volume: RadarVolume
    ) -> dict[str, float]:
        """Extract spectrum width features (turbulence indicator)."""
        features: dict[str, float] = {}

        for slice_obj in volume.slices[RadarField.SPECTRUM_WIDTH]:
            elev_key = f"e{slice_obj.elevation:.1f}"
            data = slice_obj.data.copy()  # Make copy to avoid read-only issues
            valid = slice_obj.valid_mask & (data > 0)

            if valid.sum() < 10:
                continue

            valid_data = data[valid]
            if len(valid_data) == 0:
                continue
                
            features[f"{self.PREFIX_SW}max_{elev_key}"] = float(np.max(valid_data))
            features[f"{self.PREFIX_SW}mean_{elev_key}"] = float(np.mean(valid_data))
            features[f"{self.PREFIX_SW}std_{elev_key}"] = float(np.std(valid_data))

            # High spectrum width area (turbulence)
            features[f"{self.PREFIX_SW}high_area_{elev_key}"] = float(
                (valid_data > 4.0).mean()
            )

        return features

    # ------------------------------------------------------------------
    # Dual-pol features
    # ------------------------------------------------------------------

    def _extract_rho_hv_features(self, volume: RadarVolume) -> dict[str, float]:
        """Extract correlation coefficient features (debris indicator)."""
        features: dict[str, float] = {}

        for slice_obj in volume.slices[RadarField.CORRELATION_COEFFICIENT]:
            elev_key = f"e{slice_obj.elevation:.1f}"
            data = slice_obj.data.copy()  # Make copy to avoid read-only issues
            valid = slice_obj.valid_mask & (data >= 0) & (data <= 1)

            if valid.sum() < 10:
                continue

            valid_data = data[valid]

            features[f"{self.PREFIX_RHO}min_{elev_key}"] = float(np.min(valid_data))
            features[f"{self.PREFIX_RHO}mean_{elev_key}"] = float(np.mean(valid_data))
            features[f"{self.PREFIX_RHO}std_{elev_key}"] = float(np.std(valid_data))

            # Low rho_hv area (potential debris)
            features[f"{self.PREFIX_RHO}low_area_{elev_key}"] = float(
                (valid_data < 0.85).mean()
            )
            features[f"{self.PREFIX_RHO}very_low_area_{elev_key}"] = float(
                (valid_data < 0.7).mean()
            )

        return features

    def _extract_zdr_features(self, volume: RadarVolume) -> dict[str, float]:
        """Extract differential reflectivity features."""
        features: dict[str, float] = {}

        for slice_obj in volume.slices[RadarField.DIFFERENTIAL_REFLECTIVITY]:
            elev_key = f"e{slice_obj.elevation:.1f}"
            data = slice_obj.data.copy()  # Make copy to avoid read-only issues
            valid = slice_obj.valid_mask

            if valid.sum() < 10:
                continue

            valid_data = data[valid]

            features[f"{self.PREFIX_ZDR}min_{elev_key}"] = float(np.min(valid_data))
            features[f"{self.PREFIX_ZDR}mean_{elev_key}"] = float(np.mean(valid_data))
            features[f"{self.PREFIX_ZDR}max_{elev_key}"] = float(np.max(valid_data))
            features[f"{self.PREFIX_ZDR}std_{elev_key}"] = float(np.std(valid_data))

            # Near-zero ZDR area (debris indicator)
            features[f"{self.PREFIX_ZDR}nearzero_area_{elev_key}"] = float(
                (np.abs(valid_data) < 0.5).mean()
            )

        return features

    # ------------------------------------------------------------------
    # Composite features
    # ------------------------------------------------------------------

    def _extract_composite_features(self, volume: RadarVolume) -> dict[str, float]:
        """Extract features combining multiple radar fields."""
        features: dict[str, float] = {}

        # Debris probability: low rho_hV + high DBZ + near-zero ZDR
        if (
            RadarField.CORRELATION_COEFFICIENT in volume.slices
            and RadarField.REFLECTIVITY in volume.slices
        ):
            features.update(self._compute_debris_probability(volume))

        # Rotation strength: velocity couplet + spectrum width
        if (
            RadarField.VELOCITY in volume.slices
            and RadarField.SPECTRUM_WIDTH in volume.slices
        ):
            features.update(self._compute_rotation_strength(volume))

        # Storm intensity index
        features.update(self._compute_storm_intensity(volume))

        return features

    def _compute_debris_probability(
        self, volume: RadarVolume
    ) -> dict[str, float]:
        """Compute a debris probability composite score."""
        features: dict[str, float] = {}

        rho_slices = volume.slices.get(RadarField.CORRELATION_COEFFICIENT, [])
        ref_slices = volume.slices.get(RadarField.REFLECTIVITY, [])

        if not rho_slices or not ref_slices:
            features[f"{self.PREFIX_COMP}debris_prob"] = 0.0
            return features

        # Use lowest elevation for debris detection
        rho_data = rho_slices[0].data
        rho_valid = rho_slices[0].valid_mask
        ref_data = ref_slices[0].data
        ref_valid = ref_slices[0].valid_mask

        combined_valid = rho_valid & ref_valid

        if combined_valid.sum() < 10:
            features[f"{self.PREFIX_COMP}debris_prob"] = 0.0
            return features

        # Debris mask: low rho_hV + high reflectivity
        debris_mask = (
            combined_valid
            & (rho_data < 0.85)
            & (ref_data > 30.0)
        )

        debris_fraction = float(debris_mask.sum() / combined_valid.sum())
        features[f"{self.PREFIX_COMP}debris_prob"] = min(debris_fraction * 10, 1.0)
        features[f"{self.PREFIX_COMP}debris_area"] = float(debris_mask.sum())

        return features

    def _compute_rotation_strength(
        self, volume: RadarVolume
    ) -> dict[str, float]:
        """Compute rotation strength combining velocity and spectrum width."""
        features: dict[str, float] = {}

        vel_slices = volume.slices.get(RadarField.VELOCITY, [])
        sw_slices = volume.slices.get(RadarField.SPECTRUM_WIDTH, [])

        if not vel_slices or not sw_slices:
            return features

        vel_data = vel_slices[0].data
        vel_valid = vel_slices[0].valid_mask
        sw_data = sw_slices[0].data
        sw_valid = sw_slices[0].valid_mask

        combined = vel_valid & sw_valid
        if combined.sum() < 10:
            return features

        # Rotation proxy: high velocity range + high spectrum width
        vel_range = float(np.ptp(vel_data[combined]))
        sw_mean = float(np.mean(sw_data[combined]))

        # Composite rotation strength
        rotation_strength = vel_range * 0.01 * sw_mean
        features[f"{self.PREFIX_COMP}rotation_strength"] = float(rotation_strength)
        features[f"{self.PREFIX_COMP}vel_range"] = vel_range
        features[f"{self.PREFIX_COMP}sw_mean"] = sw_mean

        return features

    def _compute_storm_intensity(self, volume: RadarVolume) -> dict[str, float]:
        """Compute overall storm intensity index."""
        features: dict[str, float] = {}

        ref_slices = volume.slices.get(RadarField.REFLECTIVITY, [])
        if not ref_slices:
            return features

        max_dbz = 0.0
        coverage = 0.0

        for s in ref_slices:
            valid_data = s.data[s.valid_mask]
            if len(valid_data) > 0:
                max_dbz = max(max_dbz, float(np.max(valid_data)))
                coverage = max(coverage, float(s.valid_mask.mean()))

        # Simple intensity index
        intensity = max_dbz * 0.7 + coverage * 30
        features[f"{self.PREFIX_COMP}storm_intensity"] = float(intensity)
        features[f"{self.PREFIX_COMP}max_dbz"] = max_dbz
        features[f"{self.PREFIX_COMP}echo_coverage"] = coverage

        return features

    # ------------------------------------------------------------------
    # Temporal features
    # ------------------------------------------------------------------

    def _extract_temporal_features(
        self, prev_features: dict[str, float], curr_features: dict[str, float]
    ) -> dict[str, float]:
        """Compute temporal change features between two time steps."""
        temporal: dict[str, float] = {}

        for key in curr_features:
            if key in prev_features:
                delta = curr_features[key] - prev_features[key]
                temporal[f"dt_{key}"] = float(delta)

        return temporal
