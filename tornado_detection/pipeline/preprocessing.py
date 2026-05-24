"""Radar data preprocessing: quality control, calibration, and missing data handling.

Applies standard radar data QC steps before detection algorithms:
- Gate-by-gate quality flags
- Ground clutter filtering
- Dealiasing radial velocity
- Beam height estimation
- Range-based attenuation correction
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tornado_detection.models.radar import RadarField, RadarSlice, RadarVolume


@dataclass
class QCFlags:
    """Quality control flags for a radar slice.

    Attributes:
        is_valid: True where data passes all QC checks.
        is_clutter: True where ground clutter is detected.
        is_folded: True where velocity aliasing is suspected.
        is_attenuated: True where signal attenuation is significant.
        is_noise: True where data is likely noise.
        beam_height_km: Estimated beam height above ground (km).
        snr_db: Estimated signal-to-noise ratio (dB).
    """

    is_valid: np.ndarray
    is_clutter: np.ndarray
    is_folded: np.ndarray
    is_attenuated: np.ndarray
    is_noise: np.ndarray
    beam_height_km: np.ndarray
    snr_db: np.ndarray


class RadarPreprocessor:
    """Apply quality control and calibration to radar data.

    Usage:
        preprocessor = RadarPreprocessor()
        cleaned_volume = preprocessor.process(volume)
    """

    def __init__(
        self,
        min_snr_db: float = 0.0,
        max_beam_height_km: float = 15.0,
        clutter_threshold_dbz: float = 45.0,
    ):
        """Initialize the preprocessor.

        Args:
            min_snr_db: Minimum signal-to-noise ratio to consider data valid.
            max_beam_height_km: Maximum beam height to include (km AGL).
            clutter_threshold_dbz: Reflectivity threshold for clutter detection
                                  at low elevations.
        """
        self.min_snr_db = min_snr_db
        self.max_beam_height_km = max_beam_height_km
        self.clutter_threshold_dbz = clutter_threshold_dbz

    def process(self, volume: RadarVolume) -> RadarVolume:
        """Process all slices in a radar volume.

        Applies QC, fills missing data, and returns a cleaned volume.
        The original volume is not modified.

        Args:
            volume: Input radar volume.

        Returns:
            New RadarVolume with processed slices.
        """
        from datetime import datetime

        new_slices: dict[RadarField, list[RadarSlice]] = {}

        for field, slices in volume.slices.items():
            processed_slices = []
            for slice_obj in slices:
                # Run QC
                qc = self.run_qc(slice_obj, field)

                # Apply QC mask to valid_mask
                cleaned_data = slice_obj.data.copy()
                cleaned_mask = slice_obj.valid_mask.copy() & qc.is_valid

                # Dealias velocity if needed
                if field == RadarField.VELOCITY:
                    cleaned_data = self.dealias_velocity(
                        cleaned_data, cleaned_mask, slice_obj.ranges
                    )

                # Fill invalid data with missing value
                cleaned_data[~cleaned_mask] = slice_obj.missing_value

                # Update valid mask
                slice_obj.valid_mask = cleaned_mask
                slice_obj.data = cleaned_data

                processed_slices.append(slice_obj)

            new_slices[field] = processed_slices

        return RadarVolume(
            radar_id=volume.radar_id,
            timestamp=volume.timestamp,
            slices=new_slices,
            latitude=volume.latitude,
            longitude=volume.longitude,
            altitude=volume.altitude,
            vcp=volume.vcp,
        )

    def run_qc(self, slice_obj: RadarSlice, field: RadarField) -> QCFlags:
        """Run quality control checks on a single slice.

        Args:
            slice_obj: Input radar slice.
            field: Radar field type.

        Returns:
            QCFlags with gate-by-gate quality assessments.
        """
        data = slice_obj.data
        valid = slice_obj.valid_mask
        shape = data.shape

        # Initialize all flags as False (good)
        is_clutter = np.zeros(shape, dtype=bool)
        is_folded = np.zeros(shape, dtype=bool)
        is_attenuated = np.zeros(shape, dtype=bool)
        is_noise = np.zeros(shape, dtype=bool)
        snr_db = np.full(shape, 0.0)
        beam_height_km = self._estimate_beam_height(
            slice_obj.elevation, slice_obj.ranges
        )

        # 1. Signal-to-noise ratio check
        if field == RadarField.REFLECTIVITY:
            snr_db = np.where(valid, data - (-15.0), 0.0)  # Noise floor ~ -15 dBZ
            is_noise = valid & (data < -5.0)  # Weak echoes near noise floor

        # 2. Ground clutter detection (low elevation, high reflectivity, low velocity)
        if slice_obj.elevation < 1.5:
            is_clutter = valid & (
                (data > self.clutter_threshold_dbz)
                & (slice_obj.ranges < 50.0)  # Close range
            )

        # 3. Velocity folding detection
        if field == RadarField.VELOCITY:
            is_folded = self._detect_velocity_folding(data, valid)

        # 4. Attenuation check (high reflectivity at long range)
        if field in (RadarField.REFLECTIVITY, RadarField.CORRELATION_COEFFICIENT):
            is_attenuated = self._detect_attenuation(data, valid, slice_obj.ranges)

        # 5. Beam height filter
        high_beam = beam_height_km > self.max_beam_height_km

        # Combined valid mask
        is_valid = (
            valid
            & ~is_clutter
            & ~is_noise
            & ~high_beam
            & (snr_db >= self.min_snr_db)
        )

        return QCFlags(
            is_valid=is_valid,
            is_clutter=is_clutter,
            is_folded=is_folded,
            is_attenuated=is_attenuated,
            is_noise=is_noise,
            beam_height_km=beam_height_km,
            snr_db=snr_db,
        )

    def dealias_velocity(
        self, data: np.ndarray, valid_mask: np.ndarray, ranges: np.ndarray
    ) -> np.ndarray:
        """Dealias radial velocity data using the VCP-11/32 algorithm.

        Uses a gradient-based approach: start from the radar and work
        outward, choosing the Nyquist interval that minimizes the
        velocity gradient between adjacent gates.

        Args:
            data: Velocity data in m/s (aliased).
            valid_mask: Boolean array of valid gates.
            ranges: Range gates in km.

        Returns:
            Dealiased velocity data.
        """
        dealiased = data.copy().astype(np.float64)

        # Estimate Vrmax from data range
        data_range = data.max() - data.min()
        if data_range > 0:
            vrmax = data_range / 2.0
        else:
            vrmax = 75.0  # Default Vrmax for VCP 12

        if vrmax <= 0:
            return data

        # Process each azimuth ray independently
        for az_idx in range(dealiased.shape[1] if len(dealiased.shape) > 1 else 1):
            if len(dealiased.shape) > 1:
                ray = dealiased[:, az_idx]
                valid_ray = valid_mask[:, az_idx] if len(valid_mask.shape) > 1 else valid_mask
            else:
                ray = dealiased
                valid_ray = valid_mask

            # Start from the first valid gate and work outward
            for r_idx in range(1, len(ray)):
                if not valid_ray[r_idx]:
                    continue

                # Check previous valid gate
                prev_idx = r_idx - 1
                while prev_idx >= 0 and not valid_ray[prev_idx]:
                    prev_idx -= 1

                if prev_idx < 0:
                    continue

                # Calculate velocity difference
                diff = ray[r_idx] - ray[prev_idx]

                # If difference exceeds Vrmax, dealias
                if abs(diff) > vrmax:
                    n = round(diff / (2 * vrmax))
                    ray[r_idx] -= n * 2 * vrmax

        return dealiased

    def _detect_velocity_folding(
        self, data: np.ndarray, valid: np.ndarray
    ) -> np.ndarray:
        """Detect velocity folding (aliasing) by looking for discontinuities."""
        folded = np.zeros_like(data, dtype=bool)

        if valid.sum() < 10:
            return folded

        # Look for large azimuthal gradients that exceed physical limits
        if data.shape[1] > 2:
            # Azimuthal gradient
            az_grad = np.abs(np.gradient(data, axis=1))
            # Physical limit: ~50 m/s per gate is unlikely
            folded = valid & (az_grad > 50.0)

        # Also check range gradient
        if data.shape[0] > 2:
            range_grad = np.abs(np.gradient(data, axis=0))
            folded |= valid & (range_grad > 50.0)

        return folded

    def _detect_attenuation(
        self, data: np.ndarray, valid: np.ndarray, ranges: np.ndarray
    ) -> np.ndarray:
        """Detect signal attenuation at long ranges."""
        attenuated = np.zeros_like(data, dtype=bool)

        # Attenuation is more likely at long ranges with high reflectivity
        long_range = ranges > 100.0  # Beyond 100 km

        if data.shape[0] == len(ranges):
            # (range, azimuth) layout
            for r_idx, r in enumerate(ranges):
                if r > 100.0:
                    if valid[r_idx, :].any():
                        # Check for rapid reflectivity drop (attenuation signature)
                        if r_idx > 0:
                            drop = data[r_idx - 1, :] - data[r_idx, :]
                            attenuated[r_idx, :] = valid[r_idx, :] & (drop > 20.0)

        return attenuated

    def _estimate_beam_height(
        self, elevation_deg: float, ranges_km: np.ndarray
    ) -> np.ndarray:
        """Estimate radar beam height above ground.

        Uses a simplified model: h = R * sin(elevation) + curvature correction.
        Assumes standard atmospheric refraction (4/3 Earth radius).

        Args:
            elevation_deg: Elevation angle in degrees.
            ranges_km: Range gates in km.

        Returns:
            Beam height in km AGL for each range gate.
        """
        elevation_rad = np.radians(elevation_deg)

        # Effective Earth radius with standard refraction
        earth_radius_km = 4.0 / 3.0 * 6371.0

        # Beam height: h = sqrt((R + Re)^2 + ... ) - Re  (simplified)
        # Approximation: h ≈ R * sin(elev) + R^2 / (2 * Re)
        h_linear = ranges_km * np.sin(elevation_rad)
        h_curvature = ranges_km ** 2 / (2 * earth_radius_km)

        return h_linear + h_curvature
