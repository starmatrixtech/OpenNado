"""NEXRAD Level II dataset loader.

Loads NEXRAD Level II data from Py-ART compatible files and converts
to RadarVolume objects compatible with the existing pipeline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np

from tornado_detection.models.radar import (
    RadarField,
    RadarSlice,
    RadarVolume,
)


@dataclass
class NEXRADScan:
    """A single NEXRAD scan event.

    Attributes:
        scan_id: Unique scan identifier (filename).
        radar_id: NEXRAD site identifier.
        timestamp: Scan timestamp.
        volumes: List of RadarVolume objects.
    """

    scan_id: str
    radar_id: str
    timestamp: datetime
    volumes: list[RadarVolume] = field(default_factory=list)


class NEXRADLoader:
    """Load NEXRAD Level II data from Py-ART compatible files.

    Usage:
        loader = NEXRADLoader("/path/to/nexrad/events")
        scans = loader.load_all()
        
        # Or iterate lazily:
        for scan in loader.iterate_scans():
            process(scan)
    """

    # Field mapping from Py-ART to RadarField
    FIELD_MAP = {
        "reflectivity": RadarField.REFLECTIVITY,
        "velocity": RadarField.VELOCITY,
        "spectrum_width": RadarField.SPECTRUM_WIDTH,
        "cross_correlation_ratio": RadarField.CORRELATION_COEFFICIENT,
        "differential_reflectivity": RadarField.DIFFERENTIAL_REFLECTIVITY,
        "differential_phase": RadarField.DIFFERENTIAL_PHASE,
        "specific_differential_phase": RadarField.SPECIFIC_DIFFERENTIAL_PHASE,
    }

    def __init__(
        self,
        data_path: str | Path,
        fields: list[RadarField] | None = None,
        max_sweeps: int | None = None,
    ):
        """Initialize the NEXRAD loader.

        Args:
            data_path: Path to directory containing NEXRAD files.
            fields: Radar fields to load. If None, loads all available.
            max_sweeps: Maximum number of sweeps to load per scan.
        """
        self.data_path = Path(data_path)
        self.fields = fields or list(self.FIELD_MAP.values())
        self.max_sweeps = max_sweeps

    def load_all(self) -> list[NEXRADScan]:
        """Load all scans from the dataset.

        Returns:
            List of NEXRADScan objects.
        """
        scans = []
        for scan in self.iterate_scans():
            scans.append(scan)
        return scans

    def iterate_scans(self) -> Iterator[NEXRADScan]:
        """Iterate over NEXRAD files lazily.

        Yields:
            NEXRADScan objects.
        """
        # Find all files (no extension, or common extensions)
        files = []
        for item in self.data_path.rglob("*"):
            if item.is_file() and not item.name.startswith("."):
                files.append(item)
        
        for file in sorted(files):
            try:
                yield self._load_scan(file)
            except Exception as e:
                print(f"Warning: Skipping {file.name}: {e}")

    def _load_scan(self, file: Path) -> NEXRADScan:
        """Load a single scan from a NEXRAD file.

        Args:
            file: Path to the NEXRAD file.

        Returns:
            NEXRADScan object.
        """
        import pyart

        radar = pyart.io.read(str(file))
        
        # Extract metadata
        scan_id = file.stem
        radar_id = self._extract_radar_id(file.name)
        
        # Extract timestamp from filename or radar metadata
        timestamp = self._extract_timestamp(file.name)
        
        # Load volumes (one per sweep group or time segment)
        volumes = self._load_volumes(radar)
        
        return NEXRADScan(
            scan_id=scan_id,
            radar_id=radar_id,
            timestamp=timestamp,
            volumes=volumes,
        )

    def _extract_radar_id(self, filename: str) -> str:
        """Extract radar site ID from filename.

        Args:
            filename: NEXRAD filename (e.g., KTBW20240412_000314_V06).

        Returns:
            Radar site identifier (e.g., KTBW).
        """
        # NEXRAD filenames start with 4-letter radar ID
        if len(filename) >= 4:
            return filename[:4].upper()
        return "UNKNOWN"

    def _extract_timestamp(self, filename: str) -> datetime:
        """Extract timestamp from filename.

        Args:
            filename: NEXRAD filename (e.g., KTBW20240412_000314_V06).

        Returns:
            datetime object.
        """
        import re

        # Pattern: KTBW20240412_000314_V06
        #         YYYYMMDD_HHMMSS
        match = re.search(r"(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", filename)
        if match:
            year, month, day, hour, minute, second = match.groups()
            return datetime(
                int(year), int(month), int(day),
                int(hour), int(minute), int(second),
                tzinfo=timezone.utc
            )
        return datetime.now(timezone.utc)

    def _load_volumes(self, radar) -> list[RadarVolume]:
        """Load radar volumes from a Py-ART Radar object.

        Args:
            radar: Py-ART Radar object.

        Returns:
            List of RadarVolume objects.
        """
        volumes = []
        
        # NEXRAD data is typically organized in sweeps
        # Group sweeps into volumes (by time or sweep groups)
        n_sweeps = radar.nsweeps
        max_sweeps = self.max_sweeps or n_sweeps
        
        # Find sweeps with valid data (skip sweeps with all masked values)
        valid_sweeps = []
        for sweep_idx in range(min(max_sweeps, n_sweeps)):
            try:
                sweep_start_data = radar.sweep_start_ray_index.get("data", radar.sweep_start_ray_index)
                sweep_end_data = radar.sweep_end_ray_index.get("data", radar.sweep_end_ray_index)
                if hasattr(sweep_start_data, "__getitem__"):
                    s_start = int(sweep_start_data[sweep_idx])
                    s_end = int(sweep_end_data[sweep_idx])
                    
                    # Check if this sweep has valid velocity data
                    if 'velocity' in radar.fields:
                        vel = radar.fields['velocity']['data']
                        sweep_vel = vel[s_start:s_end+1, :]
                        if hasattr(sweep_vel, 'mask'):
                            valid_count = np.sum(~sweep_vel.mask)
                        else:
                            valid_count = np.sum(~np.isnan(sweep_vel))
                        
                        if valid_count > 0:
                            valid_sweeps.append(sweep_idx)
                    else:
                        valid_sweeps.append(sweep_idx)
            except Exception:
                continue
        
        # Use valid sweeps instead of all sweeps
        sweep_indices = valid_sweeps if valid_sweeps else list(range(min(max_sweeps, n_sweeps)))
        
        for sweep_idx in sweep_indices:
            try:
                volume = self._create_volume(radar, sweep_idx)
                if volume:
                    volumes.append(volume)
            except Exception:
                continue
        
        return volumes

    def _create_volume(self, radar, sweep_idx: int) -> RadarVolume | None:
        """Create a RadarVolume from a sweep.

        Args:
            radar: Py-ART Radar object.
            sweep_idx: Sweep index.

        Returns:
            RadarVolume object or None.
        """
        # Get sweep information (Py-ART uses dict structure with 'data' key)
        sweep_start_data = radar.sweep_start_ray_index.get("data", radar.sweep_start_ray_index)
        sweep_end_data = radar.sweep_end_ray_index.get("data", radar.sweep_end_ray_index)
        
        if hasattr(sweep_start_data, "__getitem__"):
            sweep_start = int(sweep_start_data[sweep_idx])
            sweep_end = int(sweep_end_data[sweep_idx])
        else:
            # Fallback for different Py-ART versions
            sweep_start = 0
            sweep_end = radar.nrays - 1
        
        n_rays = int(sweep_end - sweep_start + 1)
        
        if n_rays <= 0 or n_rays > radar.nrays:
            return None
        
        if n_rays <= 0:
            return None
        
        # Extract radar location
        lat = float(radar.latitude["data"][0])
        lon = float(radar.longitude["data"][0])
        alt = float(radar.altitude["data"][0])
        
        # Create timestamp
        time_data = radar.time["data"]
        if len(time_data) > sweep_start:
            # Convert from seconds since epoch
            ts = datetime.fromtimestamp(
                time_data[sweep_start], tz=timezone.utc
            )
        else:
            ts = datetime.now(timezone.utc)
        
        # Load slices for each field
        volume_slices = {}
        
        for pyart_field, radar_field in self.FIELD_MAP.items():
            if radar_field not in self.fields:
                continue
            if pyart_field not in radar.fields:
                continue
            
            try:
                slices = self._extract_slices(
                    radar, pyart_field, radar_field,
                    sweep_start, sweep_end, n_rays, sweep_idx
                )
                if slices:
                    volume_slices[radar_field] = slices
            except Exception:
                continue
        
        # Note: Correlation filtering is NOT applied in loader because correlation data
        # often exists in different sweeps than velocity data (only 0.8% overlap in NEXRAD files).
        # Correlation will be used in detection agent for debris ball identification instead.
        
        if not volume_slices:
            return None
        
        return RadarVolume(
            radar_id=self._extract_radar_id(radar.instrument_name if hasattr(radar, "instrument_name") else "UNKNOWN"),
            timestamp=ts,
            slices=volume_slices,
            latitude=lat,
            longitude=lon,
            altitude=alt,
        )

    def _extract_slices(
        self,
        radar,
        pyart_field: str,
        radar_field: RadarField,
        sweep_start: int,
        sweep_end: int,
        n_rays: int,
        sweep_idx: int,
    ) -> list[RadarSlice]:
        """Extract RadarSlice objects from Py-ART field data.

        Args:
            radar: Py-ART Radar object.
            pyart_field: Py-ART field name.
            radar_field: Target RadarField enum.
            sweep_start: Start ray index.
            sweep_end: End ray index.
            n_rays: Number of rays in sweep.
            sweep_idx: Sweep index (for elevation lookup).

        Returns:
            List of RadarSlice objects.
        """
        field_data = radar.fields[pyart_field]["data"]
        
        # Field shape: (n_rays, n_gates)
        if field_data.shape[0] < sweep_end + 1:
            return []
        
        # Get gate spacing and azimuths
        gate_range = radar.range["data"]
        n_gates = min(len(gate_range), field_data.shape[1])
        
        # Missing value defaults
        missing_value = {
            RadarField.REFLECTIVITY: -32.0,
            RadarField.VELOCITY: -32000.0,
            RadarField.SPECTRUM_WIDTH: -32000.0,
            RadarField.CORRELATION_COEFFICIENT: -1.0,
            RadarField.DIFFERENTIAL_REFLECTIVITY: -32.0,
            RadarField.DIFFERENTIAL_PHASE: 360.0,
            RadarField.SPECIFIC_DIFFERENTIAL_PHASE: -100.0,
        }.get(radar_field, -9999.0)
        
        slices = []
        
        # For NEXRAD, create one slice per elevation (sweep) preserving 2D structure
        # Extract data for this sweep: shape (n_rays, n_gates)
        sweep_data = field_data[sweep_start:sweep_end + 1, :n_gates]
        
        if len(sweep_data) > 0:
            # Get actual azimuths for each ray in this sweep
            if hasattr(radar, 'azimuth') and isinstance(radar.azimuth, dict):
                all_azimuths = radar.azimuth.get("data", radar.azimuth)
                ray_azimuths = all_azimuths[sweep_start:sweep_end + 1]
            elif hasattr(radar, 'get_azimuth'):
                ray_azimuths = radar.get_azimuth(sweep_start, sweep_end + 1)
            else:
                # Fallback: generate from sweep start
                ray_azimuths = np.linspace(0, 360, len(sweep_data), endpoint=False)
            
            # Get elevation for this sweep
            if hasattr(radar, 'get_elevation'):
                all_elevations = radar.get_elevation(sweep_idx)
                if hasattr(all_elevations, '__len__'):
                    elevation = float(np.mean(all_elevations))
                else:
                    elevation = float(all_elevations) if np.isscalar(all_elevations) else 0.5
            elif hasattr(radar, 'elevation') and isinstance(radar.elevation, dict):
                elev_data = radar.elevation.get("data", radar.elevation)
                if hasattr(elev_data, '__len__'):
                    elevation = float(np.mean(elev_data))
                else:
                    elevation = 0.5 + sweep_idx * 0.5
            else:
                elevation = 0.5 + sweep_idx * 0.5
            
            # Ranges
            ranges = gate_range[:n_gates].astype(np.float32) / 1000.0  # Convert to km
            
            # Handle masked arrays - keep 2D structure
            if hasattr(sweep_data, "mask"):
                valid_mask = ~np.ma.getmaskarray(sweep_data)
                filled_data = sweep_data.filled(missing_value)
            else:
                valid_mask = ~np.isnan(sweep_data)
                filled_data = np.nan_to_num(sweep_data, nan=missing_value)
            
            # Create a single RadarSlice with 2D data (n_rays × n_gates)
            slices.append(
                RadarSlice(
                    field=radar_field,
                    elevation=float(elevation),
                    data=filled_data.astype(np.float32),
                    azimuths=ray_azimuths.astype(np.float32),
                    ranges=ranges,
                    valid_mask=valid_mask.astype(bool),
                    missing_value=missing_value,
                    timestamp=datetime.now(timezone.utc),
                    radar_id="UNKNOWN",
                )
            )
        
        return slices


def load_nexrad(
    data_path: str | Path,
    fields: list[RadarField] | None = None,
) -> list[NEXRADScan]:
    """Convenience function to load NEXRAD data.

    Args:
        data_path: Path to directory containing NEXRAD files.
        fields: Radar fields to load.

    Returns:
        List of NEXRADScan objects.
    """
    loader = NEXRADLoader(data_path, fields=fields)
    return loader.load_all()
