"""NEXRAD Level II radar data ingestion.

Reads NEXRAD Level II files (both legacy binary and ASDf formats) using
ARM Py-ART and converts them to standardized RadarVolume objects.

Also supports reading NETCDF4 radar products (e.g., from NSSL or RAP).
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np

from tornado_detection.models.radar import (
    RadarField,
    RadarSlice,
    RadarVolume,
)


# Mapping from Py-ART field names to our RadarField enum
FIELD_NAME_MAP = {
    "reflectivity": RadarField.REFLECTIVITY,
    "dBZ": RadarField.REFLECTIVITY,
    "velocity": RadarField.VELOCITY,
    "VEL": RadarField.VELOCITY,
    "spectrum_width": RadarField.SPECTRUM_WIDTH,
    "SW": RadarField.SPECTRUM_WIDTH,
    "differential_reflectivity": RadarField.DIFFERENTIAL_REFLECTIVITY,
    "ZDR": RadarField.DIFFERENTIAL_REFLECTIVITY,
    "cross_correlation_ratio": RadarField.CORRELATION_COEFFICIENT,
    "rho_hv": RadarField.CORRELATION_COEFFICIENT,
    "RHOHV": RadarField.CORRELATION_COEFFICIENT,
    "diff_phase": RadarField.DIFFERENTIAL_PHASE,
    "PHIDP": RadarField.DIFFERENTIAL_PHASE,
    "specific_differential_phase": RadarField.SPECIFIC_DIFFERENTIAL_PHASE,
    "KDP": RadarField.SPECIFIC_DIFFERENTIAL_PHASE,
}

# Missing / fill values per radar field (standard NEXRAD)
MISSING_VALUES = {
    RadarField.REFLECTIVITY: -32.0,
    RadarField.VELOCITY: -32000.0,
    RadarField.SPECTRUM_WIDTH: -32000.0,
    RadarField.CORRELATION_COEFFICIENT: -1.0,
    RadarField.DIFFERENTIAL_REFLECTIVITY: -32.0,
    RadarField.DIFFERENTIAL_PHASE: -32000.0,
    RadarField.SPECIFIC_DIFFERENTIAL_PHASE: -32000.0,
}


def _resolve_field_name(field_name: str) -> RadarField | None:
    """Resolve a Py-ART field name to our RadarField enum."""
    # Try exact match
    for name, field in FIELD_NAME_MAP.items():
        if name.lower() == field_name.lower():
            return field
    return None


def _get_pyart_attr(obj, attr_name: str, default=None):
    """Safely get an attribute from a Py-ART object that may be a dict or object.
    
    Py-ART readers return different structures:
    - read_nexrad_archive returns dicts for attributes like 'time', 'latitude'
    - Other readers may return objects with .data attribute
    
    This function handles both cases.
    """
    try:
        if isinstance(obj, dict):
            return obj.get(attr_name, default)
        else:
            return getattr(obj, attr_name, default)
    except (KeyError, AttributeError):
        return default


def _get_pyart_data(obj, attr_name: str, default=None):
    """Get the 'data' field from a Py-ART attribute (dict or object)."""
    attr = _get_pyart_attr(obj, attr_name)
    if attr is None:
        return default
    if isinstance(attr, dict):
        return attr.get("data", default)
    else:
        return getattr(attr, "data", default)


def _pyart_to_slice(
    pyart_field_data: dict,
    radar_obj,
    sweep_idx: int,
    start_ray: int,
    end_ray: int,
    radar_field: RadarField,
    radar_id: str,
    timestamp: datetime,
) -> RadarSlice:
    """Convert a single Py-ART field at one sweep to a RadarSlice.
    
    For NEXRAD archive format, data is organized as (total_rays, gates).
    Each sweep contains multiple rays, and we create a 2D slice (rays x gates).
    """
    # Extract data for this sweep (all rays in the sweep)
    sweep_data = pyart_field_data["data"][start_ray:end_ray]
    
    # Keep 2D structure: (num_rays, num_gates)
    # This represents azimuth x range for the sweep
    if len(sweep_data.shape) == 2:
        data = sweep_data.copy()
        num_rays, num_gates = sweep_data.shape
    else:
        # 1D case: single ray
        data = sweep_data.copy().reshape(1, -1)
        num_rays, num_gates = 1, len(sweep_data)
    
    missing = MISSING_VALUES.get(radar_field, -9999.0)

    # Build valid mask
    if radar_field == RadarField.CORRELATION_COEFFICIENT:
        valid_mask = (data > -0.5) & (data <= 1.5)
    elif radar_field == RadarField.VELOCITY or radar_field == RadarField.SPECTRUM_WIDTH:
        valid_mask = data > -1000.0
    else:
        valid_mask = data > -50.0

    # Get range from radar object
    ranges_data = _get_pyart_data(radar_obj, "range")
    ranges = ranges_data[:num_gates] if ranges_data is not None else np.arange(num_gates)
    
    # Get azimuths for this sweep
    azimuths_data = _get_pyart_data(radar_obj, "azimuth")
    if azimuths_data is not None and start_ray < len(azimuths_data):
        # Get azimuths for each ray in this sweep
        sweep_azimuths = azimuths_data[start_ray:end_ray]
        if len(sweep_azimuths) > 0:
            # Use first ray's azimuths (representative for the sweep)
            azimuths = sweep_azimuths[:num_gates] if len(sweep_azimuths) >= num_gates else np.linspace(
                sweep_azimuths[0], sweep_azimuths[-1], num_gates
            )
        else:
            azimuths = np.arange(num_gates)
    else:
        azimuths = np.arange(num_gates)

    # Get elevation for this sweep
    elevation_data = _get_pyart_data(radar_obj, "elevation")
    if elevation_data is not None and start_ray < len(elevation_data):
        elevation = float(elevation_data[start_ray])
    else:
        elevation = float(sweep_idx) * 0.5  # Fallback

    return RadarSlice(
        field=radar_field,
        elevation=elevation,
        data=data,
        azimuths=azimuths.astype(np.float32),
        ranges=(ranges / 1000.0).astype(np.float32),  # meters → km
        valid_mask=valid_mask.astype(bool),
        missing_value=missing,
        timestamp=timestamp,
        radar_id=radar_id,
    )


def read_nexrad_file(
    filepath: str | Path,
    radar_id: str | None = None,
    fields: list[RadarField] | None = None,
) -> RadarVolume:
    """Read a NEXRAD Level II file into a RadarVolume.

    Supports both legacy binary format and ASDf (ARM Standard Data format).

    Args:
        filepath: Path to the NEXRAD file.
        radar_id: Override radar ID. Inferred from filename if not provided.
        fields: List of fields to extract. If None, extracts all available.

    Returns:
        A RadarVolume with all requested fields and elevations.
    """
    try:
        import pyart
    except ImportError:
        raise ImportError(
            "Py-ART is required for NEXRAD ingestion. "
            "Install with: pip install arm-pyart"
        )

    filepath = Path(filepath)

    # Infer radar ID from filename if not provided
    if radar_id is None:
        radar_id = _infer_radar_id(filepath)

    # Try ASDf format first, then legacy
    radar_obj = _try_read_pyart(filepath)

    if radar_obj is None:
        raise ValueError(f"Could not read radar file: {filepath}")

    # Determine timestamp
    timestamp = _extract_timestamp(radar_obj, filepath)

    # Determine which fields to read
    available_fields = _get_available_radar_fields(radar_obj)
    if fields is None:
        fields_to_read = available_fields
    else:
        fields_to_read = [f for f in fields if f in available_fields]

    # Build slices - iterate over sweeps (elevation angles), not individual rays
    slices: dict[RadarField, list[RadarSlice]] = {}
    for radar_field in fields_to_read:
        pyart_name = _find_pyart_field_name(radar_obj, radar_field)
        if pyart_name is None:
            continue

        field_data = radar_obj.fields[pyart_name]
        field_slices = []
        
        # Get number of sweeps from radar object
        nsweeps = getattr(radar_obj, 'nsweeps', 1)
        if isinstance(nsweeps, dict):
            nsweeps = nsweeps.get('data', 1)
        if hasattr(nsweeps, '__len__'):
            nsweeps = len(nsweeps) if isinstance(nsweeps, (list, np.ndarray)) else 1
        
        # Get sweep boundaries
        sweep_start = _get_pyart_data(radar_obj, "sweep_start_ray_index")
        sweep_end = _get_pyart_data(radar_obj, "sweep_end_ray_index")
        
        for sweep_idx in range(nsweeps):
            try:
                # Get ray indices for this sweep
                if sweep_start is not None and sweep_end is not None:
                    start_idx = int(sweep_start[sweep_idx]) if sweep_idx < len(sweep_start) else 0
                    end_idx = int(sweep_end[sweep_idx]) if sweep_idx < len(sweep_end) else start_idx
                else:
                    # Fallback: assume equal division
                    rays_per_sweep = field_data["data"].shape[0] // nsweeps
                    start_idx = sweep_idx * rays_per_sweep
                    end_idx = min((sweep_idx + 1) * rays_per_sweep, field_data["data"].shape[0])
                
                slice_obj = _pyart_to_slice(
                    field_data, radar_obj, sweep_idx, start_idx, end_idx, radar_field, radar_id, timestamp
                )
                field_slices.append(slice_obj)
            except (IndexError, KeyError) as e:
                # Log but continue with other sweeps
                pass

        if field_slices:
            slices[radar_field] = field_slices

    return RadarVolume(
        radar_id=radar_id,
        timestamp=timestamp,
        slices=slices,
        latitude=float(radar_obj.latitude.data[0]) if hasattr(radar_obj.latitude, "data") else 0.0,
        longitude=float(radar_obj.longitude.data[0]) if hasattr(radar_obj.longitude, "data") else 0.0,
        altitude=float(radar_obj.altitude.data[0]) if hasattr(radar_obj.altitude, "data") else 0.0,
        vcp=None,  # Would need to parse from metadata
    )


def read_nexrad_directory(
    directory: str | Path,
    radar_id: str | None = None,
    fields: list[RadarField] | None = None,
    sort_by_time: bool = True,
) -> list[RadarVolume]:
    """Read all NEXRAD files in a directory.

    Args:
        directory: Directory containing NEXRAD files.
        radar_id: Override radar ID.
        fields: Fields to extract.
        sort_by_time: Sort volumes by timestamp.

    Returns:
        List of RadarVolumes.
    """
    directory = Path(directory)
    volumes: list[RadarVolume] = []

    # Look for common NEXRAD file patterns
    patterns = ["*.level2", "*.NL2", "*.asdf", "*.nc", "*.netcdf", "*.gz"]
    files: list[Path] = []
    for pattern in patterns:
        files.extend(directory.glob(pattern))
        files.extend(directory.glob(pattern.upper()))

    for filepath in sorted(files):
        try:
            volume = read_nexrad_file(filepath, radar_id, fields)
            volumes.append(volume)
        except Exception as e:
            # Log and skip bad files — don't fail the whole directory
            print(f"Warning: Skipping {filepath}: {e}")

    if sort_by_time:
        volumes.sort(key=lambda v: v.timestamp)

    return volumes


def _try_read_pyart(filepath: Path) -> object | None:
    """Try reading a file with Py-ART using multiple format readers."""
    try:
        import pyart
    except ImportError:
        return None

    readers = [
        # ASDf format (new NEXRAD)
        (lambda f: pyart.io.read_asdf(str(f)), ["asdf", "nl2", "level2"]),
        # NEXRAD archive (includes gzipped files)
        (lambda f: pyart.io.read_nexrad_archive(str(f)), ["gz", "archive"]),
        # NETCDF4
        (lambda f: pyart.io.read_nexrad_level2(str(f)), ["nc", "netcdf"]),
    ]

    suffix = filepath.suffix.lower().lstrip(".")
    for reader, extensions in readers:
        try:
            if not suffix or suffix in extensions:
                return reader(filepath)
        except Exception:
            continue

    # Try all readers as fallback
    for reader, _ in readers:
        try:
            return reader(filepath)
        except Exception:
            continue

    return None


def _extract_timestamp(radar_obj, filepath: Path) -> datetime:
    """Extract the volume timestamp from radar metadata or filename."""
    # Try time field from Py-ART object (handle both dict and object structures)
    time_attr = _get_pyart_attr(radar_obj, "time")
    if time_attr is not None:
        time_data = _get_pyart_data(radar_obj, "time")
        if time_data is not None and len(time_data) > 0:
            time_sec = time_data[0]
            # Get units from time attribute
            if isinstance(time_attr, dict):
                time_ref = time_attr.get("units", "seconds since 1970-01-01")
            else:
                time_ref = getattr(time_attr, "units", "seconds since 1970-01-01")
            # Parse reference time
            try:
                from datetime import datetime as dt
                # Simple epoch handling
                if "1970" in str(time_ref):
                    return datetime.fromtimestamp(float(time_sec), tz=timezone.utc)
            except (ValueError, OSError):
                pass

    # Fallback: extract from filename (common NEXRAD naming: KTXL20230515_120000_V06)
    return _parse_filename_timestamp(filepath)


def _parse_filename_timestamp(filepath: Path) -> datetime:
    """Try to parse a timestamp from the filename."""
    import re

    name = filepath.stem
    # Common pattern: YYYYMMDD_HHMMSS
    match = re.search(r"(\d{8})[_-]?(\d{6})", name)
    if match:
        date_str = match.group(1)
        time_str = match.group(2)
        try:
            return datetime.strptime(f"{date_str}_{time_str}", "%Y%m%d_%H%M%S").replace(
                tzinfo=timezone.utc
            )
        except ValueError:
            pass

    # Fallback
    return datetime.fromtimestamp(filepath.stat().st_mtime, tz=timezone.utc)


def _infer_radar_id(filepath: Path) -> str:
    """Infer NEXRAD site ID from filename."""
    import re

    name = filepath.name.upper()
    # Pattern: KXXX at start
    match = re.match(r"(K[A-Z]{3})", name)
    if match:
        return match.group(1)
    return "UNKNOWN"


def _get_available_radar_fields(radar_obj) -> set[RadarField]:
    """Get the set of RadarFields available in a Py-ART radar object."""
    available = set()
    for field_name in radar_obj.fields:
        resolved = _resolve_field_name(field_name)
        if resolved:
            available.add(resolved)
    return available


def _find_pyart_field_name(radar_obj, radar_field: RadarField) -> str | None:
    """Find the Py-ART field name for a given RadarField."""
    # Reverse lookup
    reverse_map = {v: k for k, v in FIELD_NAME_MAP.items()}
    expected_name = reverse_map.get(radar_field)
    if expected_name and expected_name in radar_obj.fields:
        return expected_name

    # Try case-insensitive match
    for field_name in radar_obj.fields:
        if _resolve_field_name(field_name) == radar_field:
            return field_name

    return None
