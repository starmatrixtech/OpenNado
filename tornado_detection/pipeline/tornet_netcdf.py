"""TorNet NetCDF dataset loader.

Loads TorNet data from NetCDF (.nc) files extracted from the archive.
Compatible with the existing TorNetLoader interface.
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
class TorNetEvent:
    """A single storm event from the TorNet dataset.

    Attributes:
        event_id: Unique event identifier.
        radar_id: NEXRAD site that observed the event.
        is_tornadic: True if this event produced a tornado.
        ef_rating: Enhanced Fujita rating (0-5) or None if non-tornadic.
        timestamp: Time of the tornado report or peak event time.
        lat: Event latitude.
        lon: Event longitude.
        volumes: List of RadarVolume objects (time sequence).
        label: Binary label (1 = tornadic, 0 = non-tornadic).
    """

    event_id: str
    radar_id: str
    is_tornadic: bool
    ef_rating: int | None = None
    timestamp: datetime | None = None
    lat: float | None = None
    lon: float | None = None
    volumes: list[RadarVolume] = field(default_factory=list)
    label: int = 0

    def __post_init__(self):
        self.label = 1 if self.is_tornadic else 0


class TorNetNetCDFLoader:
    """Load TorNet dataset from NetCDF archives.

    Usage:
        loader = TorNetNetCDFLoader("/path/to/tornet/train/2015")
        events = loader.load_all()
        
        # Or iterate lazily:
        for event in loader.iterate_events():
            process(event)
    """

    # TorNet field name mapping (NetCDF -> RadarField)
    FIELD_MAP = {
        "DBZ": RadarField.REFLECTIVITY,
        "VEL": RadarField.VELOCITY,
        "WIDTH": RadarField.SPECTRUM_WIDTH,
        "RHOHV": RadarField.CORRELATION_COEFFICIENT,
        "ZDR": RadarField.DIFFERENTIAL_REFLECTIVITY,
        "KDP": RadarField.SPECIFIC_DIFFERENTIAL_PHASE,
    }

    def __init__(
        self,
        data_path: str | Path,
        fields: list[RadarField] | None = None,
        max_elevations: int | None = None,
    ):
        """Initialize the NetCDF loader.

        Args:
            data_path: Path to directory containing .nc files.
            fields: Radar fields to load. If None, loads all available.
            max_elevations: Maximum number of elevation angles per field.
        """
        self.data_path = Path(data_path)
        self.fields = fields or list(self.FIELD_MAP.values())
        self.max_elevations = max_elevations

    def load_all(self) -> list[TorNetEvent]:
        """Load all events from the dataset.

        Returns:
            List of TorNetEvent objects.
        """
        events = []
        for event in self.iterate_events():
            events.append(event)
        return events

    def iterate_events(self) -> Iterator[TorNetEvent]:
        """Iterate over NetCDF files lazily.

        Yields:
            TorNetEvent objects.
        """
        nc_files = sorted(self.data_path.glob("*.nc"))
        
        for nc_file in nc_files:
            try:
                yield self._load_event(nc_file)
            except Exception as e:
                print(f"Warning: Skipping {nc_file.name}: {e}")

    def _load_event(self, nc_file: Path) -> TorNetEvent:
        """Load a single event from a NetCDF file.

        Args:
            nc_file: Path to the NetCDF file.

        Returns:
            TorNetEvent object.
        """
        import xarray as xr

        ds = xr.open_dataset(nc_file)

        # Extract metadata
        attrs = dict(ds.attrs)
        event_id = str(attrs.get("event_id", nc_file.stem))
        radar_id = attrs.get("site_name", "UNKNOWN")
        
        # Parse timestamp
        tornado_start = attrs.get("tornado_start_time", "")
        if tornado_start:
            try:
                timestamp = datetime.strptime(tornado_start, "%Y-%m-%d %H:%M:%S")
                timestamp = timestamp.replace(tzinfo=timezone.utc)
            except ValueError:
                timestamp = datetime.now(timezone.utc)
        else:
            timestamp = datetime.now(timezone.utc)

        # Determine if tornadic
        category = attrs.get("category", "")
        # Check filename for event type prefix (TOR_, WRN_, NUL_)
        event_type = nc_file.stem.split("_")[0] if "_" in nc_file.stem else ""
        is_tornadic = (category == "TOR") or (event_type == "TOR")
        
        # EF rating
        ef_rating = int(attrs.get("ef_number", 0)) if attrs.get("ef_number") else None

        # Load volumes
        volumes = self._load_volumes(ds)

        return TorNetEvent(
            event_id=event_id,
            radar_id=radar_id,
            is_tornadic=is_tornadic,
            ef_rating=ef_rating,
            timestamp=timestamp,
            lat=float(attrs.get("site_lat", 0.0)),
            lon=float(attrs.get("site_lon", 0.0)),
            volumes=volumes,
        )

    def _load_volumes(self, ds) -> list[RadarVolume]:
        """Load radar volumes from a NetCDF dataset.

        Args:
            ds: xarray Dataset.

        Returns:
            List of RadarVolume objects.
        """
        volumes = []
        
        n_time = ds.sizes.get("time", 1)
        
        for t_idx in range(n_time):
            volume_slices = {}
            
            for nc_field, radar_field in self.FIELD_MAP.items():
                if radar_field not in self.fields:
                    continue
                if nc_field not in ds:
                    continue
                
                try:
                    slices = self._extract_slices(ds, nc_field, radar_field, t_idx)
                    if slices:
                        volume_slices[radar_field] = slices
                except Exception:
                    continue
            
            if volume_slices:
                # Offset timestamp for time steps
                event_ts = datetime.now(timezone.utc)
                if n_time > 1:
                    from datetime import timedelta
                    event_ts = event_ts + timedelta(minutes=t_idx * 5)
                
                # Get radar location from metadata
                lat = float(ds.attrs.get("site_lat", 0.0))
                lon = float(ds.attrs.get("site_lon", 0.0))
                radar_id = ds.attrs.get("site_name", "UNKNOWN")
                
                volume = RadarVolume(
                    radar_id=radar_id,
                    timestamp=event_ts,
                    slices=volume_slices,
                    latitude=lat,
                    longitude=lon,
                    altitude=0.0,  # Ground-based radar
                )
                volumes.append(volume)
        
        return volumes

    def _extract_slices(
        self,
        ds,
        nc_field: str,
        radar_field: RadarField,
        time_idx: int,
    ) -> list[RadarSlice]:
        """Extract RadarSlice objects from NetCDF field data.

        Args:
            ds: xarray Dataset.
            nc_field: NetCDF field name.
            radar_field: Target RadarField enum.
            time_idx: Time step index.

        Returns:
            List of RadarSlice objects.
        """
        data_arr = ds[nc_field].values
        
        # TorNet NetCDF structure: (time, azimuth, range, sweep)
        n_time = ds.sizes.get("time", 1)
        n_azimuth = ds.sizes.get("azimuth", 360)
        n_range = ds.sizes.get("range", 460)
        n_sweep = ds.sizes.get("sweep", 1)
        
        # Get elevation angles
        elevations = ds["elevation"].values if "elevation" in ds else np.arange(n_sweep) * 0.5
        
        # Missing value defaults
        missing_value = {
            RadarField.REFLECTIVITY: -32.0,
            RadarField.VELOCITY: -32000.0,
            RadarField.SPECTRUM_WIDTH: -32000.0,
            RadarField.CORRELATION_COEFFICIENT: -1.0,
            RadarField.DIFFERENTIAL_REFLECTIVITY: -32.0,
            RadarField.SPECIFIC_DIFFERENTIAL_PHASE: -100.0,
        }.get(radar_field, -9999.0)
        
        slices = []
        max_elev = self.max_elevations or n_sweep
        
        for elev_idx in range(min(max_elev, n_sweep)):
            # Extract slice data: (time, azimuth, range, sweep)
            slice_data = data_arr[time_idx, :, :, elev_idx]
            
            # Handle NaN values
            if np.isnan(slice_data).any():
                if radar_field == RadarField.VELOCITY:
                    slice_data = np.nan_to_num(slice_data, nan=-32000.0)
                elif radar_field == RadarField.SPECTRUM_WIDTH:
                    slice_data = np.nan_to_num(slice_data, nan=-32000.0)
                elif radar_field == RadarField.CORRELATION_COEFFICIENT:
                    slice_data = np.nan_to_num(slice_data, nan=-1.0)
                else:
                    slice_data = np.nan_to_num(slice_data, nan=-32.0)
            
            # Create valid mask
            if radar_field == RadarField.CORRELATION_COEFFICIENT:
                valid = (slice_data > -0.5) & (slice_data <= 1.5)
            elif radar_field in (RadarField.VELOCITY, RadarField.SPECTRUM_WIDTH):
                valid = slice_data > -1000.0
            else:
                valid = slice_data > -50.0
            
            # Generate coordinate arrays
            azimuths = np.linspace(0, 360, slice_data.shape[0], endpoint=False)
            ranges = np.arange(slice_data.shape[1]) * 0.25  # 250m gate spacing
            
            slices.append(
                RadarSlice(
                    field=radar_field,
                    elevation=float(elevations[elev_idx]) if elev_idx < len(elevations) else elev_idx * 0.5,
                    data=slice_data.astype(np.float32),
                    azimuths=azimuths.astype(np.float32),
                    ranges=ranges.astype(np.float32),
                    valid_mask=valid.astype(bool),
                    missing_value=missing_value,
                    timestamp=datetime.now(timezone.utc),
                    radar_id="UNKNOWN",
                )
            )
        
        return slices


def load_tornet_netcdf(
    data_path: str | Path,
    fields: list[RadarField] | None = None,
) -> list[TorNetEvent]:
    """Convenience function to load TorNet from NetCDF files.

    Args:
        data_path: Path to directory containing .nc files.
        fields: Radar fields to load.

    Returns:
        List of TorNetEvent objects.
    """
    loader = TorNetNetCDFLoader(data_path, fields=fields)
    return loader.load_all()
