"""TorNet dataset loader.

The TorNet dataset contains 10 years of full-resolution polarimetric
WSR-88D radar data sampled from reported storm events (both tornadic
and non-tornadic). This module loads TorNet data into standardized
RadarVolume objects and provides labeled training samples.

TorNet data is typically stored as Zarr or HDF5 archives with one
dataset per storm event, containing:
- Multiple radar fields (DBZ, VEL, SW, RHOHV, ZDR, PHIDP, KDP)
- Multiple elevation angles
- Time sequences (typically 60-min windows centered on event time)
- Labels: tornadic (1) or non-tornadic (0)
- Event metadata: radar site, time, location, F/EF rating

Reference: https://github.com/augustustq-hu/tornet
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np

from tornado_detection.models.radar import (
    AlertState,
    DetectionResult,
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


@dataclass
class TorNetSplit:
    """A train/validation/test split of TorNet events.

    Attributes:
        train: Events in the training set.
        val: Events in the validation set.
        test: Events in the test set.
    """

    train: list[TorNetEvent]
    val: list[TorNetEvent]
    test: list[TorNetEvent]

    @property
    def all_events(self) -> list[TorNetEvent]:
        return self.train + self.val + self.test

    @property
    def n_tornadic(self) -> int:
        return sum(1 for e in self.all_events if e.is_tornadic)

    @property
    def n_non_tornadic(self) -> int:
        return len(self.all_events) - self.n_tornadic

    def summary(self) -> str:
        return (
            f"TorNet Split: {len(self.all_events)} events total\n"
            f"  Tornadic: {self.n_tornadic} | Non-tornadic: {self.n_non_tornadic}\n"
            f"  Train: {len(self.train)} | Val: {len(self.val)} | Test: {len(self.test)}"
        )


class TorNetLoader:
    """Load TorNet dataset from Zarr or HDF5 archives.

    Usage:
        loader = TorNetLoader("/path/to/tornet")
        events = loader.load_all()
        split = loader.load_split(train_frac=0.7, val_frac=0.15)

        # Or iterate lazily for memory efficiency:
        for event in loader.iterate_events():
            process(event)
    """

    # Standard TorNet fields
    TORNET_FIELDS = [
        RadarField.REFLECTIVITY,
        RadarField.VELOCITY,
        RadarField.SPECTRUM_WIDTH,
        RadarField.CORRELATION_COEFFICIENT,
        RadarField.DIFFERENTIAL_REFLECTIVITY,
        RadarField.DIFFERENTIAL_PHASE,
        RadarField.SPECIFIC_DIFFERENTIAL_PHASE,
    ]

    # TorNet field name mapping (from TorNet format to our RadarField)
    TORNET_FIELD_MAP = {
        "DBZ": RadarField.REFLECTIVITY,
        "VEL": RadarField.VELOCITY,
        "SW": RadarField.SPECTRUM_WIDTH,
        "RHOHV": RadarField.CORRELATION_COEFFICIENT,
        "ZDR": RadarField.DIFFERENTIAL_REFLECTIVITY,
        "PHIDP": RadarField.DIFFERENTIAL_PHASE,
        "KDP": RadarField.SPECIFIC_DIFFERENTIAL_PHASE,
    }

    def __init__(
        self,
        data_path: str | Path,
        fields: list[RadarField] | None = None,
        max_elevations: int | None = None,
    ):
        """Initialize the TorNet loader.

        Args:
            data_path: Path to the TorNet dataset directory or Zarr store.
            fields: Radar fields to load. If None, loads all available.
            max_elevations: Maximum number of elevation angles to load
                           per field. Reduces memory usage.
        """
        self.data_path = Path(data_path)
        self.fields = fields or self.TORNET_FIELDS
        self.max_elevations = max_elevations
        
        # Validate that the path exists
        if not self.data_path.exists():
            raise FileNotFoundError(f"TorNet data path does not exist: {self.data_path}")
    
    def load(self, event_id: str | None = None) -> TorNetEvent | list[TorNetEvent]:
        """Load data from the dataset.
        
        Args:
            event_id: Optional specific event ID to load. If None, loads all events.
            
        Returns:
            Single TorNetEvent if event_id provided, otherwise list of all events.
        """
        if event_id is not None:
            return self.load_event(event_id)
        return self.load_all()

    def load_all(self) -> list[TorNetEvent]:
        """Load all events from the dataset.

        Returns:
            List of TorNetEvent objects.
        """
        events: list[TorNetEvent] = []
        for event in self.iterate_events():
            events.append(event)
        return events

    def load_split(
        self,
        train_frac: float = 0.7,
        val_frac: float = 0.15,
        seed: int = 42,
        stratified: bool = True,
    ) -> TorNetSplit:
        """Load and split the dataset into train/val/test sets.

        Args:
            train_frac: Fraction for training.
            val_frac: Fraction for validation.
            seed: Random seed for reproducibility.
            stratified: If True, maintain tornadic/non-tornadic ratio
                       in each split.

        Returns:
            TorNetSplit with train/val/test event lists.
        """
        events = self.load_all()
        rng = np.random.RandomState(seed)

        if stratified:
            # Stratified split
            tornadic = [e for e in events if e.is_tornadic]
            non_tornadic = [e for e in events if not e.is_tornadic]

            train_t, val_t, test_t = self._stratified_split(
                tornadic, train_frac, val_frac, rng
            )
            train_nt, val_nt, test_nt = self._stratified_split(
                non_tornadic, train_frac, val_frac, rng
            )

            train = train_t + train_nt
            val = val_t + val_nt
            test = test_t + test_nt
        else:
            indices = rng.permutation(len(events))
            n_train = int(len(events) * train_frac)
            n_val = int(len(events) * val_frac)

            train = [events[i] for i in indices[:n_train]]
            val = [events[i] for i in indices[n_train : n_train + n_val]]
            test = [events[i] for i in indices[n_train + n_val :]]

        return TorNetSplit(train=train, val=val, test=test)

    def iterate_events(self) -> Iterator[TorNetEvent]:
        """Lazily iterate over events in the dataset.

        Yields:
            TorNetEvent objects one at a time.
        """
        if self.data_path.suffix in (".zarr",):
            yield from self._iterate_zarr()
        elif self.data_path.is_dir():
            yield from self._iterate_directory()
        else:
            raise ValueError(
                f"Data path must be a Zarr store or directory: {self.data_path}"
            )

    def load_event(self, event_id: str) -> TorNetEvent:
        """Load a single event by ID.

        Args:
            event_id: Unique event identifier.

        Returns:
            TorNetEvent object.
        """
        for event in self.iterate_events():
            if event.event_id == event_id:
                return event
        raise KeyError(f"Event not found: {event_id}")

    def _iterate_zarr(self) -> Iterator[TorNetEvent]:
        """Iterate over events stored in a Zarr archive."""
        try:
            import zarr
        except ImportError:
            raise ImportError(
                "Zarr is required for TorNet loading. "
                "Install with: pip install zarr"
            )

        store = zarr.open(str(self.data_path), mode="r")

        # TorNet Zarr structure: each event is a group
        # /events/{event_id}/fields/{field_name}/{elevation}
        events_group = store.get("events", store.get("storms", None))
        if events_group is None:
            # Try flat structure: each child is an event
            event_ids = [k for k in store.keys() if not k.startswith(".")]
        else:
            event_ids = list(events_group.keys())

        for event_id in event_ids:
            try:
                event = self._load_zarr_event(store, event_id)
                if event is not None:
                    yield event
            except Exception as e:
                print(f"Warning: Skipping event {event_id}: {e}")

    def _load_zarr_event(self, store, event_id: str) -> TorNetEvent | None:
        """Load a single event from a Zarr store."""
        try:
            import zarr
        except ImportError:
            return None

        # Navigate to event group
        event_group = store.get("events", store).get(event_id, None)
        if event_group is None:
            event_group = store.get(event_id, None)
        if event_group is None:
            return None

        # Read metadata
        metadata = self._read_zarr_metadata(event_group)

        # Read radar volumes
        volumes = self._read_zarr_volumes(event_group, metadata)

        return TorNetEvent(
            event_id=event_id,
            radar_id=metadata.get("radar_id", "UNKNOWN"),
            is_tornadic=bool(metadata.get("is_tornadic", metadata.get("tornadic", 0))),
            ef_rating=metadata.get("ef_rating"),
            timestamp=metadata.get("timestamp"),
            lat=metadata.get("lat"),
            lon=metadata.get("lon"),
            volumes=volumes,
        )

    def _read_zarr_metadata(self, group) -> dict:
        """Read event metadata from Zarr group attributes."""
        metadata = {}

        # Try .attrs (Zarr attributes)
        if hasattr(group, "attrs"):
            for key, value in group.attrs.asdict().items():
                metadata[key] = value

        # Also try a metadata array/file
        for name in ["metadata", "meta", "info"]:
            if name in group:
                try:
                    meta_arr = group[name][:]
                    if hasattr(meta_arr, "item"):
                        metadata.update(meta_arr.item())
                except Exception:
                    pass

        return metadata

    def _read_zarr_volumes(
        self, group, metadata: dict
    ) -> list[RadarVolume]:
        """Read radar volumes from a Zarr event group."""
        volumes: list[RadarVolume] = []

        # Find the fields array
        # TorNet structure: fields[field][time][elevation][azimuth][range]
        # or: fields[field][elevation][time][azimuth][range]
        fields_group = group.get("fields", group.get("data", None))
        if fields_group is None:
            return volumes

        # Determine time dimension structure
        # Try to find time steps
        time_steps = self._detect_time_steps(fields_group)

        for t_idx in range(time_steps):
            volume_slices: dict[RadarField, list[RadarSlice]] = {}

            for field_name, radar_field in self.TORNET_FIELD_MAP.items():
                if radar_field not in self.fields:
                    continue

                if field_name not in fields_group:
                    continue

                try:
                    field_data = fields_group[field_name]
                    slices = self._extract_field_slices(
                        field_data, radar_field, t_idx, metadata
                    )
                    if slices:
                        volume_slices[radar_field] = slices
                except Exception:
                    continue

            if volume_slices:
                timestamp = metadata.get("timestamp")
                if timestamp and time_steps > 1:
                    # Offset timestamp by time step
                    from datetime import timedelta
                    timestamp = timestamp + timedelta(minutes=t_idx * 5)

                volume = RadarVolume(
                    radar_id=metadata.get("radar_id", "UNKNOWN"),
                    timestamp=timestamp or datetime.now(timezone.utc),
                    slices=volume_slices,
                    latitude=metadata.get("radar_lat", 0.0),
                    longitude=metadata.get("radar_lon", 0.0),
                    altitude=metadata.get("radar_alt", 0.0),
                )
                volumes.append(volume)

        return volumes

    def _detect_time_steps(self, fields_group) -> int:
        """Detect the number of time steps in the data."""
        # Check first available field
        for field_name in self.TORNET_FIELD_MAP:
            if field_name in fields_group:
                data = fields_group[field_name]
                # Typical shapes: (time, elev, az, range) or (elev, time, az, range)
                if data.shape[0] > 20 and data.shape[0] < 100:
                    return data.shape[0]  # Likely time dimension
                elif len(data.shape) > 2 and 5 < data.shape[1] < 50:
                    return data.shape[1]  # Time as second dim
                return 1  # Single time step
        return 1

    def _extract_field_slices(
        self,
        field_data,
        radar_field: RadarField,
        time_idx: int,
        metadata: dict,
    ) -> list[RadarSlice]:
        """Extract RadarSlice objects from field data at a given time step."""
        import numpy as np

        data_arr = field_data[:]
        slices: list[RadarSlice] = []

        # Determine data layout and extract per-elevation slices
        if len(data_arr.shape) == 4:
            # (time, elev, az, range) or (elev, time, az, range)
            if data_arr.shape[0] <= 20:
                # (elev, time, az, range)
                time_data = data_arr[:, time_idx, :, :]
            else:
                # (time, elev, az, range)
                time_data = data_arr[time_idx, :, :, :]
        elif len(data_arr.shape) == 3:
            # Single time step: (elev, az, range)
            time_data = data_arr if time_idx == 0 else None
        else:
            return slices

        if time_data is None or time_data.shape[0] == 0:
            return slices

        max_elev = self.max_elevations or time_data.shape[0]

        # Standard missing values per field
        missing = {
            RadarField.REFLECTIVITY: -32.0,
            RadarField.VELOCITY: -32000.0,
            RadarField.SPECTRUM_WIDTH: -32000.0,
            RadarField.CORRELATION_COEFFICIENT: -1.0,
            RadarField.DIFFERENTIAL_REFLECTIVITY: -32.0,
        }.get(radar_field, -9999.0)

        for elev_idx in range(min(max_elev, time_data.shape[0])):
            slice_data = time_data[elev_idx]

            # Build valid mask
            if radar_field == RadarField.CORRELATION_COEFFICIENT:
                valid = (slice_data > -0.5) & (slice_data <= 1.5)
            elif radar_field in (RadarField.VELOCITY, RadarField.SPECTRUM_WIDTH):
                valid = slice_data > -1000.0
            else:
                valid = slice_data > -50.0

            # Generate azimuth and range arrays (standard TorNet geometry)
            n_az = slice_data.shape[1] if len(slice_data.shape) > 1 else 360
            n_range = slice_data.shape[2] if len(slice_data.shape) > 2 else slice_data.shape[1]

            azimuths = np.linspace(0, 360, n_az, endpoint=False)
            ranges = np.arange(n_range) * 0.25  # 250m gate spacing

            slices.append(
                RadarSlice(
                    field=radar_field,
                    elevation=float(elev_idx) * 0.5,  # Approximate elevation spacing
                    data=slice_data.astype(np.float32),
                    azimuths=azimuths.astype(np.float32),
                    ranges=ranges.astype(np.float32),
                    valid_mask=valid.astype(bool),
                    missing_value=missing,
                    timestamp=metadata.get("timestamp", datetime.now(timezone.utc)),
                    radar_id=metadata.get("radar_id", "UNKNOWN"),
                )
            )

        return slices

    def _iterate_directory(self) -> Iterator[TorNetEvent]:
        """Iterate over events in a directory structure.

        Expects subdirectories or files named by event ID.
        """
        # Look for event subdirectories or Zarr stores
        for item in sorted(self.data_path.iterdir()):
            if item.is_dir() and not item.name.startswith("."):
                # Treat as a Zarr event store
                try:
                    loader = TorNetLoader(item)
                    yield from loader.iterate_events()
                except Exception:
                    continue
            elif item.suffix in (".zarr", ".h5", ".hdf5", ".nc"):
                try:
                    loader = TorNetLoader(item)
                    yield from loader.iterate_events()
                except Exception:
                    continue

    def _stratified_split(
        self,
        items: list,
        train_frac: float,
        val_frac: float,
        rng: np.random.RandomState,
    ) -> tuple[list, list, list]:
        """Split items into train/val/test while maintaining order distribution."""
        indices = rng.permutation(len(items))
        n_train = max(1, int(len(items) * train_frac))
        n_val = max(1, int(len(items) * val_frac))

        train = [items[i] for i in indices[:n_train]]
        val = [items[i] for i in indices[n_train : n_train + n_val]]
        test = [items[i] for i in indices[n_train + n_val :]]

        return train, val, test


def load_tornet(
    data_path: str | Path,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    seed: int = 42,
    stratified: bool = True,
    fields: list[RadarField] | None = None,
) -> TorNetSplit:
    """Convenience function to load and split the TorNet dataset.

    Args:
        data_path: Path to TorNet dataset.
        train_frac: Training fraction.
        val_frac: Validation fraction.
        seed: Random seed.
        stratified: Stratified split by tornadic/non-tornadic.
        fields: Radar fields to load.

    Returns:
        TorNetSplit with train/val/test sets.
    """
    loader = TorNetLoader(data_path, fields=fields)
    return loader.load_split(
        train_frac=train_frac,
        val_frac=val_frac,
        seed=seed,
        stratified=stratified,
    )
