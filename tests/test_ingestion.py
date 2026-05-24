"""Tests for radar data ingestion (pipeline.ingestion)."""

import tempfile
from pathlib import Path

import pytest

from tornado_detection.pipeline.ingestion import read_nexrad_file


class TestIngestion:
    """Tests for radar ingestion module."""

    def test_module_has_read_nexrad_file(self):
        """Ingestion module exports read_nexrad_file."""
        import tornado_detection.pipeline.ingestion as ing
        assert hasattr(ing, "read_nexrad_file")

    def test_module_has_read_nexrad_directory(self):
        """Ingestion module exports read_nexrad_directory."""
        import tornado_detection.pipeline.ingestion as ing
        assert hasattr(ing, "read_nexrad_directory")

    def test_invalid_path_raises(self):
        """Reading a nonexistent file raises."""
        with pytest.raises((FileNotFoundError, ValueError, Exception)):
            read_nexrad_file("/nonexistent/file.nc")

    def test_invalid_content_raises(self, tmp_path: Path):
        """Reading a file with invalid content raises."""
        bad_file = tmp_path / "bad.nc"
        bad_file.write_bytes(b"not a valid radar file")
        with pytest.raises((ValueError, Exception)):
            read_nexrad_file(str(bad_file))
