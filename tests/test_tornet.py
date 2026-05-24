"""Tests for TorNet loader (pipeline.tornet)."""

import pytest
from tornado_detection.pipeline.tornet import TorNetLoader


class TestTorNetLoader:
    """Tests for TorNetLoader class."""

    def test_tornet_module_has_loader(self):
        """TorNet module exports TorNetLoader."""
        import tornado_detection.pipeline.tornet as tornet
        assert hasattr(tornet, "TorNetLoader")

    def test_invalid_path_raises(self):
        """Instantiating TorNetLoader with nonexistent path raises."""
        with pytest.raises((FileNotFoundError, ValueError)):
            TorNetLoader("/nonexistent/tornet/path")

    def test_loader_interface(self):
        """TorNetLoader has expected interface methods."""
        assert hasattr(TorNetLoader, "__init__")
        assert hasattr(TorNetLoader, "load")
