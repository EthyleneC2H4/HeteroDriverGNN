"""Keep the public, no-input checks separate from tests of the original matrices."""

import json
from pathlib import Path
import pytest


def pytest_collection_modifyitems(items):
    root = Path(__file__).resolve().parents[1]
    files = json.loads((root / "splits_v1/manifest.json").read_bytes())["hashes_hdf5"]
    if any((root / f.split("  ", 1)[1]).is_file() for f in files):
        return
    for test in items:
        if test.name in {
            "test_data_tamper",
            "test_cli_grid",
            "test_complete_reporting_and_recompute_from_predictions",
            "test_auto_analysis_after_stop_at_last_job",
            "test_release_launcher_without_gpu",
        }:
            test.add_marker(pytest.mark.skip(reason="requires the six processed HDF5 inputs"))
