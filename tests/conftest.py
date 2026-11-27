"""Test-wide isolation: temporary files (TMPDIR and Python's tempfile) stay inside each test's own
temp folder; `pipeline_tree` gives a temporary copy of the code tree for tests that run pipeline
scripts (lib.sh creates run/ under the tree it belongs to)."""
import tempfile

import pytest

from helpers import make_pipeline_tree


@pytest.fixture(autouse=True)
def _isolate_tmp(tmp_path_factory, monkeypatch):
    base = tmp_path_factory.mktemp("tmp_guard")
    monkeypatch.setenv("TMPDIR", str(base))
    monkeypatch.setattr(tempfile, "tempdir", str(base))
    yield base


@pytest.fixture
def pipeline_tree(tmp_path):
    return make_pipeline_tree(tmp_path)
