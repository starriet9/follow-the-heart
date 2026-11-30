"""Fixtures of the post hoc vision-tower cross-validation tests (helpers: vtcv_posthoc_helpers)."""
import os
import shutil
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vtcv_posthoc_helpers import apply_patch, freeze_tree  # noqa: E402


@pytest.fixture(scope="session")
def patched(tmp_path_factory):
    """A freeze tree with pod.patch applied (session-wide; read-only for the tests)."""
    if not shutil.which("git"):
        pytest.skip("git is needed to apply the patch")
    t = str(tmp_path_factory.mktemp("patched") / "tree")
    freeze_tree(t)
    r = apply_patch(t)
    assert r.returncode == 0, r.stderr
    return t
