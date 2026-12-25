"""Every sub-package imports on its own in a fresh interpreter (guards against circular imports)."""
from __future__ import annotations

import pkgutil
import subprocess
import sys

import pytest

import bhaskera

_PACKAGES = sorted(f"bhaskera.{m.name}" for m in pkgutil.iter_modules(bhaskera.__path__)
                   if m.ispkg and m.name != "tests")


@pytest.mark.parametrize("module", _PACKAGES)
def test_package_imports_alone(module):
    r = subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
