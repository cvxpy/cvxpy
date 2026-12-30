"""
Copyright, the CVXPY authors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_package_discovery_excludes_build_backend(tmp_path):
    """Package metadata includes CVXPY subpackages but excludes the build backend."""
    root = Path(__file__).resolve().parents[2]
    if not (root / "setup.py").is_file():
        pytest.skip("Package discovery requires a source checkout")
    pytest.importorskip("setuptools")

    shutil.copy(root / "setup.py", tmp_path / "setup.py")
    shutil.copytree(
        root / "setup", tmp_path / "setup", ignore=shutil.ignore_patterns("__pycache__")
    )
    for package in ("cvxpy", "cvxpy/atoms"):
        directory = tmp_path / package
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "__init__.py").touch()

    subprocess.run(
        [sys.executable, "setup.py", "egg_info"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    metadata = tmp_path / "cvxpy.egg-info"
    assert (metadata / "top_level.txt").read_text().splitlines() == ["cvxpy"]
    sources = (metadata / "SOURCES.txt").read_text().splitlines()
    assert "cvxpy/atoms/__init__.py" in {Path(source).as_posix() for source in sources}
