"""
Copyright, the CVXPY authors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import sys
import tarfile
import zipfile
from email.parser import BytesHeaderParser
from pathlib import Path

from packaging.utils import canonicalize_name, parse_sdist_filename, parse_wheel_filename


def check(path: Path, name: str, version: str) -> None:
    if path.suffix == ".whl":
        dist, release, *_ = parse_wheel_filename(path.name)
        with zipfile.ZipFile(path) as wheel:
            member, = (p for p in wheel.namelist()
                       if p.count("/") == 1 and p.endswith(".dist-info/METADATA"))
            raw = wheel.read(member)
    else:
        dist, release = parse_sdist_filename(path.name)
        with tarfile.open(path) as sdist:
            raw = sdist.extractfile(f"{path.name.removesuffix('.tar.gz')}/PKG-INFO").read()

    metadata = BytesHeaderParser().parsebytes(raw)
    expected = (canonicalize_name(name), version)
    for source, actual in (
        ("filename", (dist, str(release))),
        ("metadata", (canonicalize_name(metadata["Name"]), metadata["Version"])),
    ):
        if actual != expected:
            raise ValueError(f"{path}: {source} has {actual}, expected {expected}")


if __name__ == "__main__":
    name, version, first, *rest = sys.argv[1:]
    for filename in (first, *rest):
        check(Path(filename), name, version)
