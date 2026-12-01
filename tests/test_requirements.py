"""Every dependency is pinned, and the API image gets the same versions as everything else.

The API unpickles a model written by implicit, numpy and scipy, so a version picked by pip on
deploy day could fail to load it or change its scores with no code change.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PINNED = re.compile(r"^(?P<name>[A-Za-z0-9_.-]+)(\[[A-Za-z0-9_,.-]+\])?==(?P<version>[A-Za-z0-9_.+!-]+)$")


def read_pins(filename: str) -> dict[str, str]:
    pins = {}
    for raw in (ROOT / filename).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        match = PINNED.match(line)
        assert match, f"{filename}: '{line}' is not pinned to one version with =="
        name = re.sub(r"[-_.]+", "-", match["name"]).lower()
        assert name not in pins, f"{filename}: {name} is listed twice"
        pins[name] = match["version"]
    return pins


@pytest.mark.parametrize("filename", ["requirements.txt", "requirements-api.txt", "requirements-dev.txt"])
def test_every_dependency_is_pinned(filename):
    assert read_pins(filename)


def test_api_pins_match_the_full_set():
    everything = read_pins("requirements.txt")
    api = read_pins("requirements-api.txt")
    assert {name: everything.get(name) for name in api} == api


def test_the_model_libraries_are_pinned_for_the_api():
    assert {"implicit", "numpy", "scipy", "pandas", "scikit-learn"} <= set(read_pins("requirements-api.txt"))


def test_the_api_image_installs_only_the_api_set():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "pip install --no-cache-dir -r requirements-api.txt" in dockerfile
    assert "-r requirements.txt" not in dockerfile
    assert "COPY requirements.txt" not in dockerfile
