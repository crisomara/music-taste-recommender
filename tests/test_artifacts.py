"""ensure_artifacts: no download when files exist, and a mocked Hub download otherwise."""

import re
import sys
import types

from src import artifacts


def test_existing_artifacts_are_not_downloaded(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "INTERACTIONS_DIR", tmp_path)
    for name in artifacts.ARTIFACT_FILES:
        (tmp_path / name).write_bytes(b"x")

    def fail(**_kwargs):
        raise AssertionError("should not download")

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=fail))
    assert artifacts.ensure_artifacts() == tmp_path


def test_missing_artifacts_are_fetched_from_hub(tmp_path, monkeypatch):
    target_dir = tmp_path / "interactions"
    cache = tmp_path / "hub-cache"
    cache.mkdir()
    monkeypatch.setattr(artifacts, "INTERACTIONS_DIR", target_dir)
    calls = []

    def fake_download(repo_id, filename, repo_type, revision=None):
        calls.append((repo_id, filename, repo_type, revision))
        path = cache / filename
        path.write_bytes(b"artifact")
        return str(path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=fake_download))
    out = artifacts.ensure_artifacts([artifacts.LARGE_CATALOG_FILE])
    assert out == target_dir
    assert calls == [(artifacts.HF_REPO_ID, artifacts.LARGE_CATALOG_FILE, "model", artifacts.HF_REVISION)]
    assert (target_dir / artifacts.LARGE_CATALOG_FILE).read_bytes() == b"artifact"


def test_downloads_are_pinned_to_one_hub_commit():
    # Without a revision the API would unpickle whatever was uploaded to the Hub repo last.
    assert re.fullmatch(r"[0-9a-f]{40}", artifacts.HF_REVISION)
