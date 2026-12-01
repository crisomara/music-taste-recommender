"""ensure_artifacts always resolves the files at the pinned Hub commit (the Hub client is mocked)."""

import re
import sys
import types

import pytest

from src import artifacts


@pytest.fixture()
def fake_hub(tmp_path, monkeypatch):
    """A stand-in for huggingface_hub that keeps one snapshot folder per revision, like its cache."""
    calls = []

    def fake_download(repo_id, filename, repo_type, revision=None):
        calls.append((repo_id, filename, repo_type, revision))
        snapshot = tmp_path / "hub" / "snapshots" / str(revision)
        snapshot.mkdir(parents=True, exist_ok=True)
        path = snapshot / filename
        if not path.exists():
            path.write_bytes(f"{filename}@{revision}".encode())
        return str(path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=fake_download))
    return calls


def test_default_artifacts_come_from_the_pinned_revision(fake_hub, tmp_path):
    folder = artifacts.ensure_artifacts()
    assert folder == tmp_path / "hub" / "snapshots" / artifacts.HF_REVISION
    assert fake_hub == [(artifacts.HF_REPO_ID, f, "model", artifacts.HF_REVISION) for f in artifacts.ARTIFACT_FILES]
    for name in artifacts.ARTIFACT_FILES:
        assert (folder / name).read_bytes() == f"{name}@{artifacts.HF_REVISION}".encode()


def test_a_new_revision_is_fetched_even_when_an_older_copy_exists(fake_hub, monkeypatch):
    # Before: any file already in data/raw/interactions won, so bumping HF_REVISION never
    # refreshed a copy that an earlier deploy had left on disk.
    pinned, bumped = artifacts.HF_REVISION, "f" * 40
    old = artifacts.ensure_artifacts([artifacts.LARGE_CATALOG_FILE])
    monkeypatch.setattr(artifacts, "HF_REVISION", bumped)
    new = artifacts.ensure_artifacts([artifacts.LARGE_CATALOG_FILE])
    assert new != old
    assert (new / artifacts.LARGE_CATALOG_FILE).read_bytes() == f"{artifacts.LARGE_CATALOG_FILE}@{bumped}".encode()
    assert [call[3] for call in fake_hub] == [pinned, bumped]


def test_files_in_different_folders_are_refused(tmp_path, monkeypatch):
    def scattered(repo_id, filename, repo_type, revision=None):
        path = tmp_path / filename / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        return str(path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=scattered))
    with pytest.raises(RuntimeError, match="one snapshot folder"):
        artifacts.ensure_artifacts()


def test_downloads_are_pinned_to_one_hub_commit():
    # Without a revision the API would unpickle whatever was uploaded to the Hub repo last.
    assert re.fullmatch(r"[0-9a-f]{40}", artifacts.HF_REVISION)
