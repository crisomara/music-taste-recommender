"""Fetches the trained model artifacts from Hugging Face Hub, pinned to one commit.

Every call resolves the files through hf_hub_download at HF_REVISION. When that revision is
already in the local Hugging Face cache, the cached files are returned without downloading
them again, and when HF_REVISION changes the new files are fetched. A copy left on disk by an earlier deploy is therefore
never served by mistake (Streamlit Community Cloud keeps files outside git across
redeploys), and since the Hub client writes each download under a temporary name and
renames it when complete, an interrupted download is never mistaken for a finished one.
The files are not committed to git (see README's Architecture section).
"""

from __future__ import annotations

from pathlib import Path

HF_REPO_ID = "ChrisOmara/music-taste-recommender-artifacts"
# Commit of HF_REPO_ID to download from. Pinned so that a later upload to the Hub repo
# cannot change what the API unpickles; to ship new artifacts, upload them and update this.
# The libraries that unpickle als_model.pkl (implicit, numpy, scipy) are pinned in
# requirements-api.txt; after changing this revision or those pins, check that the API
# still loads the model.
HF_REVISION = "ffba9aa18a956b35258f966ef2764a7f7d62259e"
ARTIFACT_FILES = ["als_model.pkl", "joined_train.parquet"]
LARGE_CATALOG_FILE = "large_catalog.parquet"


def ensure_artifacts(filenames: list[str] | None = None) -> Path:
    """Returns the local folder that holds the given files at HF_REVISION (default:
    als_model.pkl + joined_train.parquet), downloading any that are not cached yet.
    Pass filenames=[LARGE_CATALOG_FILE] for the demo app's larger catalog."""
    from huggingface_hub import hf_hub_download

    filenames = filenames if filenames is not None else ARTIFACT_FILES
    folders = {
        Path(hf_hub_download(repo_id=HF_REPO_ID, filename=name, repo_type="model", revision=HF_REVISION)).parent
        for name in filenames
    }
    if len(folders) != 1:
        raise RuntimeError(f"Expected {filenames} in one snapshot folder, got {sorted(map(str, folders))}")
    return folders.pop()
