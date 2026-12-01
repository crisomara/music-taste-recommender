"""Builds the large-catalog artifact for the Streamlit demo only.

Does NOT touch src/data_loading.py's load_spotify_tracks() or the 114k-track dataset
the notebooks/case study/API are built on — this is a separate, demo-only catalog.

Source: rodolfofigueroa/spotify-12m-songs on Kaggle (1.2M tracks, real audio features,
no genre column). Clusters tracks by their own standardized audio features into
mood/style groups as a substitute for genre, auto-labeled from each cluster's
distinguishing traits.

Usage:
    python scripts/build_large_catalog.py
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.normalize import join_key

FEATURES = [
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "time_signature",
]
N_CLUSTERS = 9

# Which side of the global mean each feature needs to land on, and the word used to
# describe that side, for the small set of features expressive enough to name a
# cluster after (key/mode/time_signature are categorical/structural, not moods).
DESCRIPTIVE_FEATURES = {
    "energy": ("Energetic", "Mellow"),
    "loudness": ("Loud", "Quiet"),
    "danceability": ("Danceable", "Free-Form"),
    "acousticness": ("Acoustic", "Electronic"),
    "valence": ("Upbeat", "Somber"),
    "tempo": ("Fast", "Slow"),
    "instrumentalness": ("Instrumental", "Vocal"),
}


def parse_artists(raw: str) -> tuple[str, str]:
    """The Kaggle dataset stores `artists` as a Python-list repr string, e.g.
    "['Rage Against The Machine']" or "['Loquillo', 'Nu Niles']" for a collaboration.

    Returns (display_string, primary_artist). display_string joins every credited
    artist (for showing on a track), primary_artist is just the first credited name
    (for the Artist filter/dropdown) — using the full joined string as the filter key
    made a solo artist and every collaboration they're credited on show up as separate,
    unrelated dropdown entries. Both are stripped of stray whitespace.
    """
    try:
        artists = ast.literal_eval(raw)
        if isinstance(artists, list) and artists:
            cleaned = [a.strip() for a in artists if isinstance(a, str) and a.strip()]
            if cleaned:
                return ", ".join(cleaned), cleaned[0]
    except (ValueError, SyntaxError):
        pass
    return "", ""


def label_cluster(centroid: pd.Series, global_mean: pd.Series, global_std: pd.Series, n_words: int = 2) -> str:
    """Labels a cluster from the n_words features whose centroid deviates most (in
    standard deviations) from the global mean, among the human-describable feature set."""
    z_scores = {feat: (centroid[feat] - global_mean[feat]) / global_std[feat] for feat in DESCRIPTIVE_FEATURES}
    ranked = sorted(z_scores.items(), key=lambda kv: -abs(kv[1]))
    words = []
    for feat, z in ranked[:n_words]:
        high_word, low_word = DESCRIPTIVE_FEATURES[feat]
        words.append(high_word if z > 0 else low_word)
    return " & ".join(words)


def unique_cluster_labels(df: pd.DataFrame, cluster_ids: pd.Series) -> dict[int, str]:
    """One label per cluster id, made unique when two clusters land on the same words."""
    global_mean = df[FEATURES].mean()
    global_std = df[FEATURES].std()
    centroids = {cid: df.loc[cluster_ids == cid, FEATURES].mean() for cid in sorted(cluster_ids.unique())}
    cluster_labels = {cid: label_cluster(centroid, global_mean, global_std) for cid, centroid in centroids.items()}

    # Disambiguate collisions (different clusters landing on the same word combo) by
    # adding one more distinguishing word at a time, up to every descriptive feature,
    # rather than escalating exactly once and leaving any remaining collision unresolved.
    for n_words in range(3, len(DESCRIPTIVE_FEATURES) + 1):
        label_counts: dict[str, int] = {}
        for label in cluster_labels.values():
            label_counts[label] = label_counts.get(label, 0) + 1
        collisions = [cid for cid, label in cluster_labels.items() if label_counts[label] > 1]
        if not collisions:
            break
        for cid in collisions:
            cluster_labels[cid] = label_cluster(centroids[cid], global_mean, global_std, n_words=n_words)
    else:
        # Exhausted every descriptive feature and still colliding (would require
        # near-identical centroids) — fall back to a numeric suffix so labels stay
        # unique rather than silently duplicated.
        label_counts = {}
        for cid, label in list(cluster_labels.items()):
            label_counts[label] = label_counts.get(label, 0) + 1
            if label_counts[label] > 1:
                cluster_labels[cid] = f"{label} ({label_counts[label]})"
    return cluster_labels


def download_source() -> Path:
    """Downloads the Kaggle dataset (needs KAGGLE_TOKEN) and returns the tracks CSV."""
    import kagglehub

    print("Downloading source dataset from Kaggle...")
    return Path(kagglehub.dataset_download("rodolfofigueroa/spotify-12m-songs")) / "tracks_features.csv"


def load_raw(csv_path: Path) -> pd.DataFrame:
    print("Loading raw CSV...")
    df = pd.read_csv(csv_path, usecols=["id", "name", "artists"] + FEATURES)
    return df.rename(columns={"id": "track_id", "name": "track_name"})


def clean_names(df: pd.DataFrame) -> pd.DataFrame:
    """Parses the artists column and drops rows without a usable title or artist.

    Missing titles are dropped before the column is turned into text: astype(str) turns a
    missing value into the string "nan" under pandas 2, which no later filter caught."""
    parsed = df["artists"].map(parse_artists)
    df = df.assign(artists=parsed.map(lambda p: p[0]), primary_artist=parsed.map(lambda p: p[1]))
    before = len(df)
    df = df.dropna(subset=["track_name"])
    df = df.assign(track_name=df["track_name"].astype(str).str.strip())
    df = df[(df["track_name"] != "") & (df["primary_artist"] != "") & (df["artists"] != "")]
    print(f"Dropped {before - len(df):,} rows with missing, empty or unparseable track or artist names.")
    return df


def dedup(df: pd.DataFrame) -> pd.DataFrame:
    print(f"{len(df):,} rows remaining. Deduplicating...")
    keys = [join_key(a, t) for a, t in zip(df["artists"], df["track_name"])]
    df = df.assign(join_key=keys).drop_duplicates("join_key").drop(columns=["join_key"]).reset_index(drop=True)
    print(f"{len(df):,} rows after dedup.")
    return df


def cluster(df: pd.DataFrame) -> pd.Series:
    """KMeans cluster id per track, from its standardized audio features."""
    print("Clustering by audio features...")
    scaled = StandardScaler().fit_transform(df[FEATURES])
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    return pd.Series(kmeans.fit_predict(scaled), index=df.index)


def save(df: pd.DataFrame) -> None:
    out_path = PROJECT_ROOT / "data" / "raw" / "interactions" / "large_catalog.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"Saved {len(df):,} rows to {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    df = dedup(clean_names(load_raw(download_source())))
    cluster_ids = cluster(df)
    df["mood"] = cluster_ids.map(unique_cluster_labels(df, cluster_ids))
    print("Cluster sizes and labels:")
    print(df["mood"].value_counts())
    save(df)


if __name__ == "__main__":
    main()
