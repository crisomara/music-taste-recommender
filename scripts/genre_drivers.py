"""Which audio features separate genres? The notebook 02 comparison, redone on one scale.

Notebook 02 ranks features by the variance of the per-genre means in raw units, so tempo
(beats per minute) and loudness (decibels) come out far ahead of the features measured on
a 0 to 1 scale. That ranking compares units, not how well a feature tells genres apart.

This script ranks each feature by eta squared: the share of the feature's variance that
lies between genres (between-genre sum of squares divided by total sum of squares). It is
unit-free, so all twelve features can be compared. It also writes the raw variance of the
genre means, which should match notebook 02's printed output, and that variance divided
by the feature's own variance.

Writes reports/figures/05_genre_drivers.csv and reports/figures/05_genre_drivers.png.
Run from the repo root: python scripts/genre_drivers.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from src.data_loading import AUDIO_FEATURES, load_spotify_tracks

FIGURES = ROOT / "reports" / "figures"
# Both fills are at least 3:1 against the white background (3.04:1 and 3.07:1). They are close
# to each other, so colour is not what carries the ranking: every bar is labelled with its value.
HIGHLIGHT, MUTED = "#1BAA4D", "#939393"
N_HIGHLIGHT = 6  # the leading group, all between 44% and 51% on the committed CSV


def genre_drivers(tracks: pd.DataFrame) -> pd.DataFrame:
    """Eta squared per audio feature (share of its variance between genres), highest first,
    plus the raw-unit variance of the genre means that notebook 02 ranked by."""
    features = tracks[AUDIO_FEATURES]
    by_genre = features.groupby(tracks["track_genre"])
    means = by_genre.mean()
    sizes = by_genre.size()
    grand_mean = features.mean()
    ss_between = ((means - grand_mean) ** 2).mul(sizes, axis=0).sum()
    ss_total = ((features - grand_mean) ** 2).sum()
    table = pd.DataFrame(
        {
            "eta_squared": ss_between / ss_total,
            "variance_of_genre_means_raw_units": means.var(),
            "variance_of_genre_means_over_feature_variance": means.var() / features.var(),
        }
    ).sort_values("eta_squared", ascending=False)
    table.insert(0, "rank", range(1, len(table) + 1))
    table.index.name = "feature"
    return table


def bar_label(value: float) -> str:
    """Whole percent, or one decimal below 1% so key does not read as 1%."""
    return f"{value:.1%}" if value < 0.01 else f"{value:.0%}"


def draw(table: pd.DataFrame, path: Path) -> None:
    """Horizontal bar chart of eta squared, every bar labelled with its value."""
    order = table.sort_values("eta_squared")
    top = set(table.index[:N_HIGHLIGHT])
    colors = [HIGHLIGHT if f in top else MUTED for f in order.index]

    fig, ax = plt.subplots(figsize=(8.8, 5.8), dpi=150)
    ax.barh(order.index, order["eta_squared"], color=colors, height=0.8)
    for feature, value in order["eta_squared"].items():
        ax.text(value + 0.008, feature, bar_label(value), va="center", fontsize=10, color="#333333")
    ax.set_xlim(0, max(0.6, order["eta_squared"].max() * 1.15))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Share of the trait's variation that lies between genres")
    ax.set_title("What actually separates one genre from another?", fontsize=15, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=11)
    tempo_rank = int(table.loc["tempo", "rank"])
    fig.text(
        0.5,
        0.01,
        f"All twelve traits on one scale. Tempo ranks {tempo_rank} of {len(table)}.",
        ha="center",
        fontsize=10,
        style="italic",
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    tracks = load_spotify_tracks()
    table = genre_drivers(tracks)
    print(f"{len(tracks):,} tracks, {tracks['track_genre'].nunique()} genres")
    print(table.to_string(float_format="{:.6f}".format))
    FIGURES.mkdir(parents=True, exist_ok=True)
    table.round(6).to_csv(FIGURES / "05_genre_drivers.csv")
    draw(table, FIGURES / "05_genre_drivers.png")
    print("wrote reports/figures/05_genre_drivers.csv and 05_genre_drivers.png")


if __name__ == "__main__":
    main()
