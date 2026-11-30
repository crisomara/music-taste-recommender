# Can Audio Features Tell You What Someone Wants to Hear?

*A hybrid recommender case study: content-based similarity vs. collaborative filtering,
tested against real listening data.*

## The question

Netflix and Spotify's actual recommenders are built on collaborative filtering — "people
who listened to what you listened to also played this." That needs a record of what
people actually did. Audio-feature-based recommenders — "this sounds like that" — need
no listening history at all. Which one actually works, and does combining them help?

This project builds both, evaluates them against a real held-out test of listening
behavior, and reports what happened — including the parts that didn't go as expected.

## The data

- **Spotify Tracks Dataset**: 114,000 tracks (77,134 after deduplication), with audio
  features (danceability, energy, valence, tempo, acousticness, etc.), genre, and
  popularity. A curated, genre-queried sample — not an exhaustive catalog. The 77,134 is
  what the analysis below ran on. The name normalisation then turned non-Latin titles
  and artists into empty strings, which merged 3,583 distinct artist and title pairs into
  740 entries; the current loader keeps them apart and returns 80,051 tracks. The same
  bug acted on the LastFM side of the join: 32,352 of the 1,185,414 matched events below
  (2.7%, from 163 users) matched on a key with an empty artist or title, almost all of
  them falsely. 24,880 of those are on the key with both halves empty, which joined any
  non-Latin artist and title to one arbitrary Spotify track. The 8.87% and 1.29% coverage
  figures and the trained model include these matches until the join is rerun.
- **LastFM-1K**: 13.4 million real listening events from ~792 users, 2005–2013 (bulk of
  activity 2008–2009), covering 740,932 distinct tracks.

The two datasets share no common ID. Attaching audio features to listening events
required a name-based join (artist + track name, normalized). That join is lossy by
construction, and the loss turned out to be the first real finding.

### The join coverage number is low — and here's why

Only **8.87% of listening events** (1,185,414 of 13,365,803) and **1.29% of unique
tracks** (9,544 of 740,932) matched a Spotify Tracks Dataset entry.

Before treating that as a real finding, I ruled out a join bug: artist-only overlap
(ignoring track name) was **7.40%** — six times higher than the track-level match rate.
That gap confirms the low coverage isn't a broken match, it's a real data-integration
limitation: the Spotify Tracks Dataset is a curated ~114k-track sample, not an exhaustive
catalog, so even when an artist is present, the *specific* tracks a LastFM-1K user played
in 2008–2009 rarely happen to be among the tracks that dataset sampled for that artist.
Temporal mismatch (2008–2009 listening vs. a modern snapshot) compounds it further.

**Why this matters for everything downstream:** the content-based layer and the hybrid's
cold-start fallback can only ever operate on that matched ~1.3% of the catalog. That
constraint shows up directly in the results below.

## Two lenses, compared

Both approaches were evaluated with a temporal per-user split (train on each user's
earlier plays, hold out their most recent ones — a random split would leak future
listens into training) and standard precision@10 / recall@10, against a trivial
popularity baseline (recommend the same top-10 overall to everyone) as the floor.

| Method | Precision@10 | Recall@10 | Catalog coverage | Diversity |
|---|---|---|---|---|
| Popularity baseline | **0.0965** | 0.0011 | ~0% | 1.01 |
| Content-based only | 0.0023 | ~0.0000 | 0.93% | 0.08 |
| Collaborative (ALS) | 0.0880 | **0.0013** | 0.52% | 0.61 |
| Hybrid | 0.0880 | **0.0013** | 0.52% | 0.61 |

*(Full-catalog evaluation: 657,551 items, 792 held-out users, k=10.)*

**What the table shows on accuracy, and what it does not.** Popularity has the higher
precision@10 (0.0965 against 0.0880 for ALS). ALS has the higher recall@10, 0.00126
against 0.00106 (`figures/03_collaborative_results.json`). That is 19% higher in
relative terms, but the absolute gap is 0.0002, no confidence interval was computed, and
per-user scores were not saved, so an interval cannot be added without a rerun.

The two rows were also not scored under the same rule. ALS never recommends a track the
listener already played in the training window (`filter_already_liked_items=True` in
`src/collaborative.py`). The popularity baseline gives everyone the same 10 tracks,
played or not. The held-out sets hold every track in a listener's most recent 20% of
plays, repeat listens included (`src/splitting.py`). So popularity is credited when a
listener replays a hit it recommended, a credit ALS can never earn. How much this moves
either number was not measured, because the rerun needs the LastFM-1K log, which is not
committed.

So this run does not show that either method is better at finding what listeners played
next. A fair comparison needs one rule for both (drop each listener's training tracks
from the held-out set and from the popularity list, or let ALS recommend tracks already
played) and a bootstrap interval over the 792 listeners. What the table does show is
breadth: across the 792 listeners ALS recommended 0.52% of the 657,551-item catalog,
while the popularity baseline recommended the same 10 tracks to everyone.

**Two columns to read with care.** Catalog coverage counts the distinct recommended
items and divides by the 657,551 items in the training plays. The content-based row
recommends tracks from the Spotify catalog, and at most 9,544 of its 77,134 tracks appear
anywhere in the listening log (`figures/join_coverage.json`), so its 0.93% is not
coverage of the same catalog. Popularity and ALS both recommend from those 657,551 items,
so the coverage column can compare the two of them, but it cannot place the content-based
row against the others. Diversity uses only recommended tracks that have audio features,
a list with fewer than two such tracks scores 0 and is still averaged in
(`src/evaluation.py`, notebook 04), and the popularity figure is one list repeated for
every listener, so the diversity column cannot rank any of the rows.

**Content-based alone scored far lower than the others** (precision@10 of 0.0023). This
is not because listeners lacked a seed track: at least 781 of the 792 held-out listeners
have one. Notebook 04 prints 785, but that counts every listener with a matched play,
including any who were dropped from the test for having fewer than 5 plays (at most four:
notebook 03 loads 13,365,803 plays and keeps 13,365,799). A likely reason, not tested
here, is the catalog it recommends from. Its suggestions come from the 77,134-track
Spotify catalog, and at most 9,544 of those tracks appear anywhere in the listening log,
so most of what it suggests can never match a held-out play. The seed is also each listener's last matched play over their full
history, held-out window included (notebook 04), which can only help this row. The number
therefore says little about audio similarity as a method; it mostly reflects how little
the two datasets overlap.

## The hybrid — and the twist

The hybrid was designed to cascade: use collaborative filtering when a user has enough
history (≥5 interactions), fall back to content-based similarity otherwise.

**Result: the hybrid matches pure ALS on precision, recall and coverage, and differs only
in the fourth decimal of diversity** (0.6101 against 0.6100,
`figures/04_baseline_comparison.csv`). So the content-based fallback changed very few of
the 792 lists. That follows from how the test group was built. The temporal split keeps
only listeners with at least 5 plays (`src/splitting.py`), and the hybrid falls back to
content only when a listener has fewer than 5 distinct tracks in training or ALS returns
fewer than 10 tracks. The 792 listeners have 10,692,949 training plays between them, about
13,500 each on average (notebook 03 output), so almost none of them reach the fallback.
The fallback path itself is exercised by the unit tests on synthetic data
(`tests/test_models_and_api.py`), but this evaluation slice cannot show what it is worth.

**What this means:** to actually prove the hybrid earns its complexity, the right next
evaluation is a cold-start-specific slice (new/low-activity users deliberately included,
not filtered out) — see Limitations & Next Steps.

## The taste map

A UMAP projection of the standardized audio-feature space (15,000-track sample, top 12
genres) — see `figures/02_taste_map.png`. Genres form visually distinct regions,
confirming the audio features carry real discriminative signal, not noise.

**What drives that separation.** Going in, the hypothesis was that danceability, energy
and valence would dominate genre clustering. Notebook 02's first answer was that tempo
and loudness did, by a wide margin: ranked by the variance of the per-genre means, tempo
scored 77.24 and loudness 11.81, against 0.063 or less for every other feature. That
ranking compared units, not features. Tempo is in beats per minute and loudness in
decibels, while the other features run from 0 to 1, so their variances are on different
scales and cannot be ranked against each other.

`scripts/genre_drivers.py` redoes the comparison on one scale. For each feature it
computes eta squared, the share of the feature's variance that lies between genres, over
the 77,134 deduplicated tracks and 114 genres that notebook 02 used (values in
`figures/05_genre_drivers.csv`, chart in `figures/05_genre_drivers.png`, both from that
77,134-track run):

| Feature | Share of variance between genres |
|---|---|
| acousticness | 51% |
| speechiness | 49% |
| energy | 47% |
| loudness | 47% |
| instrumentalness | 46% |
| danceability | 44% |
| valence | 34% |
| liveness | 17% |
| tempo | 10% |
| time_signature | 7% |
| mode | 6% |
| key | 0.5% |

No single feature dominates. Six features sit close together at 44 to 51%, valence
follows at 34%, and tempo is 9th of 12. The hypothesis was partly right: energy and
danceability are in the leading group, but valence is a step behind, and acousticness,
speechiness and instrumentalness separate genres about as well as energy does. Dividing the
notebook's variance of genre means by each feature's own variance gives the same leading
six and the same place for tempo (9th). That version weights every genre equally rather
than by its number of tracks, which moves speechiness from 2nd to 6th.

**Popularity doesn't have a strong audio-feature signature either.** Correlation between
popularity and any single audio feature stayed under |0.2| across the board —
instrumentalness was the strongest single predictor, and it's negative (r = -0.198).
Loudness and danceability show the strongest positive correlation (~0.09–0.095), but
that's weak. Whatever makes a track popular, it isn't well captured by these audio
features alone — a legitimate limit on how far "this sounds like a hit" reasoning can go.

## Limitations & next steps

- **The popularity and ALS rows need a rerun under one scoring rule, with intervals**,
  before the recall gap can be read either way (see "Two lenses, compared"). The rerun
  needs the LastFM-1K log (its train split is a 365 MB file on Hugging Face) and a step
  that writes `lastfm_1k_train.parquet`, which nothing in the repo writes today.
- **Join coverage (1.29%)** is the binding constraint on the content-based and hybrid
  layers. A production version would need a real shared ID (ISRC, Spotify track ID
  natively in the interaction log) rather than name-based matching.
- **The hybrid's cold-start value is unproven by this evaluation**, precisely because the
  held-out population excludes the users it's meant to help. Next step: a
  cold-start-specific eval slice (include low-activity users, measure the hybrid against
  content-only and a "no personalization" baseline specifically for that group).
- **LastFM-1K is 2008–2009 data**; the Spotify catalog is a modern snapshot. Temporal
  mismatch is folded into the coverage number above but not isolated from the "curated
  sample" effect — a dataset with continuous listening history to the present would
  separate the two causes more cleanly.
- **ALS factors/regularization/iterations were not tuned** — a grid search over these
  (and over the min-interactions-for-CF threshold) is the natural next step before
  reading too much into the exact precision/recall gap.
