# Music Taste Recommender

[![CI](https://github.com/crisomara/music-taste-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/crisomara/music-taste-recommender/actions/workflows/ci.yml) [![Security](https://github.com/crisomara/music-taste-recommender/actions/workflows/security.yml/badge.svg)](https://github.com/crisomara/music-taste-recommender/actions/workflows/security.yml)

A hybrid (content-based + collaborative filtering) music recommender, evaluated against
13.4 million real listening events — built as a case study in recommender
systems and honest data storytelling.

**The question:** can audio features alone tell you what a listener wants, or do you
need to know what people actually did?

📊 **[Read the presentation](reports/presentation.html)** — plain-language walkthrough with charts, built for a non-technical audience
📄 **[Read the technical case study](reports/case_study.md)** — full methodology, every number sourced to a notebook cell
🚀 **[Try the live demo](https://music-taste-recommender-lryc4l3hnfqbmjwfqhmnne.streamlit.app/)** — pick a mood, type a song or artist, see real audio-feature-similar tracks across 1.1M+ songs

![Demo app screenshot: dark mode UI showing a mood/artist filter, a song search, and a list of similar tracks with match percentages and explanations](reports/figures/app_preview.png)

## Architecture

```mermaid
flowchart LR
    subgraph offline["Offline pipeline (notebooks/)"]
        A[Spotify Tracks CSV] --> C[src/content_based.py]
        B[LastFM-1K plays] --> D[src/collaborative.py]
        C --> E[Hybrid cascade\nsrc/hybrid.py]
        D --> E
        D --> F[(als_model.pkl\n+ joined_train.parquet)]
    end

    subgraph largecat["Demo-only catalog (scripts/build_large_catalog.py)"]
        K1[Kaggle: 1.2M tracks] --> K2[Dedup + mood clustering]
        K2 --> K3[(large_catalog.parquet)]
    end

    subgraph artifacts["Hugging Face Hub — music-taste-recommender-artifacts"]
        F --> G[als_model.pkl\njoined_train.parquet]
        K3 --> G2[large_catalog.parquet]
    end

    subgraph serving["Serving layer"]
        G --> H[FastAPI\napi/main.py]
        G2 --> I[Streamlit demo\napp/streamlit_app.py]
    end

    H --> J[/GET recommend, similar/]
    I --> Kd[Mood -> Artist -> Song search\n+ match explanations]
```

The offline pipeline (training, evaluation, the full case study) is what `notebooks/`
does, and is what the FastAPI service (`api/`) serves — both stay on the original
114k-track dataset. The Streamlit demo (`app/`) is intentionally separate: it uses its
own much larger 1.1M-track catalog (see the Data section below), reusing the *code
patterns* from `src/` (StandardScaler + cosine similarity, artifact-download fallback)
without sharing the underlying data. Both trained/built artifacts live on Hugging Face
Hub rather than in git — the ALS model is 222MB and the large catalog is 73MB, both
over or close to GitHub's practical file-size limits — and each consuming module
downloads and caches what it needs on first run if not already present locally.

## Results

Both approaches were built in full and evaluated with a temporal per-user split (train
on each listener's earlier plays, test on their most recent ones) against 792 held-out
users and the full 657,551-item catalog:

| Method | Precision@10 | Recall@10 | Catalog coverage | Diversity |
|---|---|---|---|---|
| Popularity baseline | **0.0965** | 0.0011 | ~0% | 1.01 |
| Content-based only | 0.0023 | ~0.0000 | 0.93% | 0.08 |
| Collaborative (ALS) | 0.0880 | **0.0013** | 0.52% | 0.61 |
| Hybrid | 0.0880 | **0.0013** | 0.52% | 0.61 |

Two columns need care. The coverage column cannot place the content-based row against
the others, because that row recommends from a different catalog; popularity and ALS
both recommend from the same 657,551 items, so their coverage figures can be compared.
The diversity column cannot rank any of the rows, because it counts only tracks with
audio features. The case study explains both.

**Headline findings:**
- **Popularity versus ALS is not settled by this run.** Popularity has the higher
  precision@10 (0.0965 against 0.0880). ALS has the higher recall@10 (0.00126 against
  0.00106, 19% higher in relative terms), but the absolute gap is 0.0002 with no
  confidence interval. The two were also scored under different rules: ALS never
  recommends a track the listener already played, the popularity list can, and the
  held-out plays include repeat listens. A rerun under one rule, with intervals, is the
  next step. What the run does show is breadth: ALS recommended 0.52% of the catalog
  across 792 listeners, while popularity gave everyone the same 10 tracks.
- Matching songs to a listener's history only works for **1.29% of unique tracks**
  played, because the two source datasets barely overlap. That's reported as a real
  data-integration finding, not hidden — see the case study for how it was verified.
- No single audio feature dominates genre separation. With every feature on the same
  scale, six of them (acousticness, speechiness, energy, loudness, instrumentalness and
  danceability) each have 44 to 51% of their variation between genres, while tempo ranks
  9th of 12 at 10%. An earlier version of this README said tempo and loudness dominated;
  that came from comparing raw units (beats per minute and decibels against 0 to 1
  scores). See "The taste map" in the case study and `scripts/genre_drivers.py`.
- The hybrid matches pure collaborative filtering on precision, recall and coverage on
  this evaluation slice. Its content-based fallback, meant for listeners with little
  history, changed very few lists here (the hybrid's diversity differs from ALS only in
  the fourth decimal), so this test cannot show what the fallback is worth.

## Business relevance

Precision@10 and recall@10 are useful for comparing methods, but they aren't the metric
a music product actually cares about. The tradeoff a product team would want measured is
between showing everyone the same hits and helping each listener find more of what they
would like. This run shows the breadth side clearly: ALS spreads its recommendations
over 0.52% of the catalog, against the same 10 tracks for everyone from the popularity
baseline. It does not yet show that ALS finds more of what listeners go on to play,
because the recall gap is small, has no interval, and comes from two methods scored
under different rules. The cold-start gap is similar: the hybrid's fallback changed very
few lists on this evaluation slice, which is the reason a real product would need a
cold-start evaluation before relying on it for new users.

## Scalability considerations

This is a portfolio-scale demo (1K users, 740K catalog items), not a production system,
but the design choices below are the ones that would actually matter at scale:

- **Collaborative recommendations are O(1) per request** — ALS lookup is a single matrix
  row fetch, not a search. This scales to millions of users without a redesign.
- **Content-based similarity is precomputed at startup**, not per-request — the
  standardized feature matrix and cosine-similarity lookup are held in memory once. At a
  much larger catalog (tens of millions of tracks) brute-force cosine similarity stops
  being viable; the natural next step is an approximate nearest-neighbor index (e.g.
  FAISS or ScaNN) traded against a small accuracy loss for sublinear lookup time.
- **The FastAPI service is stateless** after startup load, so it scales horizontally —
  multiple replicas behind a load balancer, no shared mutable state between requests.
- **Caching** would be the first real optimization at scale: popular users'/tracks'
  recommendations are natural candidates for a TTL cache (e.g. Redis) rather than
  recomputing on every request.

## Monitoring (stated plan, not built)

A production version of this service would track: **request latency** (p50/p95 per
endpoint), **recommendation engagement** as an outcome proxy (click-through on
recommended tracks, since precision@10 against historical data doesn't tell you whether
new recommendations actually land), and **popularity-distribution drift** — if the
catalog's engagement patterns shift meaningfully from what the model was trained on,
that's a signal the ALS model needs retraining, not just a data quality issue. None of
this is built out here — a demo doesn't have production traffic to monitor — but it's
what "done" would actually mean beyond this repo.

## Data

- **Spotify Tracks Dataset** (114k tracks, audio features + genre + popularity) — item
  metadata for the content-based layer. `data/raw/spotify_tracks/dataset.csv`
- **LastFM-1K** (13.4M track-level listening events, ~1K users, timestamped) — implicit
  feedback for the collaborative filtering layer. Downloaded via HuggingFace
  (`matthewfranglen/lastfm-1k`), not committed (see `.gitignore`) — regenerated by
  running `notebooks/01_data_audit.ipynb`. Notebook 03 and the MLflow script read a
  local copy, `data/raw/interactions/lastfm_1k_train.parquet`, which no notebook or
  script writes yet.
- Spotify's Million Playlist Dataset was the original plan for the collaborative layer
  but is no longer publicly downloadable (Spotify pulled it from AIcrowd; access now
  requires contacting Spotify Research directly) — LastFM-1K substituted instead, same
  track-level granularity.
- **Demo-only catalog** (1.12M tracks, `rodolfofigueroa/spotify-12m-songs` on Kaggle) —
  used *only* by `app/streamlit_app.py`, not by the notebooks, the case study, or the
  FastAPI service, all of which stay on the 114k-track dataset above (that's what the
  published results are based on). The live demo's original 114k catalog felt too
  narrow for a general-purpose search, and Spotify's own `/audio-features` API endpoint
  was deprecated for new apps in Nov 2024 — there's no legitimate way to fetch audio
  features for an arbitrary real song on demand anymore — so the fix is a much bigger
  static catalog instead of a live one. This dataset has no genre labels, so tracks are
  grouped by their own standardized audio features (`StandardScaler` + `KMeans`, k=9)
  into mood/style clusters instead, auto-labeled from each cluster's distinguishing
  traits (e.g. "Energetic & Loud," "Acoustic & Mellow") — see
  `scripts/build_large_catalog.py`. Built once locally and hosted on Hugging Face Hub
  (`large_catalog.parquet`, alongside the ALS model) rather than requiring Kaggle
  credentials at deploy time.

## Structure
```
notebooks/
  01_data_audit.ipynb       # join coverage, data quality findings
  02_content_based.ipynb    # similarity model + taste map
  03_collaborative.ipynb    # ALS model + evaluation
  04_hybrid_and_eval.ipynb  # combination + baseline comparison table
src/                        # shared loading/eval/serving code, imported by notebooks, api/, and app/
api/                        # FastAPI serving layer
  main.py
  schemas.py
app/
  streamlit_app.py          # interactive demo (Streamlit Community Cloud)
.streamlit/
  config.toml                # demo app theme (matches reports/presentation.html)
scripts/
  train_als_with_mlflow.py  # MLflow-tracked rerun of notebook 03's training
  build_large_catalog.py    # builds the demo app's 1.1M-track catalog (run once, uploaded to HF Hub)
  genre_drivers.py          # genre-separation table and chart (figure 05) from the committed CSV
reports/
  presentation.html         # business-facing walkthrough with charts
  case_study.md             # full technical writeup
  figures/                  # charts and result files from the notebooks and scripts/, except 06, 07 and the app_preview.png screenshot (no generating code)
Dockerfile                  # containerizes api/
```

## Setup
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Run the notebooks in order (`01` through `04`); each depends on outputs from the ones
before it. One step is still missing: notebook 03 reads `lastfm_1k_train.parquet`, which
no notebook or script writes yet (notebook 01 does not), so notebooks 03 and 04 cannot
be rerun from a fresh clone as things stand. See `reports/case_study.md` for the full
writeup and `reports/presentation.html` for the plain-language version.

## Running the API

```
uvicorn api.main:app --reload
```

Then open `http://localhost:8000/docs` for interactive OpenAPI docs. The count parameters
(`k` on `/recommend` and `/similar`, `n` on `/users/sample` and `/tracks/sample`) accept 1
to 100; any other value gets a 422 with the reason. On first request,
`src/artifacts.py` downloads the trained model from Hugging Face Hub if it isn't already
present locally (from having run the notebooks) — no manual setup needed either way.

## Running the demo app

```
streamlit run app/streamlit_app.py
```

Flow: pick a **mood/style** (auto-generated from the catalog's own audio-feature
clusters — see Data below), narrow to an **artist** (stays selected while you search
songs), then type a **song** — live suggestions appear as you type, or just type
freely and press **Find similar tracks**. Each result shows which audio features
actually drove the match (e.g. "Matched on Tempo & Energy"), not just a similarity
score. First load downloads the 73MB catalog from Hugging Face Hub if it isn't already
cached locally — no Kaggle account needed to *run* the app, only to *rebuild* the
catalog from scratch (see below).

To rebuild `large_catalog.parquet` from the raw Kaggle dataset (not required to run the
app — only if regenerating the artifact itself):
```
python scripts/build_large_catalog.py
```
Needs a Kaggle API token (`KAGGLE_TOKEN` in `.env`, see `.env` for the expected format)
and a Hugging Face write token (`HF_TOKEN`) to re-upload the result.

## Running with Docker

```
docker build -t music-recommender-api .
docker run -p 8000:8000 music-recommender-api
```

## Experiment tracking

```
python scripts/train_als_with_mlflow.py
mlflow ui
```

Reruns the exact training + evaluation from notebook 03, logged as a real MLflow run
(params, precision@10/recall@10, the fitted model as an artifact) — requires the raw
`lastfm_1k_train.parquet` locally, since it's reproducing training, not serving. No
notebook or script in the repo writes that file yet (notebook 01 does not), so for now
it has to be produced by hand.

## Deployment

The FastAPI service is verified locally and via Docker (see above); it isn't hosted
24/7, since the Streamlit demo is the recruiter-facing artifact that needs to actually
be live. The Streamlit app is deployed for free on
[Streamlit Community Cloud](https://streamlit.io/cloud) at
**[music-taste-recommender-lryc4l3hnfqbmjwfqhmnne.streamlit.app](https://music-taste-recommender-lryc4l3hnfqbmjwfqhmnne.streamlit.app/)**,
connected directly to this GitHub repo (`app/streamlit_app.py` as the entry point).
The live demo is intentionally scoped to one thing — pick a mood, then a song or
artist, and see audio-feature-similar tracks across a 1.1M-track catalog — rather than
exposing both recommenders; the full hybrid recommender (collaborative + content-based)
is still available by running the FastAPI service locally (see above) or the notebooks.

## CI

- **CI** (`.github/workflows/ci.yml`, every push and pull request): ruff lint (config in `pyproject.toml`, notebooks included); pytest unit tests with coverage (`tests/`: name normalization, temporal split, metrics, content-based, ALS and hybrid cascade on synthetic data, FastAPI endpoints, loading the committed Spotify CSV, and nbformat validation of the notebooks, which are not executed because they download LastFM-1K); offline link check of the README, case study and presentation; and a Docker build (not pushed) that imports the API inside the image.
- **Security** (`.github/workflows/security.yml`, also weekly): gitleaks, pip-audit on `requirements.txt`, CodeQL (Python), dependency review on pull requests, and actionlint.
- **Dependabot**: weekly updates for pip, the Docker base image and GitHub Actions.

Run the checks locally with `pip install -r requirements.txt -r requirements-dev.txt`, then `ruff check .` and `pytest`. No test downloads the Hugging Face artifacts.

## License

MIT — see [LICENSE](LICENSE).
