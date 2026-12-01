"""FastAPI serving layer for the hybrid music recommender.

Loads the artifacts already trained in notebooks/ (see README) and reuses the same
src/ classes the notebooks use — no modeling logic is duplicated here.
"""

from __future__ import annotations

import pickle
import random
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request

from api.schemas import (
    HealthResponse,
    Recommendation,
    RecommendResponse,
    SampleTrack,
    SampleUser,
    SimilarResponse,
    SimilarTrack,
)
from src.artifacts import ensure_artifacts
from src.collaborative import ALSRecommender
from src.content_based import ContentBasedRecommender
from src.data_loading import load_spotify_tracks
from src.hybrid import HybridRecommender

# Upper bound on k and n for every route. Out-of-range values get a 422 from FastAPI
# instead of reaching the recommenders (k=0 used to give a 500, k=100000 returned
# 100,000 padded items).
MAX_RESULTS = 100
ResultCount = Annotated[int, Query(ge=1, le=MAX_RESULTS)]


@dataclass(frozen=True)
class ServingState:
    """Everything the routes read, built once at startup."""

    als: ALSRecommender
    cbr: ContentBasedRecommender
    tracks: pd.DataFrame
    track_lookup: pd.DataFrame  # indexed by track_id: track_name, artists
    names_by_join_key: dict[str, tuple[str, str]]  # join_key -> (track_name, artists), catalog tracks only
    hybrid: HybridRecommender
    last_track_per_user: dict[str, str]  # user_id -> track_id of this catalog


def last_seed_per_user(joined: pd.DataFrame, tracks: pd.DataFrame) -> dict[str, str]:
    """Each user's most recent play that has audio features, as a track_id of `tracks`.

    joined_train.parquet stores the track_id that load_spotify_tracks kept when it was built.
    Which of two equally popular duplicates is kept depends on an unstable sort, so this host
    can keep the other id, which the content-based index would not know. join_key is unique in
    `tracks`, so the seed is looked up by key; the stored id is used only when the key is no
    longer in the catalog (a key built before a normalize.py change) and the id still is."""
    last = joined.sort_values("timestamp", kind="stable").drop_duplicates("user_id", keep="last")
    track_id_by_key = dict(zip(tracks["join_key"], tracks["track_id"]))
    known_ids = set(tracks["track_id"])
    seeds = {}
    for user, key, stored_id in zip(last["user_id"], last["join_key"], last["track_id"]):
        seed = track_id_by_key.get(key, stored_id)
        if seed in known_ids:
            seeds[user] = seed
    return seeds


def build_state(als: ALSRecommender, tracks: pd.DataFrame, last_track_per_user: dict[str, str]) -> ServingState:
    """Wraps a fitted ALS model and the Spotify catalog into the state the routes use."""
    cbr = ContentBasedRecommender(tracks)
    return ServingState(
        als=als,
        cbr=cbr,
        tracks=tracks,
        track_lookup=tracks.set_index("track_id")[["track_name", "artists"]],
        names_by_join_key=dict(zip(tracks["join_key"], zip(tracks["track_name"], tracks["artists"]))),
        hybrid=HybridRecommender(
            als, cbr, dict(zip(tracks["track_id"], tracks["join_key"])), min_interactions_for_cf=5
        ),
        last_track_per_user=last_track_per_user,
    )


def load_artifacts() -> ServingState:
    """Loads the ALS model and the training plays from Hugging Face Hub (pinned revision)
    and the Spotify catalog from the repo."""
    interactions_dir = ensure_artifacts()
    with open(interactions_dir / "als_model.pkl", "rb") as f:
        als = pickle.load(f)
    tracks = load_spotify_tracks()
    joined = pd.read_parquet(
        interactions_dir / "joined_train.parquet", columns=["user_id", "timestamp", "join_key", "track_id"]
    )
    return build_state(als, tracks, last_seed_per_user(joined, tracks))


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.serving = load_artifacts()
    yield


app = FastAPI(
    title="Music Taste Recommender API",
    description="Hybrid (content-based + collaborative) music recommendation service.",
    version="1.0.0",
    lifespan=lifespan,
)


def get_state(request: Request) -> ServingState:
    """The loaded artifacts; a 503 until startup has finished loading them."""
    state = getattr(request.app.state, "serving", None)
    if state is None:
        raise HTTPException(503, "Artifacts not loaded yet")
    return state


State = Annotated[ServingState, Depends(get_state)]


def recommendation_for(join_key: str, names_by_join_key: dict[str, tuple[str, str]]) -> Recommendation:
    """Real names when the track is in the Spotify catalog, otherwise null names. The normalized
    halves of the key are always returned, as they are, so they cannot pass for real names."""
    normalized_artist, _, normalized_track = join_key.partition("|||")
    track_name, artist = names_by_join_key.get(join_key, (None, None))
    return Recommendation(
        join_key=join_key,
        track_name=track_name,
        artist=artist,
        normalized_track=normalized_track,
        normalized_artist=normalized_artist,
    )


@app.get("/health", response_model=HealthResponse)
def health(state: State) -> HealthResponse:
    """Status and model size. 503 while the artifacts are still loading."""
    return HealthResponse(status="ok", known_users=len(state.als.user_to_idx), known_tracks=len(state.tracks))


@app.get("/users/sample", response_model=list[SampleUser])
def sample_users(state: State, n: ResultCount = 20) -> list[SampleUser]:
    """Returns real user IDs the ALS model was trained on — use one of these to call
    /recommend/{user_id}, since the model has no signal for unknown users."""
    users = list(state.als.user_to_idx.keys())
    picked = random.sample(users, min(n, len(users)))
    return [SampleUser(user_id=u) for u in picked]


@app.get("/tracks/sample", response_model=list[SampleTrack])
def sample_tracks(state: State, n: ResultCount = 20) -> list[SampleTrack]:
    """Returns real Spotify track IDs with names — use one to call /similar/{track_id}."""
    sample = state.tracks.sample(min(n, len(state.tracks)))
    return [
        SampleTrack(track_id=row.track_id, track_name=row.track_name, artist=row.artists) for row in sample.itertuples()
    ]


@app.get("/recommend/{user_id}", response_model=RecommendResponse)
def recommend(user_id: str, state: State, k: ResultCount = 10) -> RecommendResponse:
    """Up to k tracks for a known user that they have not played: collaborative filtering,
    padded or replaced by tracks that sound like their latest play when their history is
    thin. Names are real only for tracks in the Spotify catalog (see the schema). 404 for a
    user the model was not trained on (see /users/sample)."""
    if user_id not in state.als.user_to_idx:
        raise HTTPException(404, f"Unknown user_id '{user_id}'. See /users/sample.")
    seed_track_id = state.last_track_per_user.get(user_id)
    join_keys = state.hybrid.recommend_for_user(user_id, seed_track_id, k=k)
    return RecommendResponse(
        user_id=user_id,
        seed_track_id=seed_track_id,
        recommendations=[recommendation_for(jk, state.names_by_join_key) for jk in join_keys],
    )


@app.get("/similar/{track_id}", response_model=SimilarResponse)
def similar(track_id: str, state: State, k: ResultCount = 10) -> SimilarResponse:
    """The k catalog tracks whose audio features are closest to the given track's, most
    similar first. 404 for a track_id that is not in the catalog (see /tracks/sample)."""
    track_lookup = state.track_lookup
    if track_id not in track_lookup.index:
        raise HTTPException(404, f"Unknown track_id '{track_id}'. See /tracks/sample.")
    seed_row = track_lookup.loc[track_id]
    similar_tracks = []
    for tid, sim in state.cbr.similar_to(track_id, k=k):
        row = track_lookup.loc[tid]
        similar_tracks.append(
            SimilarTrack(track_id=tid, track_name=row.track_name, artist=row.artists, similarity=round(sim, 4))
        )
    return SimilarResponse(
        seed_track_id=track_id,
        seed_track_name=seed_row.track_name,
        seed_artist=seed_row.artists,
        similar=similar_tracks,
    )
