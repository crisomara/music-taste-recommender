"""ALS, hybrid cascade and FastAPI endpoints on a tiny synthetic dataset.

The real ALS model and joined_train.parquet live on Hugging Face Hub; these tests never
download them. The API is exercised by overriding its state dependency with a small model
instead of running the lifespan startup.
"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import main as api_main
from src.collaborative import ALSRecommender
from src.content_based import ContentBasedRecommender
from src.data_loading import AUDIO_FEATURES
from src.hybrid import HybridRecommender
from src.normalize import join_key


@pytest.fixture(scope="module")
def tracks() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = 12
    df = pd.DataFrame(rng.random((n, len(AUDIO_FEATURES))), columns=AUDIO_FEATURES)
    df["track_id"] = [f"t{i}" for i in range(n)]
    df["track_name"] = [f"song {i}" for i in range(n)]
    df["artists"] = [f"artist {i}" for i in range(n)]
    df["join_key"] = [join_key(a, t) for a, t in zip(df["artists"], df["track_name"])]
    return df


@pytest.fixture(scope="module")
def als(tracks) -> ALSRecommender:
    rng = np.random.default_rng(2)
    keys = list(tracks["join_key"])
    rows = []
    for u in range(8):
        for item in rng.choice(keys, size=6, replace=False):
            rows.extend([(f"user{u}", item)] * int(rng.integers(1, 4)))
    # A user with too few distinct plays for the collaborative layer.
    rows.append(("sparse_user", keys[0]))
    events = pd.DataFrame(rows, columns=["user_id", "join_key"])
    return ALSRecommender(factors=4, iterations=3).fit(events, "user_id", "join_key")


@pytest.fixture(scope="module")
def hybrid(als, tracks) -> HybridRecommender:
    cbr = ContentBasedRecommender(tracks)
    mapping = dict(zip(tracks["track_id"], tracks["join_key"]))
    return HybridRecommender(als, cbr, mapping, min_interactions_for_cf=5)


def test_als_recommends_unseen_known_items(als):
    recs = als.recommend("user0", k=3)
    assert 0 < len(recs) <= 3
    seen = set(als.user_items[als.user_to_idx["user0"]].indices)
    assert all(als.item_to_idx[r] not in seen for r in recs)
    assert als.recommend("nobody") == []


def test_als_never_pads_a_large_k(als):
    # implicit used to fill a too-large N with repeats and tracks the user already played.
    recs = als.recommend("user0", k=10_000)
    played = {als.idx_to_item[i] for i in als.user_items[als.user_to_idx["user0"]].indices}
    assert len(recs) == len(set(recs))
    assert not set(recs) & played
    assert len(recs) == len(als.item_to_idx) - len(played)


@pytest.mark.parametrize("k", [0, -1])
def test_recommenders_refuse_k_below_one(als, hybrid, k):
    with pytest.raises(ValueError, match="k must be at least 1"):
        als.recommend("user0", k=k)
    with pytest.raises(ValueError, match="k must be at least 1"):
        hybrid.content.similar_to("t0", k=k)
    with pytest.raises(ValueError, match="k must be at least 1"):
        hybrid.recommend_for_user("sparse_user", "t1", k=k)


def test_hybrid_uses_collaborative_for_active_users(hybrid, als):
    assert hybrid.recommend_for_user("user0", None, k=3) == als.recommend("user0", k=3)


def test_hybrid_falls_back_to_content_for_sparse_users(hybrid, tracks):
    recs = hybrid.recommend_for_user("sparse_user", "t0", k=3)
    assert len(recs) == 3
    assert tracks.loc[0, "join_key"] not in recs
    assert set(recs) <= set(tracks["join_key"])
    assert hybrid.recommend_for_user("sparse_user", None, k=3) == []


def played_keys(als, user_id) -> set:
    return {als.idx_to_item[i] for i in als.user_items[als.user_to_idx[user_id]].indices}


def test_hybrid_fallback_never_returns_a_played_track(hybrid, als, tracks):
    # The content-based fallback used to return tracks the user had already played, which the
    # collaborative layer never does. sparse_user played only the first track.
    recs = hybrid.recommend_for_user("sparse_user", "t1", k=len(tracks))
    assert tracks.loc[0, "join_key"] not in recs
    assert len(recs) == len(tracks) - 2  # everything except the seed and the played track
    # user0 played 6 of the 12 tracks, so ALS has only 6 left and the fallback pads the rest.
    recs = hybrid.recommend_for_user("user0", "t0", k=10)
    assert not set(recs) & played_keys(als, "user0")
    assert len(recs) == len(set(recs)) == len(tracks) - len(played_keys(als, "user0"))


@pytest.fixture()
def client(monkeypatch, als, tracks):
    state = api_main.build_state(als, tracks, {"user0": "t0", "sparse_user": "t1"})
    monkeypatch.setitem(api_main.app.dependency_overrides, api_main.get_state, lambda: state)
    # Not used as a context manager, so the lifespan startup (which downloads artifacts) does not run.
    return TestClient(api_main.app)


def test_health(client, als, tracks):
    body = client.get("/health").json()
    assert body == {"status": "ok", "known_users": len(als.user_to_idx), "known_tracks": len(tracks)}


@pytest.mark.parametrize("path", ["/health", "/users/sample", "/tracks/sample", "/recommend/user0", "/similar/t2"])
def test_every_route_is_503_before_startup(path):
    # Routes other than /health used to fail with a KeyError (a 500) before the artifacts loaded.
    assert TestClient(api_main.app).get(path).status_code == 503


def test_samples(client, als):
    users = client.get("/users/sample", params={"n": 3}).json()
    assert len(users) == 3 and all(u["user_id"] in als.user_to_idx for u in users)
    assert len(client.get("/tracks/sample", params={"n": 4}).json()) == 4


def test_recommend(client):
    resp = client.get("/recommend/sparse_user", params={"k": 3})
    assert resp.status_code == 200
    body = resp.json()
    assert body["seed_track_id"] == "t1"
    assert len(body["recommendations"]) == 3
    for rec in body["recommendations"]:
        # Catalog names as they are, not the key title-cased ("artist 3", not "Artist 3").
        assert rec["artist"].startswith("artist ") and rec["track_name"].startswith("song ")
        assert rec["join_key"] == f"{rec['normalized_artist']}|||{rec['normalized_track']}"
    assert client.get("/recommend/unknown").status_code == 404


def test_recommendation_names_are_real_or_null():
    # The names used to be rebuilt from the join key: "AC/DC" came back as "Ac Dc" and
    # "Don't Cry" as "Don T Cry".
    acdc = join_key("AC/DC", "Back In Black")
    names = {acdc: ("Back In Black", "AC/DC")}
    found = api_main.recommendation_for(acdc, names)
    assert (found.track_name, found.artist) == ("Back In Black", "AC/DC")
    assert (found.normalized_artist, found.normalized_track) == ("ac dc", "back in black")
    missing = api_main.recommendation_for(join_key("Guns N' Roses", "Don't Cry"), names)
    assert missing.track_name is None and missing.artist is None
    assert (missing.normalized_artist, missing.normalized_track) == ("guns n roses", "don t cry")


def test_seed_tracks_are_mapped_through_the_join_key():
    # joined_train.parquet can hold the other id of a tied duplicate ("old-a" here), which the
    # API's content index does not know; the join_key always maps to the API's own id.
    # A key that is no longer in the catalog keeps its stored id when the index has it (u4),
    # and the user gets no seed when neither is known (u3).
    tracks = pd.DataFrame({"track_id": ["t-a", "t-b"], "join_key": ["a|||x", "b|||y"]})
    joined = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u3", "u4"],
            "timestamp": [2, 1, 5, 7, 3],
            "join_key": ["a|||x", "b|||y", "b|||y", "gone|||key", "old|||key"],
            "track_id": ["old-a", "old-b", "old-b", "old-c", "t-b"],
        }
    )
    assert api_main.last_seed_per_user(joined, tracks) == {"u1": "t-a", "u2": "t-b", "u4": "t-b"}


def test_similar(client):
    resp = client.get("/similar/t2", params={"k": 4})
    assert resp.status_code == 200
    body = resp.json()
    assert body["seed_track_name"] == "song 2"
    assert len(body["similar"]) == 4
    assert all(-1.0 <= s["similarity"] <= 1.0 for s in body["similar"])
    assert client.get("/similar/nope").status_code == 404


ROUTES_WITH_A_COUNT = [
    ("/users/sample", "n"),
    ("/tracks/sample", "n"),
    ("/recommend/user0", "k"),
    ("/recommend/sparse_user", "k"),
    ("/similar/t2", "k"),
]


@pytest.mark.parametrize("path, param", ROUTES_WITH_A_COUNT)
@pytest.mark.parametrize("value", [0, -1, 101, 100_000])
def test_out_of_range_k_and_n_are_refused_with_422(client, path, param, value):
    # Before the bounds: 0 and -1 gave a 500 (or one item from /similar), 100000 gave 100000 items.
    resp = client.get(path, params={param: value})
    assert resp.status_code == 422
    assert resp.json()["detail"][0]["loc"] == ["query", param]


@pytest.mark.parametrize("path, param", ROUTES_WITH_A_COUNT)
@pytest.mark.parametrize("value", [1, 100])
def test_k_and_n_at_the_bounds_are_accepted(client, path, param, value):
    assert client.get(path, params={param: value}).status_code == 200


def test_recommend_with_the_largest_k_has_no_padding(client, tracks):
    # Before the fix, k=100 on this 12-track catalogue returned 100 items, mostly repeats.
    recs = client.get("/recommend/user0", params={"k": 100}).json()["recommendations"]
    keys = [r["join_key"] for r in recs]
    assert 0 < len(keys) == len(set(keys)) <= len(tracks)
