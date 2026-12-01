"""Pydantic response models for the recommendation API."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """The service is up and its artifacts are loaded."""

    status: str
    known_users: int = Field(description="Users the collaborative model was trained on.")
    known_tracks: int = Field(description="Tracks in the Spotify catalog that /similar can search.")


class SampleUser(BaseModel):
    """A user_id that /recommend/{user_id} knows."""

    user_id: str


class SampleTrack(BaseModel):
    """A track_id that /similar/{track_id} knows, with its catalog names."""

    track_id: str
    track_name: str
    artist: str = Field(description="Credited artists as in the catalog, ';'-separated for collaborations.")


class Recommendation(BaseModel):
    """One recommended track. The collaborative model works on normalized join keys, so real
    names exist only for tracks that are also in the Spotify catalog."""

    join_key: str = Field(description="Lossy normalized 'artist|||track' key the recommenders work on.")
    track_name: str | None = Field(description="Track name from the Spotify catalog, or null when it is not there.")
    artist: str | None = Field(
        description="Credited artists from the Spotify catalog (';'-separated), or null when the track is not there."
    )
    normalized_track: str = Field(
        description="Track half of join_key: lowercased, accents, punctuation and bracketed or 'feat.' parts "
        "removed. Not a display name."
    )
    normalized_artist: str = Field(description="Artist half of join_key, normalized the same way. Not a display name.")


class RecommendResponse(BaseModel):
    """Recommendations for one user, best first."""

    user_id: str
    seed_track_id: str | None = Field(
        description="The user's most recent play with audio features, used for the content-based fallback; "
        "null when the user has none."
    )
    recommendations: list[Recommendation]


class SimilarTrack(BaseModel):
    """A track that sounds like the seed."""

    track_id: str
    track_name: str
    artist: str = Field(description="Credited artists as in the catalog, ';'-separated for collaborations.")
    similarity: float = Field(description="Cosine similarity of the standardized audio features, from -1 to 1.")


class SimilarResponse(BaseModel):
    """The seed track and the tracks that sound most like it, most similar first."""

    seed_track_id: str
    seed_track_name: str
    seed_artist: str
    similar: list[SimilarTrack]
