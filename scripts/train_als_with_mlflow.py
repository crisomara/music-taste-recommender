"""Re-runs notebook 03's ALS training + evaluation, logged as a real MLflow run.

This is not a new model — it reproduces exactly what notebooks/03_collaborative.ipynb
already did, wrapped in mlflow.start_run() so the hyperparameters, metrics, and the
fitted model itself are tracked and inspectable via `mlflow ui`, rather than only living
as printed notebook output. Runs are stored in mlflow.db and mlruns/ at the repo root,
whatever directory the script is started from.

Usage:
    python scripts/train_als_with_mlflow.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db   # from the repo root, then open http://localhost:5000
"""

from __future__ import annotations

import pickle
import sys
import tempfile
from pathlib import Path

import mlflow
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.collaborative import ALSRecommender
from src.evaluation import evaluate_model
from src.splitting import held_out_as_dict, temporal_split

INTERACTIONS_DIR = PROJECT_ROOT / "data" / "raw" / "interactions"
EXPERIMENT = "music-taste-recommender-als"
TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
ARTIFACT_ROOT = (PROJECT_ROOT / "mlruns").as_uri()

FACTORS = 64
REGULARIZATION = 0.05
ITERATIONS = 20
RANDOM_STATE = 42
K = 10


def use_project_tracking() -> None:
    """Points MLflow at the repo root's store, not one relative to the working directory."""
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=ARTIFACT_ROOT)
    mlflow.set_experiment(EXPERIMENT)


def split(interactions: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Temporal per-user split; returns the training plays and the held-out items per user."""
    train, test = temporal_split(
        interactions,
        user_col="user_id",
        item_col="join_key",
        timestamp_col="timestamp",
        test_frac=0.2,
        min_events_per_user=5,
    )
    mlflow.log_metric("train_events", len(train))
    mlflow.log_metric("test_events", len(test))
    mlflow.log_metric("n_users", train["user_id"].nunique())
    return train, held_out_as_dict(test, "user_id", "join_key")


def fit(train: pd.DataFrame) -> ALSRecommender:
    print("Fitting ALS...")
    als = ALSRecommender(
        factors=FACTORS,
        regularization=REGULARIZATION,
        iterations=ITERATIONS,
        random_state=RANDOM_STATE,
    )
    return als.fit(train, user_col="user_id", item_col="join_key")


def evaluate(als: ALSRecommender, held_out: dict) -> None:
    print("Evaluating...")

    def als_recommend(user_id, k=K):
        return als.recommend(user_id, k=k)

    result = evaluate_model(als_recommend, list(held_out.keys()), held_out, k=K)
    mlflow.log_metric("precision_at_10", result["precision_at_k"])
    mlflow.log_metric("recall_at_10", result["recall_at_k"])
    mlflow.log_metric("n_users_evaluated", result["n_users_evaluated"])
    print(f"precision@10: {result['precision_at_k']:.4f}")
    print(f"recall@10:    {result['recall_at_k']:.4f}")


def log_model(als: ALSRecommender) -> None:
    """Logs the pickled model from a temporary folder, so no copy is left behind even if logging fails."""
    with tempfile.TemporaryDirectory() as tmp:
        model_path = Path(tmp) / "als_model_mlflow.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(als, f)
        mlflow.log_artifact(str(model_path))


def main() -> None:
    use_project_tracking()
    with mlflow.start_run():
        mlflow.log_params(
            {
                "factors": FACTORS,
                "regularization": REGULARIZATION,
                "iterations": ITERATIONS,
                "random_state": RANDOM_STATE,
                "k": K,
            }
        )
        print("Loading interactions...")
        train, held_out = split(pd.read_parquet(INTERACTIONS_DIR / "lastfm_1k_train.parquet"))
        als = fit(train)
        evaluate(als, held_out)
        log_model(als)
        print("Run logged. Launch `mlflow ui --backend-store-uri sqlite:///mlflow.db` from the repo root to inspect it.")


if __name__ == "__main__":
    main()
