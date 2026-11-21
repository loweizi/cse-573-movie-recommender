"""Build leakage-controlled global-time MovieLens 20M evaluation data and KG.
Run from backend/: python prepare_temporal_evaluation.py
Writes only to ml_models/data/temporal_evaluation and ml_models/kg/temporal_evaluation
(or the KG_DIR configured in ml_models.config).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ml_models.config import KG_DIR

ROOT = Path(__file__).resolve().parent
RAW = ROOT.parent / "data" / "raw" / "ml-20m"
DATA_OUT = ROOT / "ml_models" / "data" / "temporal_evaluation"
KG_OUT = KG_DIR / "temporal_evaluation" / "movie_kg.gpickle"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=5000)
    ap.add_argument("--movies", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-train", type=int, default=4)
    args = ap.parse_args()
    if args.users < 1 or args.movies < 1 or args.min_train < 2:
        ap.error("users and movies must be positive; min-train must be >=2")
    for name in ("ratings.csv", "movies.csv", "tags.csv"):
        if not (RAW / name).is_file():
            ap.error(f"Missing {RAW / name}")

    print("Reading MovieLens 20M ratings...", flush=True)
    ratings = pd.read_csv(
        RAW / "ratings.csv",
        usecols=["userId", "movieId", "rating", "timestamp"],
        dtype={
            "userId": "int32",
            "movieId": "int32",
            "rating": "float32",
            "timestamp": "int64",
        },
    )
    # Global quantile boundaries are based on interaction timestamps, not row order.
    cutoff_train, cutoff_val = [
        int(v) for v in np.quantile(ratings.timestamp.to_numpy(), [0.8, 0.9])
    ]
    if cutoff_train >= cutoff_val:
        raise RuntimeError("Timestamp cutoffs are not distinct")
    print("Train cutoff:", pd.to_datetime(cutoff_train, unit="s", utc=True), flush=True)
    print(
        "Validation cutoff:", pd.to_datetime(cutoff_val, unit="s", utc=True), flush=True
    )

    # Eligibility uses only training-period activity plus whether test data exists.
    pre = ratings[ratings.timestamp <= cutoff_train]
    eligible_train = set(
        pre.groupby("userId").size().loc[lambda s: s >= args.min_train].index
    )
    eligible_test = set(ratings.loc[ratings.timestamp > cutoff_val, "userId"])
    eligible = np.array(sorted(eligible_train & eligible_test), dtype=np.int32)
    if len(eligible) == 0:
        raise RuntimeError("No users have both train and test interactions")
    rng = np.random.default_rng(args.seed)
    users = rng.choice(eligible, size=min(args.users, len(eligible)), replace=False)
    ratings = ratings[ratings.userId.isin(users)].copy()

    # Catalog selection uses ONLY training-period ratings from selected users.
    train_counts = (
        ratings.loc[ratings.timestamp <= cutoff_train].groupby("movieId").size()
    )
    movie_ids = (
        train_counts.rename("count")
        .reset_index()
        .sort_values(["count", "movieId"], ascending=[False, True], kind="stable")
        .head(args.movies)["movieId"]
        .astype(int)
        .tolist()
    )
    catalog = set(movie_ids)
    ratings = ratings[ratings.movieId.isin(catalog)].copy()
    # IMPORTANT: split first. Never let a future duplicate remove a past event.
    train = ratings.loc[ratings.timestamp <= cutoff_train].copy()
    val = ratings.loc[
        (ratings.timestamp > cutoff_train) & (ratings.timestamp <= cutoff_val)
    ].copy()
    test_pool = ratings.loc[ratings.timestamp > cutoff_val].copy()

    # One rating per (user, movie) *within each time period*.
    # Keep the last training rating, without consulting validation/test data.
    def deduplicate_period(frame):
        return (
            frame.sort_values(["userId", "movieId", "timestamp"], kind="stable")
            .drop_duplicates(["userId", "movieId"], keep="last")
            .copy()
        )

    train = deduplicate_period(train)
    val = deduplicate_period(val)
    test_pool = deduplicate_period(test_pool)

    # Exclude repeated movies from validation and test: they are not new items
    # for that user at their respective time periods.
    train_pairs = pd.MultiIndex.from_frame(train[["userId", "movieId"]])
    val = val.loc[
        ~pd.MultiIndex.from_frame(val[["userId", "movieId"]]).isin(train_pairs)
    ].copy()
    seen_before_test = train_pairs.append(
        pd.MultiIndex.from_frame(val[["userId", "movieId"]])
    )
    test_pool = test_pool.loc[
        ~pd.MultiIndex.from_frame(test_pool[["userId", "movieId"]]).isin(
            seen_before_test
        )
    ].copy()

    # Keep users with sufficient training history and an unseen test movie.
    enough_train = set(
        train.groupby("userId").size().loc[lambda s: s >= args.min_train].index
    )
    kept_users = enough_train & set(test_pool.userId)
    if not kept_users:
        raise RuntimeError("No eligible users after time-aware deduplication")
    train = train[train.userId.isin(kept_users)].copy()


if __name__ == "__main__":
    main()
