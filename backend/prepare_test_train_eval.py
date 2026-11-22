import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ml_models.config import KG_DIR

ROOT = Path(__file__).resolve().parent
RAW = ROOT.parent / "data" / "raw" / "ml-20m"
DATA_OUT = ROOT / "ml_models" / "data" / "evaluation"
KG_OUT = KG_DIR / "temporal_evaluation" / "movie_kg.gpickle"

if __name__ =="__main__":

    # Parse args
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=5000)
    ap.add_argument("--movies", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-points", type=int, default=50)
    args = ap.parse_args()

    if args.users < 1 or args.movies < 1 or args.min_points < 2:
        ap.error("users and movies must be positive; min-points must be >=2")
    for name in ("ratings.csv", "movies.csv", "tags.csv"):
        if not (RAW / name).is_file():
            ap.error(f"Missing {RAW / name}")

    # Read in ratings
    print("Reading MovieLens 20M ratings...")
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

    print(f"Read {len(ratings)} ratings.")

    # Keep only users with enough ratings
    users_points_count = ratings.groupby("userId").size()
    tgt_users_points_count = users_points_count.loc[users_points_count >= args.min_points]
    tgt_users = tgt_users_points_count.index
    tgt_users_count = len(tgt_users)
    print(f"Found {tgt_users_count} users with at least {args.min_points} points.")

    # Split users into partitions
    train_pct = 0.7
    test_pct = 0.15
    val_pct = 0.15

    train_start_idx = 0
    train_end_idx = int(tgt_users_count * train_pct)

    test_start_idx = int(train_end_idx + 1)
    test_end_idx = int(test_start_idx + tgt_users_count * test_pct)

    val_start_idx = int(test_end_idx + 1)
    val_end_idx = int(tgt_users_count-1)

    train_users = set(tgt_users[train_start_idx:train_end_idx])
    test_users = set(tgt_users[test_start_idx:test_end_idx])
    val_users = set(tgt_users[val_start_idx:val_end_idx])

    print(f"Selected {len(train_users)} train, {len(test_users)} test, and {len(val_users)} validation users.")

    # Classify DS by users
    train = ratings.loc[ratings["userId"].isin(train_users)]
    test = ratings.loc[ratings["userId"].isin(test_users)]
    val = ratings.loc[ratings["userId"].isin(val_users)]

    print(f"Selected {len(train)} train, {len(test)} test, and {len(val)} val ratings.")

    # Save out
    train.to_csv(DATA_OUT / "train.csv")
    test.to_csv(DATA_OUT / "test.csv")
    val.to_csv(DATA_OUT / "val.csv")

    print(f"Saved to {DATA_OUT}.")
