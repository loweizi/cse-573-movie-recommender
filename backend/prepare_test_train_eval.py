import argparse
import json
import pickle
import re
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from ml_models.config import KG_DIR

ROOT = Path(__file__).resolve().parent
RAW = ROOT.parent / "data" / "raw" / "ml-20m"
DATA_OUT = ROOT / "ml_models" / "data" / "evaluation"
KG_OUT = KG_DIR / "evaluation" / "movie_kg.gpickle"

if __name__ == "__main__":
    # Parse args
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=5000)
    ap.add_argument("--movies", type=int, default=5000)
    ap.add_argument("--min-points", type=int, default=50)
    args = ap.parse_args()

    DATA_OUT.mkdir(parents=True, exist_ok = True)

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

    # Select top n frequent movies
    movies_points_count = ratings.groupby("movieId").size()
    sorted_movies_points_count = movies_points_count.sort_values(ascending=False)
    filtered_movies_points_count = movies_points_count.head(args.movies)
    tgt_movies = set(filtered_movies_points_count.index)
    ratings = ratings.loc[ratings["movieId"].isin(tgt_movies)]
    print(
        f"Found {len(filtered_movies_points_count)} movies, the best of which has {filtered_movies_points_count.head(1).values[0]} ratings and the worst of which has {filtered_movies_points_count.tail(1).values[0]} ratings. Retained {len(ratings)} ratings."
    )

    # Keep only users with enough ratings
    users_points_count = ratings.groupby("userId").size()
    tgt_users_points_count = users_points_count.loc[
        users_points_count >= args.min_points
    ]
    tgt_users = tgt_users_points_count.index
    tgt_users_count = len(tgt_users)
    print(f"Found {tgt_users_count} users with at least {args.min_points} points.")

    # Split users into seen and unseen.
    seen_pct = 0.8
    unseen_pct = 0.2

    seen_start_idx = 0
    seen_end_idx = int(tgt_users_count * seen_pct)

    unseen_start_idx = int(seen_end_idx)
    unseen_end_idx = int(tgt_users_count)

    seen_users = set(tgt_users[seen_start_idx:seen_end_idx])
    unseen_users = set(tgt_users[unseen_start_idx:unseen_end_idx])

    print(
        f"Selected {len(seen_users)} seen and {len(unseen_users)} unseen users."
    )

    # Classify DS by users
    seen_ratings = ratings.loc[ratings["userId"].isin(seen_users)]
    unseen_ratings = ratings.loc[ratings["userId"].isin(unseen_users)]

    print(f"Selected {len(seen_ratings)} seen and {len(unseen_ratings)} unseen ratings.")

    # Split seen and unseen ratings into train/input + test
    seen_test_ratings = seen_ratings.drop_duplicates(subset=["userId"], keep="last")
    unseen_test_ratings = unseen_ratings.drop_duplicates(subset=["userId"], keep="last")

    assert len(seen_test_ratings) == len(seen_users)
    assert len(unseen_test_ratings) == len(unseen_users)

    seen_train_ratings = seen_ratings.loc[~seen_ratings.index.isin(set(seen_test_ratings.index))]
    unseen_input_ratings = unseen_ratings.loc[~unseen_ratings.index.isin(set(unseen_test_ratings.index))]

    print(f"Split seen into {len(seen_train_ratings)} train and {len(seen_test_ratings)} test. Split unseen into {len(unseen_input_ratings)} input and {len(unseen_test_ratings)} test.")

    # Process movies
    print("Processing movies.")
    movies = pd.read_csv(RAW / "movies.csv")
    movies = movies[movies.movieId.isin(tgt_movies)]
    movies.to_csv(DATA_OUT / "movies.csv", index=False)

    # Build KG - duplicated from prepare_temporal_evaluation
    print("Building training-time knowledge graph")
    graph = nx.Graph()
    for row in movies.itertuples(index=False):
        mid = int(row.movieId)
        node = f"movie_{mid}"
        graph.add_node(node, type="movie", movie_id=mid, title=str(row.title))
        if pd.notna(row.genres) and row.genres != "(no genres listed)":
            for genre in str(row.genres).split("|"):
                gnode = f"genre_{genre}"
                graph.add_node(gnode, type="genre", name=genre)
                graph.add_edge(node, gnode, relation="HAS_GENRE")
        m = re.search(r"\((\d{4})\)\s*$", str(row.title))
        if m:
            decade = int(m.group(1)) // 10 * 10
            dnode = f"decade_{decade}"
            graph.add_node(dnode, type="decade", decade=decade)
            graph.add_edge(node, dnode, relation="RELEASED_IN")
    tag_counts = {}
    for chunk in pd.read_csv(
        RAW / "tags.csv",
        usecols=["movieId", "tag", "timestamp"],
        chunksize=200_000,
    ):
        chunk = chunk[chunk.movieId.isin(tgt_movies)]
        chunk = chunk.dropna(subset=["tag"]).copy()
        chunk["tag"] = chunk.tag.astype(str).str.strip().str.lower()
        chunk = chunk[chunk.tag.str.len().between(2, 80)]
        for (mid, tag), count in (
            chunk.groupby(["movieId", "tag"]).size().items()
        ):
            key = (int(mid), tag)
            tag_counts[key] = tag_counts.get(key, 0) + int(count)
    by_movie = {}
    for (mid, tag), count in tag_counts.items():
        by_movie.setdefault(mid, []).append((tag, count))
    for mid, entries in by_movie.items():
        for tag, _ in sorted(entries, key=lambda x: (-x[1], x[0]))[:10]:
            tnode = f"tag_{tag}"
            graph.add_node(tnode, type="tag", name=tag)
            graph.add_edge(f"movie_{mid}", tnode, relation="HAS_TAG")
    KG_OUT.parent.mkdir(parents=True, exist_ok=True)
    with KG_OUT.open("wb") as f:
        pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)
    meta = {
        "seen_train_interactions": len(seen_train_ratings),
        "seen_test_interactions": len(seen_test_ratings),
        "unseen_test_interactions": len(unseen_test_ratings),
        "unseen_input_interactions": len(unseen_input_ratings),
        "users": seen_ratings.userId.nunique(),
        "train_movies": len(tgt_movies),
        "kg_nodes": graph.number_of_nodes(),
        "kg_edges": graph.number_of_edges()
    }
    (DATA_OUT / "split_metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n"
    )
    print(json.dumps(meta, indent=2))
    print("Data:", DATA_OUT)
    print("Graph:", KG_OUT)
    # Save out
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    seen_train_ratings.to_csv(DATA_OUT / "seen_train.csv")
    seen_test_ratings.to_csv(DATA_OUT / "seen_test.csv")
    unseen_input_ratings.to_csv(DATA_OUT / "unseen_input.csv")
    unseen_test_ratings.to_csv(DATA_OUT / "unseen_test.csv")

    print(f"Saved to {DATA_OUT}.")
