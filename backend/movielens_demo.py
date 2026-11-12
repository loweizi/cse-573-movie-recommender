
from flask import Blueprint, jsonify, request
from pathlib import Path
from functools import lru_cache
import pandas as pd

movielens_demo_bp = Blueprint("movielens_demo", __name__)

DATA_DIR = Path(__file__).resolve().parent / "ml_models" / "data" / "processed"


@lru_cache(maxsize=1)
def load_data():
    train = pd.read_csv(DATA_DIR / "train.csv")
    movies = pd.read_csv(DATA_DIR / "movies.csv")
    return train, movies


@movielens_demo_bp.route("/users", methods=["GET"])
def get_users():
    train, _ = load_data()

    users = (
        train.groupby("userId")
        .agg(
            rating_count=("rating", "count"),
            average_rating=("rating", "mean")
        )
        .reset_index()
        .sort_values("userId")
    )

    result = [
        {
            "id": int(row.userId),
            "rating_count": int(row.rating_count),
            "average_rating": round(float(row.average_rating), 2)
        }
        for row in users.itertuples()
    ]

    return jsonify({"users": result})


@movielens_demo_bp.route("/users/<int:user_id>", methods=["GET"])
def get_user_profile(user_id):
    train, movies = load_data()

    user_ratings = train[train["userId"] == user_id]

    if user_ratings.empty:
        return jsonify({"error": "User not found"}), 404

    merged = user_ratings.merge(movies, on="movieId", how="left")
    merged = merged.sort_values("rating", ascending=False)

    ratings = [
        {
            "movieId": int(row.movieId),
            "title": row.title if pd.notna(row.title) else "Unknown",
            "genres": row.genres.split("|") if pd.notna(row.genres) else [],
            "rating": float(row.rating)
        }
        for row in merged.itertuples()
    ]

    return jsonify({
        "user_id": user_id,
        "rating_count": len(ratings),
        "average_rating": round(float(user_ratings["rating"].mean()), 2),
        "ratings": ratings
    })
