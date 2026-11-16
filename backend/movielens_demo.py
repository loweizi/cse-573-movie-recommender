"""MovieLens demo API: user profiles and model recommendations."""
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Blueprint, jsonify, request

from ml_models.itemknn import ItemKNN
from ml_models.sasrec_recommender import SASRecRecommender
from ml_models.graphrag_reranker import GraphRAGReranker
from ml_models.hybrid_recommender import HybridRecommender

logger = logging.getLogger(__name__)
movielens_demo_bp = Blueprint("movielens_demo", __name__)
DATA_DIR = Path(__file__).resolve().parent / "ml_models" / "data" / "processed"
VALID_MODES = {"itemknn", "sasrec", "graphrag", "hybrid", "hybrid_sasrec"}


@lru_cache(maxsize=1)
def load_data():
    train = pd.read_csv(DATA_DIR / "train.csv")
    movies = pd.read_csv(DATA_DIR / "movies.csv")
    return train, movies


@lru_cache(maxsize=1)
def load_itemknn():
    return ItemKNN.load()


@lru_cache(maxsize=1)
def load_sasrec():
    return SASRecRecommender()


@lru_cache(maxsize=1)
def load_graphrag():
    return GraphRAGReranker()


@lru_cache(maxsize=2)
def load_hybrid(retrieval_model="itemknn"):
    from ml_models.hybrid_recommender import HybridRecommender

    return HybridRecommender(
        retrieval_model=retrieval_model
    )


@movielens_demo_bp.route("/users", methods=["GET"])
def get_users():
    train, _ = load_data()
    users = (
        train.groupby("userId")
        .agg(rating_count=("rating", "count"), average_rating=("rating", "mean"))
        .reset_index()
        .sort_values("userId")
    )
    result = [
        {
            "id": int(row.userId),
            "rating_count": int(row.rating_count),
            "average_rating": round(float(row.average_rating), 2),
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
            "rating": float(row.rating),
        }
        for row in merged.itertuples()
    ]
    return jsonify({
        "user_id": user_id,
        "rating_count": len(ratings),
        "average_rating": round(float(user_ratings["rating"].mean()), 2),
        "ratings": ratings,
    })


@movielens_demo_bp.route("/recommendations/<int:user_id>", methods=["GET"])
def get_recommendations(user_id):
    """Return ranked MovieLens recommendations for a selected model.

    Modes: itemknn, sasrec, graphrag, hybrid (ItemKNN+GraphRAG),
    hybrid_sasrec (SASRec+GraphRAG).
    SASRec uses the training-only prefix of its own saved histories.
    The hybrid_sasrec mode uses the existing hybrid class's full-history
    SASRec retrieval and is DEMO ONLY, not valid for offline evaluation.
    """
    mode = request.args.get("mode", "hybrid").lower()
    if mode not in VALID_MODES:
        return jsonify({"error": f"Invalid mode. Choose from: {', '.join(sorted(VALID_MODES))}"}), 400
    try:
        n = int(request.args.get("n", 10))
    except (ValueError, TypeError):
        return jsonify({"error": "n must be an integer"}), 400
    if not 1 <= n <= 100:
        return jsonify({"error": "n must be between 1 and 100"}), 400

    train, movies = load_data()
    user_ratings = train.loc[train["userId"] == user_id]
    if user_ratings.empty:
        return jsonify({"error": "User not found in demo training data"}), 404
    user_history = set(int(x) for x in user_ratings["movieId"])

    try:
        if mode == "itemknn":
            ids, scores = load_itemknn().recommend(user_id, user_history, n=n)
        elif mode == "sasrec":
            # Excludes the final two interactions held out by SASRec training.
            results = load_sasrec().recommend(user_id, top_k=100, split="train")
            results = [r for r in results if int(r["movie_id"]) not in user_history][:n]
            ids = [r["movie_id"] for r in results]
            scores = [r["score"] for r in results]
        elif mode == "graphrag":
            ids, scores = load_graphrag().recommend(user_id, list(user_history), n=n)
        elif mode == "hybrid":
            ids, scores = load_hybrid("itemknn").recommend(user_id, user_history, n=n)
        else:
            ids, scores = load_hybrid("sasrec").recommend(user_id, user_history, n=n)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        logger.exception("MovieLens recommendation failed")
        return jsonify({"error": str(exc)}), 500
    except Exception:
        logger.exception("MovieLens recommendation failed")
        return jsonify({"error": "Recommendation generation failed; check backend logs"}), 500

    movie_info = movies.drop_duplicates("movieId").set_index("movieId")
    recommendations = []
    for movie_id, score in zip(ids, scores):
        movie_id = int(movie_id)
        score = float(score)
        if not np.isfinite(score):
            continue
        if movie_id in movie_info.index:
            movie = movie_info.loc[movie_id]
            title = str(movie["title"]) if pd.notna(movie.get("title")) else "Unknown"
            genres = str(movie["genres"]).split("|") if pd.notna(movie.get("genres")) else []
        else:
            title, genres = "Unknown", []
        recommendations.append({
            "movieId": movie_id,
            "title": title,
            "genres": genres,
            "score": score,
        })

    return jsonify({
        "user_id": user_id,
        "mode": mode,
        "count": len(recommendations),
        "recommendations": recommendations,
        "note": (
            "Demo only: SASRec and ItemKNN may use different training cohorts/splits; "
            "do not use these results as offline evaluation metrics."
        ),
    })
