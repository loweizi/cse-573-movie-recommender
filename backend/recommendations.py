from flask import Blueprint, current_app, jsonify, request
from flask_jwt_extended import get_jwt_identity, jwt_required
from models import Watchlist
from recommender_service import (
    RecommendationDataMissing,
    RecommendationError,
    get_recommendation_engine,
)

recommendations_bp = Blueprint(
    "recommendations", __name__, url_prefix="/api/recommendations"
)


@recommendations_bp.route("", methods=["GET"])
@jwt_required(optional=True)
def get_recommendations():
    limit = request.args.get("limit", 10, type=int)
    mode = request.args.get("mode", "hybrid")
    demo_user_id = request.args.get("demo_user_id", type=int)
    movie_context = request.args.get("movie_id", type=int)
    personalized = request.args.get("personalized", "true").lower() != "false"
    preference_effect = request.args.get("preference_effect")
    if preference_effect is not None and preference_effect not in (
        "baseline",
        "diversity",
        "runtime",
        "both",
    ):
        return jsonify({"error": "Invalid preference effect"}), 400
    if mode not in ("itemknn", "sasrec", "graph", "hybrid"):
        return jsonify({"error": "Invalid recommendation mode"}), 400

    watchlist_items = []
    user_id = get_jwt_identity()
    if user_id:
        watchlist_items = (
            Watchlist.query.filter_by(user_id=user_id)
            .order_by(Watchlist.added_at.desc())
            .all()
        )

    try:
        engine = get_recommendation_engine(
            current_app.config["RECOMMENDER_ASSETS_PATH"],
            current_app.config["RECOMMENDER_CACHE_TTL"],
        )
        result = engine.recommend(
            limit=limit,
            mode=mode,
            ml_user_id=demo_user_id,
            watchlist_items=watchlist_items,
            movie_context_tmdb=movie_context,
            personalized=personalized,
            preference_effect=preference_effect,
        )
        return jsonify(result), 200
    except RecommendationDataMissing as exc:
        return jsonify({"error": str(exc)}), 503
    except RecommendationError as exc:
        current_app.logger.exception("Recommendation engine error")
        return jsonify({"error": str(exc)}), 500
    except Exception as exc:
        current_app.logger.exception("Unhandled recommendation failure: %s", exc)
        return jsonify({"error": "Failed to generate recommendations"}), 500


@recommendations_bp.route("/evaluation", methods=["GET"])
def get_preference_evaluation():
    """Read completed offline evaluation results; does not run expensive models in a request."""
    from pathlib import Path

    import pandas as pd

    path = (
        Path(__file__).resolve().parent
        / "ml_models/evaluation/temporal_results/preference_ablation_summary.csv"
    )
    if not path.is_file():
        return jsonify(
            {
                "available": False,
                "message": "Run experiments/evaluate_preference_ablation.py first",
                "results": [],
            }
        ), 200
    try:
        frame = pd.read_csv(path)
        frame = frame.where(pd.notna(frame), None)
        # pandas nullable floats must be converted to JSON-safe Python values.
        records = frame.to_dict(orient="records")
        import math

        for record in records:
            for key, value in record.items():
                if isinstance(value, float) and not math.isfinite(value):
                    record[key] = None
        return jsonify({"available": True, "results": records}), 200
    except Exception:
        current_app.logger.exception("Unable to read preference evaluation results")
        return jsonify({"error": "Unable to read evaluation results"}), 500

def read_evaluation_results(filename):
    from pathlib import Path
    import pandas as pd
    import math

    path = (
        Path(__file__).resolve().parent
        / "ml_models"
        / "evaluation"
        / "temporal_results"
        / filename
    )

    if not path.is_file():
        return jsonify({
            "available": False,
            "message": f"Missing evaluation file: {filename}",
            "results": [],
        }), 200

    try:
        frame = pd.read_csv(path)
        records = frame.to_dict(orient="records")

        for record in records:
            for key, value in record.items():
                if isinstance(value, float) and not math.isfinite(value):
                    record[key] = None

        return jsonify({
            "available": True,
            "results": records,
        }), 200

    except Exception:
        current_app.logger.exception(
            "Unable to read evaluation results"
        )

        return jsonify({
            "error": "Unable to read evaluation results"
        }), 500


@recommendations_bp.route("/evaluation/multi-k", methods=["GET"])
def get_multi_k_evaluation():
    return read_evaluation_results(
        "preference_ablation_summary_multi_k.csv"
    )


@recommendations_bp.route("/evaluation/significance", methods=["GET"])
def get_preference_significance():
    return read_evaluation_results(
        "preference_ablation_significance_multi_k.csv"
    )
