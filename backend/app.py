import csv
import re
from pathlib import Path

from auth import auth_bp
from config import Config
from demo import demo_bp
from dotenv import load_dotenv
from flask import Flask, jsonify
from flask_cors import CORS
from flask_jwt_extended import JWTManager
from models import db
from movielens_demo import movielens_demo_bp
from movies import movies_bp
from recommendations import recommendations_bp

# Load environment variables
load_dotenv()

app = Flask(__name__)
app.config.from_object(Config)

# Initialize extensions
# Allow multiple localhost ports for development
# Using regex pattern to allow any localhost/127.0.0.1 origin for easier development
CORS(
    app,
    origins=[
        re.compile(r"https?://(localhost|127\.0\.0\.1)(:\d+)?$"),
        "http://localhost:3000",
        "http://localhost:3001",
        "http://localhost:3002",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:3001",
        "http://127.0.0.1:3002",
    ],
    methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
    expose_headers=["Content-Type", "Authorization"],
    supports_credentials=True,
)
db.init_app(app)
jwt = JWTManager(app)

# Register blueprints
app.register_blueprint(auth_bp)
app.register_blueprint(movies_bp)
app.register_blueprint(recommendations_bp)
app.register_blueprint(demo_bp)
app.register_blueprint(movielens_demo_bp, url_prefix="/api/movielens")


@app.route("/api/recommendations/evaluation/multi-k", methods=["GET"])
def preference_evaluation_multi_k():
    """Return saved multi-K aggregate metrics without running evaluation models."""
    summary = (
        Path(__file__).resolve().parent
        / "ml_models"
        / "evaluation"
        / "temporal_results"
        / "preference_ablation_summary_multi_k.csv"
    )
    if not summary.is_file():
        return jsonify(
            {
                "available": False,
                "results": [],
                "message": "Multi-K results not found. Run the multi-K evaluator first.",
            }
        )

    try:
        with summary.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            rows = []
            for raw in reader:
                row = {}
                for key, value in raw.items():
                    if value is None or value.strip() == "":
                        row[key] = None
                    elif key in ("model", "effect"):
                        row[key] = value
                    elif key == "runtime_metadata_available":
                        row[key] = value.strip().lower() in ("true", "1", "yes")
                    elif key in ("k", "users"):
                        row[key] = int(value)
                    else:
                        row[key] = float(value)
                rows.append(row)
        return jsonify({"available": bool(rows), "results": rows, "source": "multi_k"})
    except (OSError, ValueError, csv.Error) as exc:
        app.logger.exception("Unable to read multi-K evaluation CSV")
        return jsonify({"available": False, "results": [], "message": str(exc)}), 500


@app.route("/api/recommendations/evaluation/significance", methods=["GET"])
def preference_evaluation_significance():
    """Serve saved paired significance results; never recompute tests in a request."""
    path = (
        Path(__file__).resolve().parent
        / "ml_models"
        / "evaluation"
        / "temporal_results"
        / "preference_ablation_significance_multi_k.csv"
    )
    if not path.is_file():
        return jsonify(
            {
                "available": False,
                "results": [],
                "message": "Significance results not found. Run test_preference_significance.py first.",
            }
        )
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = []
            for raw in csv.DictReader(handle):
                row = {}
                for key, value in raw.items():
                    if value is None or not value.strip():
                        row[key] = None
                    elif key in ("model", "effect", "metric"):
                        row[key] = value
                    elif key == "significant_holm_0_05":
                        row[key] = value.strip().lower() in ("true", "1", "yes")
                    elif key in ("k", "paired_users"):
                        row[key] = int(value)
                    else:
                        row[key] = float(value)
                rows.append(row)
        return jsonify({"available": bool(rows), "results": rows})
    except (OSError, ValueError, TypeError) as exc:
        return jsonify({"available": False, "results": [], "message": str(exc)}), 500


@app.route("/")
def home():
    return jsonify(
        {
            "message": "CSE573 Movie Recommendation Platform API",
            "version": "1.0.0",
            "endpoints": {"auth": "/api/auth", "movies": "/api/movies"},
        }
    )


@app.route("/health")
def health():
    """Health check endpoint"""
    try:
        # Check database connection
        db.session.execute(db.text("SELECT 1"))
        db_status = "connected"
    except Exception as e:  # noqa: BLE001
        db_status = f"error: {e!s}"

    return jsonify({"status": "healthy", "database": db_status})


# Create database tables (commented out after initial setup)
# Uncomment this on first run to create tables, or use init_db.py
# with app.app_context():
#     db.create_all()
#     print("Database tables created successfully!")


if __name__ == "__main__":
    app.run(debug=True, port=8000)
