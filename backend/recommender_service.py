import logging
import pickle
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from ml_models import config as ml_config
from ml_models.diversity_reranker import rerank_personalized
from ml_models.graphrag_reranker import GraphRAGReranker
from ml_models.hybrid_recommender import HybridRecommender
from ml_models.itemknn import ItemKNN
from ml_models.sasrec_recommender import SASRecRecommender
from ml_models.preference_learner import learn_preferences
from tmdb_service import TMDBService

logger = logging.getLogger(__name__)


class RecommendationError(Exception):
    pass


class RecommendationDataMissing(RecommendationError):
    pass


class RecommendationEngine:
    def __init__(self, assets_path: str, cache_ttl: int = 3600):
        self.assets_path = Path(assets_path)
        self.cache_ttl = cache_ttl
        self._ready = False
        self._lock = threading.Lock()

        self.itemknn_model: ItemKNN | None = None
        self.hybrid_model: HybridRecommender | None = None
        self.graph_model: GraphRAGReranker | None = None
        self.sasrec_model: SASRecRecommender | None = None

        self.user_history: dict[str, dict[int, list[int]]] = {}
        self.ml_to_tmdb: dict[int, int] = {}
        self.tmdb_to_ml: dict[int, int] = {}
        self.tmdb_cache: dict[int, tuple[float, dict[str, Any]]] = {}
        self.user_ratings = {}
        self._profile_cache = {}

    def _ensure_resources(self):
        if self._ready:
            return

        with self._lock:
            if self._ready:
                return

            if not self.assets_path.is_dir():
                raise RecommendationDataMissing(
                    f"ML models directory not found at {self.assets_path}"
                )

            original_base = ml_config.BASE_DIR
            ml_config.BASE_DIR = self.assets_path
            ml_config.PROCESSED_DATA_DIR = self.assets_path / "data" / "processed"
            ml_config.KG_DIR = self.assets_path / "data" / "knowledge_graph"
            ml_config.MODELS_DIR = self.assets_path / "models"

            user_history_path = ml_config.PROCESSED_DATA_DIR / "user_history.pkl"
            links_path = ml_config.PROCESSED_DATA_DIR / "links.csv"

            if not user_history_path.exists() or not links_path.exists():
                raise RecommendationDataMissing(
                    f"Required data files missing: {user_history_path}, {links_path}"
                )

            logger.info(f"Loading user history from {user_history_path}")
            with open(user_history_path, "rb") as f:
                self.user_history = pickle.load(f)

            logger.info(f"Loading movie ID mappings from {links_path}")
            links_df = pd.read_csv(links_path)
            links_df = links_df.dropna(subset=["tmdbId"])
            links_df["movieId"] = links_df["movieId"].astype(int)
            links_df["tmdbId"] = links_df["tmdbId"].astype(float).astype(int)

            self.ml_to_tmdb = dict(zip(links_df["movieId"], links_df["tmdbId"]))
            self.tmdb_to_ml = {tmdb: ml for ml, tmdb in self.ml_to_tmdb.items()}

            # Rating files may be absent in some processed-data installations.
            # Never use validation/test ratings to learn profiles.
            for filename in ("train_ratings.csv", "train.csv", "ratings_train.csv"):
                ratings_path = ml_config.PROCESSED_DATA_DIR / filename
                if not ratings_path.exists():
                    continue
                ratings_df = pd.read_csv(
                    ratings_path, usecols=["userId", "movieId", "rating"]
                )
                self.user_ratings = {
                    int(uid): dict(
                        zip(group["movieId"].astype(int), group["rating"].astype(float))
                    )
                    for uid, group in ratings_df.groupby("userId")
                }
                logger.info("Loaded training ratings from %s", ratings_path)
                break

            logger.info("Loading ItemKNN model")
            self.itemknn_model = ItemKNN.load()

            logger.info("Loading GraphRAG reranker")
            self.graph_model = GraphRAGReranker()

            logger.info("Initializing hybrid recommender")
            self.hybrid_model = HybridRecommender(
                itemknn_model=self.itemknn_model, graphrag_model=self.graph_model
            )

            ml_config.BASE_DIR = original_base
            self._ready = True
            logger.info("Recommendation engine ready")

    def _extract_watchlist_history(self, watchlist_items: Sequence[Any]) -> list[int]:
        history = []
        seen = set()
        for entry in watchlist_items:
            tmdb_id = getattr(entry, "movie_id", None)
            if tmdb_id is None and isinstance(entry, dict):
                tmdb_id = entry.get("movie_id")

            if tmdb_id is None:
                continue

            try:
                tmdb_id = int(tmdb_id)
            except (TypeError, ValueError):
                continue

            ml_id = self.tmdb_to_ml.get(tmdb_id)
            if ml_id and ml_id not in seen:
                history.append(ml_id)
                seen.add(ml_id)

        return history

    def _resolve_user_history(
        self, ml_user_id: int | None, watchlist_items: Sequence[Any]
    ) -> tuple[list[int], str | None, int | None]:
        history: list[int] = []
        source: str | None = None
        effective_user_id: int | None = None

        if ml_user_id is not None:
            ml_user_id = int(ml_user_id)
            train_history = self.user_history.get("train", {}).get(ml_user_id)
            if train_history:
                history = list(train_history)
                source = "movielens"
                effective_user_id = ml_user_id

        if not history and watchlist_items:
            history = self._extract_watchlist_history(watchlist_items)
            if history:
                source = "watchlist"
                effective_user_id = None

        return history, source, effective_user_id

    def _add_context_movie(self, history: list[int], tmdb_movie_id: int | None):
        if tmdb_movie_id is None:
            return

        try:
            tmdb_movie_id = int(tmdb_movie_id)
        except (TypeError, ValueError):
            return

        ml_id = self.tmdb_to_ml.get(tmdb_movie_id)
        if ml_id and ml_id not in history:
            history.append(ml_id)

    def _get_tmdb_movie(self, tmdb_id: int) -> dict[str, Any] | None:
        cached = self.tmdb_cache.get(tmdb_id)
        now = time.time()

        if cached:
            cached_time, payload = cached
            if now - cached_time <= self.cache_ttl:
                return payload

        details = TMDBService.get_movie_details(tmdb_id)
        if details:
            self.tmdb_cache[tmdb_id] = (now, details)
        return details

    def _build_recommendation_payload(
        self, movie_ids: list[int], scores: list[float], limit: int
    ) -> list[dict[str, Any]]:
        payload = []

        for movie_id, score in zip(movie_ids, scores):
            tmdb_id = self.ml_to_tmdb.get(int(movie_id))
            if not tmdb_id:
                continue

            tmdb_data = self._get_tmdb_movie(tmdb_id)
            if not tmdb_data:
                continue

            payload.append(
                {
                    "id": int(tmdb_id),
                    "movieId": int(movie_id),
                    "title": tmdb_data.get("title"),
                    "overview": tmdb_data.get("overview"),
                    "poster_path": tmdb_data.get("poster_path"),
                    "backdrop_path": tmdb_data.get("backdrop_path"),
                    "release_date": tmdb_data.get("release_date"),
                    "vote_average": tmdb_data.get("vote_average"),
                    "score": round(float(score), 4) if score is not None else None,
                }
            )

            if len(payload) >= limit:
                break

        return payload

    def recommend(
        self,
        *,
        limit: int = 10,
        mode: str = "hybrid",
        ml_user_id: int | None = None,
        watchlist_items: Sequence[Any] = (),
        movie_context_tmdb: int | None = None,
        personalized: bool = True,
        preference_effect: str | None = None,
    ) -> dict[str, Any]:
        self._ensure_resources()

        limit = max(1, min(limit, 20))
        requested_mode = (mode or "hybrid").lower()
        if requested_mode not in ("itemknn", "sasrec", "graph", "hybrid"):
            raise RecommendationError(
                f"Unsupported recommendation mode: {requested_mode}"
            )
        # Legacy personalized flag remains supported for older callers.
        effect = preference_effect or ("both" if personalized else "baseline")
        if effect not in ("baseline", "diversity", "runtime", "both"):
            raise RecommendationError(f"Invalid preference effect: {effect}")
        # Use the SAME candidate pool for all four conditions.
        candidate_limit = max(limit, 40)

        history, history_source, effective_user_id = self._resolve_user_history(
            ml_user_id, watchlist_items
        )

        self._add_context_movie(history, movie_context_tmdb)

        fallback_reason = None
        if not history:
            fallback_reason = "missing_history"

        model_used = requested_mode
        rec_ids: list[int] = []
        scores: list[float] = []

        # Check
        if not (
            isinstance(self.itemknn_model, ItemKNN)
            and isinstance(self.itemknn_model.user_to_idx, dict)
            and isinstance(self.hybrid_model, HybridRecommender)
        ):
            fallback_reason = "models_not_initialized"

        elif not fallback_reason:
            if requested_mode == "itemknn":
                if (
                    effective_user_id is not None
                    and effective_user_id in self.itemknn_model.user_to_idx
                ):
                    rec_ids, scores = self.itemknn_model.recommend(
                        effective_user_id, history, n=candidate_limit, exclude_seen=True
                    )
                else:
                    fallback_reason = "unknown_user"

            elif requested_mode == "sasrec":
                checkpoint = self.assets_path / "models" / "sasrec.pt"

                if not checkpoint.is_file():
                    raise RecommendationDataMissing(
                        f"SASRec checkpoint not found: {checkpoint}"
                    )

                with self._lock:
                    if self.sasrec_model is None:
                        logger.info("Loading SASRec model")
                        self.sasrec_model = SASRecRecommender(checkpoint)

                if effective_user_id is None:
                    fallback_reason = "unknown_sasrec_user"

                elif effective_user_id not in self.sasrec_model.histories:
                    fallback_reason = "unknown_sasrec_user"

                else:
                    results = self.sasrec_model.recommend(
                        effective_user_id,
                        top_k=len(self.sasrec_model.idx_to_item),
                        split="train",
                    )

                    seen = set(history)

                    results = [
                        result for result in results
                        if int(result["movie_id"]) not in seen
                    ][:candidate_limit]

                    rec_ids = [
                        int(result["movie_id"]) for result in results
                    ]

                    scores = [
                        float(result["score"]) for result in results
                    ]

            elif requested_mode == "hybrid":
                if (
                    effective_user_id is not None
                    and effective_user_id in self.itemknn_model.user_to_idx
                ):
                    rec_ids, scores = self.hybrid_model.recommend(
                        effective_user_id, history, n=candidate_limit, exclude_seen=True
                    )
                else:
                    fallback_reason = "unknown_user"

            if (
                fallback_reason is None
                and requested_mode == "graph"
                and isinstance(self.graph_model, GraphRAGReranker)
            ):
                rec_ids, scores = self.graph_model.recommend(
                    effective_user_id or -1,
                    history,
                    n=candidate_limit,
                    exclude_seen=True,
                )

        if (
            (fallback_reason or not rec_ids)
            and history
            and isinstance(self.graph_model, GraphRAGReranker)
        ):
            model_used = "graph"
            fallback_reason = fallback_reason or "graph_fallback"
            rec_ids, scores = self.graph_model.recommend(
                effective_user_id or -1, history, n=candidate_limit, exclude_seen=True
            )

        learned_profile = None
        if history:
            # Use the user's training history only; context movies are not
            # evidence of a positive rating.
            training_history = (
                self.user_history.get("train", {}).get(effective_user_id, [])
                if effective_user_id is not None
                else history
            )
            ratings = self.user_ratings.get(effective_user_id, {})
            # Cap TMDB lookups: history sampling and candidate pool. Cache
            # details across requests; skip missing runtimes gracefully.
            runtime_map = {}
            for movie_id in list(reversed(list(training_history)))[:30] + list(
                rec_ids[:40]
            ):
                movie_id = int(movie_id)
                tmdb_id = self.ml_to_tmdb.get(movie_id)
                if not tmdb_id or movie_id in runtime_map:
                    continue
                try:
                    data = self._get_tmdb_movie(tmdb_id)
                    runtime = (data or {}).get("runtime")
                    if runtime is not None and float(runtime) > 0:
                        runtime_map[movie_id] = float(runtime)
                except Exception:
                    logger.warning("Runtime lookup failed for movie %s", movie_id)
            learned_profile = learn_preferences(
                training_history,
                self.graph_model.movie_features,
                ratings=ratings,
                runtimes=runtime_map,
            )
            if rec_ids and effect != "baseline":
                rec_ids, scores = rerank_personalized(
                    rec_ids,
                    scores,
                    self.graph_model.movie_features,
                    learned_profile,
                    runtimes=runtime_map,
                    limit=limit,
                    use_diversity=effect in ("diversity", "both"),
                    use_runtime=effect in ("runtime", "both"),
                )

        payload = self._build_recommendation_payload(rec_ids, scores, limit)

        fallback = False
        if not payload:
            fallback = True
            fallback_reason = fallback_reason or "tmdb_lookup_failed"
            trending = TMDBService.get_trending_movies()
            payload = (trending or {}).get("results", [])[:limit]

        return {
            "mode": model_used,
            "requested_mode": requested_mode,
            "personalized": effect != "baseline",
            "preference_effect": effect,
            "learned_preferences": learned_profile,
            "history_source": history_source,
            "count": len(payload),
            "fallback": fallback,
            "fallback_reason": fallback_reason,
            "recommendations": payload,
        }


_engine: RecommendationEngine | None = None
_engine_lock = threading.Lock()


def get_recommendation_engine(assets_path: str, cache_ttl: int) -> RecommendationEngine:
    global _engine

    with _engine_lock:
        if _engine is None:
            _engine = RecommendationEngine(assets_path, cache_ttl)
        else:
            _engine.cache_ttl = cache_ttl
        return _engine
