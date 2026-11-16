
import logging
import numpy as np

from .itemknn import ItemKNN
from .graphrag_reranker import GraphRAGReranker

logger = logging.getLogger(__name__)


class HybridRecommender:
    def __init__(
        self,
        itemknn_model=None,
        graphrag_model=None,
        alpha=0.7,
        retrieval_model="itemknn",
    ):
        self.alpha = alpha
        self.retrieval_model = retrieval_model

        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")

        # Initialize candidate retrieval model.
        if retrieval_model == "sasrec":
            from .sasrec_recommender import SASRecRecommender

            logger.info("Loading SASRec model...")
            self.retriever = SASRecRecommender()

        elif retrieval_model == "itemknn":
            if itemknn_model is None:
                logger.info("Loading ItemKNN model...")
                self.retriever = ItemKNN.load()
            else:
                self.retriever = itemknn_model

        else:
            raise ValueError(
                f"Unsupported retrieval model: {retrieval_model}"
            )

        # Initialize GraphRAG reranker.
        if graphrag_model is None:
            logger.info("Loading GraphRAG model...")
            self.graphrag = GraphRAGReranker()
        else:
            self.graphrag = graphrag_model

        logger.info(
            f"Hybrid model initialized "
            f"(retrieval={retrieval_model}, alpha={alpha})"
        )

    @staticmethod
    def normalize_scores(scores):
        """Normalize scores to [0, 1] without dividing by zero."""
        scores = np.asarray(scores, dtype=float)

        if len(scores) == 0:
            return scores

        if not np.all(np.isfinite(scores)):
            raise ValueError("Non-finite recommendation scores")

        min_score = scores.min()
        max_score = scores.max()

        if max_score == min_score:
            return np.zeros_like(scores)

        return (scores - min_score) / (max_score - min_score)

    def recommend(
        self,
        user_id,
        user_history,
        n=10,
        exclude_seen=True,
    ):
        # Convert sets or other iterables into lists for GraphRAG.
        user_history = list(user_history)
        top_k_candidates = 100

        # Step 1: Retrieve candidate movies.
        if self.retrieval_model == "sasrec":

            # SASRec returns dictionaries:
            # [{"movie_id": 296, "score": 2.46}, ...]
            sasrec_results = self.retriever.recommend(
                user_id,
                top_k=top_k_candidates,
                split="train",
            )

            candidate_recs = [
                int(result["movie_id"])
                for result in sasrec_results
            ]

            candidate_scores = [
                float(result["score"])
                for result in sasrec_results
            ]

            # Remove movies already seen in the demo history.
            if exclude_seen:
                seen = set(user_history)

                filtered = [
                    (movie_id, score)
                    for movie_id, score in zip(
                        candidate_recs,
                        candidate_scores,
                    )
                    if movie_id not in seen
                ]

                candidate_recs = [
                    movie_id for movie_id, _ in filtered
                ]
                candidate_scores = [
                    score for _, score in filtered
                ]

        else:
            # ItemKNN returns (movie_ids, scores).
            candidate_recs, candidate_scores = (
                self.retriever.recommend(
                    user_id,
                    user_history,
                    n=top_k_candidates,
                    exclude_seen=exclude_seen,
                )
            )

        # Step 2: Handle empty candidate results.
        if not candidate_recs:
            logger.warning(
                "No candidates found for user %s using %s",
                user_id,
                self.retrieval_model,
            )

            return self.graphrag.recommend(
                user_id,
                user_history,
                n=n,
            )

        # Step 3: Normalize candidate retrieval scores.
        retrieval_scores_norm = self.normalize_scores(
            candidate_scores
        )

        # Step 4: Rerank candidates using GraphRAG.
        graphrag_recs, graphrag_scores = self.graphrag.rerank(
            user_id,
            user_history,
            candidate_recs,
            top_k=top_k_candidates,
        )

        # Step 5: Normalize GraphRAG scores.
        graphrag_scores_norm = self.normalize_scores(
            graphrag_scores
        )

        graphrag_score_map = dict(
            zip(graphrag_recs, graphrag_scores_norm)
        )

        # Step 6: Combine retrieval and GraphRAG scores.
        hybrid_scores = []

        for i, movie_id in enumerate(candidate_recs):
            retrieval_score = retrieval_scores_norm[i]

            graph_score = graphrag_score_map.get(
                movie_id,
                0.0,
            )

            hybrid_score = (
                self.alpha * retrieval_score
                + (1.0 - self.alpha) * graph_score
            )

            hybrid_scores.append(
                (movie_id, float(hybrid_score))
            )

        # Step 7: Sort by combined score.
        hybrid_scores.sort(
            key=lambda x: x[1],
            reverse=True,
        )

        # Step 8: Return top-N movie IDs and scores.
        final_recs = [
            movie_id
            for movie_id, _ in hybrid_scores[:n]
        ]

        final_scores = [
            score
            for _, score in hybrid_scores[:n]
        ]

        return final_recs, final_scores
