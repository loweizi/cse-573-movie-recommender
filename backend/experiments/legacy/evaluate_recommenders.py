
import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ml_models.itemknn import ItemKNN
from ml_models.sasrec_recommender import SASRecRecommender
from ml_models.graphrag_reranker import GraphRAGReranker
from ml_models.hybrid_recommender import HybridRecommender


BASE = Path(__file__).resolve().parent
DATA = BASE / "ml_models/data/evaluation"
MODELS = BASE / "ml_models/models/evaluation"

MODEL_NAMES = [
    "ItemKNN",
    "SASRec",
    "GraphRAG",
    "ItemKNN + GraphRAG",
    "SASRec + GraphRAG",
]


def load_models():
    print("Loading evaluation models...", flush=True)

    itemknn = ItemKNN.load(MODELS / "itemknn.pkl")
    sasrec = SASRecRecommender(MODELS / "sasrec.pt")
    graphrag = GraphRAGReranker()

    return itemknn, sasrec, graphrag


def audit_graph(graphrag):
    from collections import Counter

    node_types = Counter(
        data.get("type", "unknown")
        for _, data in graphrag.kg.nodes(data=True)
    )

    relations = Counter(
        data.get("relation", "unknown")
        for _, _, data in graphrag.kg.edges(data=True)
    )

    print("\nKnowledge graph audit:")
    print("Node types:", dict(node_types))
    print("Edge relations:", dict(relations))

    print(
        "NOTE: This structural audit cannot establish "
        "whether the graph was built using held-out ratings."
    )


def normalize(scores):
    return HybridRecommender.normalize_scores(scores)


def combine_scores(candidate_ids, candidate_scores,
                   graph_ids, graph_scores, alpha=0.7):
    retrieval_norm = normalize(candidate_scores)
    graph_norm = normalize(graph_scores)

    graph_map = dict(zip(graph_ids, graph_norm))

    combined = []

    for movie_id, score in zip(candidate_ids, retrieval_norm):
        final_score = (
            alpha * float(score)
            + (1 - alpha) * float(graph_map.get(movie_id, 0))
        )

        combined.append((int(movie_id), final_score))

    combined.sort(key=lambda x: x[1], reverse=True)
    return [movie_id for movie_id, _ in combined]


def genre_ild(recommendations, genre_map):
    genres = [
        genre_map.get(movie_id, set())
        for movie_id in recommendations
    ]

    distances = []

    for i in range(len(genres)):
        for j in range(i + 1, len(genres)):
            union = genres[i] | genres[j]

            if union:
                similarity = len(genres[i] & genres[j]) / len(union)
                distances.append(1 - similarity)
            else:
                distances.append(0.0)

    return float(np.mean(distances)) if distances else 0.0


def metrics(recommendations, target, genre_map, k=10):
    recommendations = recommendations[:k]

    if target in recommendations:
        rank = recommendations.index(target) + 1
        hit = 1.0
        ndcg = 1.0 / np.log2(rank + 1)
    else:
        hit = 0.0
        ndcg = 0.0

    return {
        "precision": hit / k,
        "recall": hit,
        "ndcg": ndcg,
        "ild": genre_ild(recommendations, genre_map),
    }


def evaluate_user(user_id, history, target,
                  itemknn, sasrec, graphrag,
                  catalog, genre_map, k=10, alpha=0.7):

    seen = set(history)
    results = {}

    def timed(name, fn):
        start = time.perf_counter()
        recs = fn()
        elapsed = time.perf_counter() - start

        recs = [int(movie_id) for movie_id in recs[:k]]

        if len(recs) != len(set(recs)):
            raise ValueError(f"{name}: duplicate recommendations")

        if seen.intersection(recs):
            raise ValueError(f"{name}: recommended training items")

        if not set(recs).issubset(catalog):
            raise ValueError(f"{name}: item outside training catalog")

        if len(recs) != k:
            raise ValueError(
                f"{name}: expected {k} recommendations, got {len(recs)}"
            )

        row = metrics(recs, target, genre_map, k)
        row.update({
            "user_id": user_id,
            "model": name,
            "runtime_ms": elapsed * 1000,
            "recommendations": "|".join(map(str, recs)),
        })
        results[name] = row

    def itemknn_recommend():
        ids, _ = itemknn.recommend(
            user_id, seen, n=k, exclude_seen=True
        )
        return ids

    def sasrec_recommend():
        output = sasrec.recommend(
            user_id, top_k=k, split="full"
        )
        return [int(x["movie_id"]) for x in output]

    def graph_recommend():
        candidates = [
            movie_id for movie_id in catalog
            if movie_id not in seen
        ]

        ids, _ = graphrag.rerank(
            user_id, history, candidates, top_k=k
        )
        return ids

    def hybrid_itemknn():
        candidate_ids, candidate_scores = itemknn.recommend(
            user_id, seen, n=100, exclude_seen=True
        )

        graph_ids, graph_scores = graphrag.rerank(
            user_id, history, candidate_ids, top_k=len(candidate_ids)
        )

        return combine_scores(
            candidate_ids, candidate_scores,
            graph_ids, graph_scores, alpha
        )

    def hybrid_sasrec():
        output = sasrec.recommend(
            user_id, top_k=100, split="full"
        )

        candidate_ids = [int(x["movie_id"]) for x in output]
        candidate_scores = [float(x["score"]) for x in output]

        graph_ids, graph_scores = graphrag.rerank(
            user_id, history, candidate_ids, top_k=len(candidate_ids)
        )

        return combine_scores(
            candidate_ids, candidate_scores,
            graph_ids, graph_scores, alpha
        )

    timed("ItemKNN", itemknn_recommend)
    timed("SASRec", sasrec_recommend)
    timed("GraphRAG", graph_recommend)
    timed("ItemKNN + GraphRAG", hybrid_itemknn)
    timed("SASRec + GraphRAG", hybrid_sasrec)

    return list(results.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=10)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.7)
    args = parser.parse_args()

    if args.users <= 0 or args.k <= 0:
        parser.error("--users and --k must be positive")
    if not 0 <= args.alpha <= 1:
        parser.error("--alpha must be between 0 and 1")

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    movies = pd.read_csv(
        BASE / "ml_models/data/processed/movies.csv"
    )

    if "timestamp" not in train.columns:
        raise ValueError("Evaluation training data needs timestamps")

    train = train.sort_values(
        ["userId", "timestamp", "movieId"]
    )

    histories = {
        int(user_id): group["movieId"].astype(int).tolist()
        for user_id, group in train.groupby("userId")
    }

    targets = {
        int(row.userId): int(row.movieId)
        for row in test.itertuples(index=False)
    }

    catalog = set(train["movieId"].astype(int))

    genre_map = {}
    for row in movies.itertuples(index=False):
        genres = set(str(row.genres).split("|"))
        genres.discard("(no genres listed)")
        genre_map[int(row.movieId)] = genres

    itemknn, sasrec, graphrag = load_models()
    audit_graph(graphrag)

    # Verify checkpoint compatibility.
    if set(map(int, itemknn.user_ids)) != set(histories):
        raise ValueError("ItemKNN user cohort mismatch")

    if set(sasrec.histories) != set(histories):
        raise ValueError("SASRec user cohort mismatch")

    if set(map(int, itemknn.item_ids)) != catalog:
        raise ValueError("ItemKNN catalog mismatch")

    if set(map(int, sasrec.idx_to_item.values())) != catalog:
        raise ValueError("SASRec catalog mismatch")

    if not catalog.issubset(set(graphrag.movie_features)):
        missing = catalog - set(graphrag.movie_features)
        raise ValueError(
            f"GraphRAG missing {len(missing)} training movies"
        )

    eligible_users = sorted(set(histories) & set(targets))

    rng = np.random.default_rng(42)

    sample_size = min(args.users, len(eligible_users))

    users = rng.choice(
        eligible_users,
        size=sample_size,
        replace=False,
    ).tolist()

    rows = []

    for index, user_id in enumerate(users, 1):
        print(
            f"Evaluating user {index}/{len(users)} "
            f"(ID {user_id})...",
            flush=True,
        )

        rows.extend(
            evaluate_user(
                user_id,
                histories[user_id],
                targets[user_id],
                itemknn,
                sasrec,
                graphrag,
                catalog,
                genre_map,
                args.k,
                args.alpha,
            )
        )

    details = pd.DataFrame(rows)

    summary = (
        details.groupby("model", as_index=False)
        .agg(
            precision_at_10=("precision", "mean"),
            recall_at_10=("recall", "mean"),
            ndcg_at_10=("ndcg", "mean"),
            ild_at_10=("ild", "mean"),
            runtime_ms=("runtime_ms", "mean"),
        )
    )

    summary["model"] = pd.Categorical(
        summary["model"], categories=MODEL_NAMES, ordered=True
    )
    summary = summary.sort_values("model")

    output_dir = BASE / "ml_models/evaluation/results"
    output_dir.mkdir(parents=True, exist_ok=True)

    details.to_csv(output_dir / "details.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)

    print("\nEvaluation results:")
    print(summary.to_string(index=False))

    print("\nSaved to:", output_dir)


if __name__ == "__main__":
    main()
