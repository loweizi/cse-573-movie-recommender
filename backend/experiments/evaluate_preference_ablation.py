"""Leakage-aware four-way preference ablation on the existing temporal benchmark.

Run from backend/: python experiments/evaluate_preference_ablation.py --users 100
Optional runtime metadata CSV: --runtimes path/to/runtimes.csv (movieId,runtime).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from evaluate_recommenders_temporal import load_models, combine_scores
from ml_models.preference_learner import learn_preferences, similarity, runtime_compatibility
from ml_models.diversity_reranker import rerank_personalized

EFFECTS = ('baseline', 'diversity', 'runtime', 'both')
MODELS = ('ItemKNN', 'SASRec', 'GraphRAG', 'ItemKNN + GraphRAG', 'SASRec + GraphRAG')


def attribute_ild(ids, features, attr):
    values = []
    for i, left in enumerate(ids):
        for right in ids[i + 1:]:
            sim = similarity(features.get(left, {}), features.get(right, {}), attr)
            if sim is not None:
                values.append(1 - sim)
    return float(np.mean(values)) if values else None


def score_list(ids, target, profile, features, runtimes, k):
    ids = ids[:k]
    rank = ids.index(target) + 1 if target in ids else None
    compat = [runtime_compatibility(runtimes.get(mid), profile) for mid in ids]
    observed = [x for x in compat if x is not None]
    return {
        'precision': float(rank is not None) / k,
        'recall': float(rank is not None),
        'ndcg': 1 / np.log2(rank + 1) if rank else 0.0,
        'genre_ild': attribute_ild(ids, features, 'genre'),
        'tag_ild': attribute_ild(ids, features, 'tag'),
        'decade_ild': attribute_ild(ids, features, 'decade'),
        'runtime_compatibility': float(np.mean(observed)) if observed else None,
        'runtime_coverage': len(observed) / len(ids) if ids else 0.0,
    }


def candidates_for(model, user_id, history, seen, catalog, itemknn, sasrec, graph, pool, alpha):
    if model == 'ItemKNN':
        return itemknn.recommend(user_id, history, n=pool, exclude_seen=True)
    if model == 'SASRec':
        output = sasrec.recommend(user_id, top_k=pool, split='full')
        return [int(x['movie_id']) for x in output], [float(x['score']) for x in output]
    if model == 'GraphRAG':
        return graph.rerank(user_id, history, [mid for mid in catalog if mid not in seen], top_k=pool)
    if model == 'ItemKNN + GraphRAG':
        ids, scores = itemknn.recommend(user_id, history, n=pool, exclude_seen=True)
    else:
        output = sasrec.recommend(user_id, top_k=pool, split='full')
        ids = [int(x['movie_id']) for x in output]
        scores = [float(x['score']) for x in output]
    graph_ids, graph_scores = graph.rerank(user_id, history, ids, top_k=len(ids))
    # Same hybrid scoring as the existing temporal evaluator, retaining scores.
    from ml_models.hybrid_recommender import HybridRecommender
    a = HybridRecommender.normalize_scores(scores)
    b = HybridRecommender.normalize_scores(graph_scores)
    lookup = dict(zip(graph_ids, b))
    ranked = sorted(((int(mid), alpha * float(s) + (1-alpha) * float(lookup.get(mid, 0)))
                     for mid, s in zip(ids, a)), key=lambda x: x[1], reverse=True)
    return [x[0] for x in ranked], [x[1] for x in ranked]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--users', type=int, default=100)
    parser.add_argument('--k', type=int, default=10, help='Single cutoff (legacy behavior)')
    parser.add_argument('--ks', nargs='+', type=int, help='Evaluate several cutoffs in one run, e.g. --ks 5 10 20')
    parser.add_argument('--pool', type=int, default=40)
    parser.add_argument('--alpha', type=float, default=0.7)
    parser.add_argument('--runtimes', type=Path, help='CSV with movieId and runtime in minutes')
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    args = parser.parse_args()
    ks = sorted(set(args.ks if args.ks is not None else [args.k]))
    if args.users < 1 or not ks or min(ks) < 1 or args.pool < max(ks) or not 0 <= args.alpha <= 1:
        parser.error('Require users >= 1, each k >= 1, pool >= max(k), 0 <= alpha <= 1')

    data = BASE / 'ml_models/data/temporal_evaluation'
    models = BASE / 'ml_models/models/temporal_evaluation'
    out = BASE / 'ml_models/evaluation/temporal_results'
    from ml_models.config import KG_DIR
    kg = KG_DIR / 'temporal_evaluation/movie_kg.gpickle'
    train = pd.read_csv(data / 'train.csv')
    test = pd.read_csv(data / 'test.csv')
    metadata = json.loads((data / 'split_metadata.json').read_text())
    validation = pd.read_csv(data / 'validation.csv')
    cutoff_train = int(metadata['train_cutoff_unix'])
    cutoff_val = int(metadata['validation_cutoff_unix'])
    if not (train.timestamp <= cutoff_train).all() or not (test.timestamp > cutoff_val).all():
        raise ValueError('Temporal split cutoff violation')
    if not validation.empty and not ((validation.timestamp > cutoff_train) & (validation.timestamp <= cutoff_val)).all():
        raise ValueError('Validation cutoff violation')
    if test.userId.duplicated().any():
        raise ValueError('Expected one test target per user')
    train = train.sort_values(['userId', 'timestamp', 'movieId'])
    histories = {int(uid): grp.movieId.astype(int).tolist() for uid, grp in train.groupby('userId')}
    ratings = {int(uid): dict(zip(grp.movieId.astype(int), grp.rating.astype(float))) for uid, grp in train.groupby('userId')}
    targets = dict(zip(test.userId.astype(int), test.movieId.astype(int)))
    catalog = set(train.movieId.astype(int))
    runtime_map = {}
    if args.runtimes:
        runtime_df = pd.read_csv(args.runtimes)
        if not {'movieId', 'runtime'}.issubset(runtime_df.columns):
            parser.error('--runtimes CSV must contain movieId,runtime columns')
        runtime_map = {int(row.movieId): float(row.runtime) for row in runtime_df.itertuples(index=False)
                       if pd.notna(row.runtime) and float(row.runtime) > 0}
    else:
        print('WARNING: No runtime CSV supplied. Runtime-only and Both cannot be meaningfully evaluated.', flush=True)

    itemknn, sasrec, graph = load_models(models, kg)
    if set(map(int, itemknn.user_ids)) != set(histories) or set(sasrec.histories) != set(histories):
        raise ValueError('Checkpoint user cohort mismatch')
    if set(map(int, itemknn.item_ids)) != catalog or set(map(int, sasrec.idx_to_item.values())) != catalog:
        raise ValueError('Checkpoint catalog mismatch')
    if not catalog.issubset(set(graph.movie_features)):
        raise ValueError('Knowledge graph lacks training catalog movies')
    if graph.kg.number_of_nodes() != metadata['kg_nodes'] or graph.kg.number_of_edges() != metadata['kg_edges']:
        raise ValueError('Knowledge graph size differs from temporal split metadata')
    eligible = sorted(set(histories) & set(targets))
    users = np.random.default_rng(42).choice(eligible, size=min(args.users, len(eligible)), replace=False)
    rows = []
    for ix, uid in enumerate(users, 1):
        uid = int(uid)
        history = histories[uid]
        seen = set(history)
        profile = learn_preferences(history, graph.movie_features, ratings=ratings[uid], runtimes=runtime_map)
        for model in args.models:
            start = time.perf_counter()
            ids, scores = candidates_for(model, uid, history, seen, catalog, itemknn, sasrec, graph, args.pool, args.alpha)
            retrieval_ms = (time.perf_counter() - start) * 1000
            filtered = [(int(mid), float(score)) for mid, score in zip(ids, scores)
                        if int(mid) not in seen and int(mid) in catalog]
            ids = [mid for mid, _ in filtered]
            scores = [score for _, score in filtered]
            if len(ids) < max(ks) or len(ids) != len(set(ids)):
                raise ValueError(f'Insufficient or duplicate candidates for {uid} {model}')
            for effect in EFFECTS:
                # Rerank once to the largest cutoff; each smaller K is its prefix.
                # This makes K=5,10,20 directly comparable within a single ranking.
                started = time.perf_counter()
                if effect == 'baseline':
                    selected = ids[:max(ks)]
                else:
                    selected, _ = rerank_personalized(
                        ids, scores, graph.movie_features, profile,
                        runtimes=runtime_map, limit=max(ks),
                        use_diversity=effect in ('diversity', 'both'),
                        use_runtime=effect in ('runtime', 'both'))
                rerank_ms = (time.perf_counter() - started) * 1000
                for k in ks:
                    topk = selected[:k]
                    result = score_list(topk, targets[uid], profile, graph.movie_features, runtime_map, k)
                    rows.append(dict(user_id=uid, model=model, effect=effect, k=k,
                                     **result, retrieval_ms=retrieval_ms, rerank_ms=rerank_ms,
                                     total_ms=retrieval_ms + rerank_ms,
                                     positive_movie_count=profile['positive_movie_count'],
                                     feedback_source=profile['feedback_source'],
                                     recommendations='|'.join(map(str, topk))))
        if ix % 10 == 0 or ix == len(users):
            print(f'Processed {ix}/{len(users)} users', flush=True)
    df = pd.DataFrame(rows)
    metric_cols = ['precision', 'recall', 'ndcg', 'genre_ild', 'tag_ild', 'decade_ild',
                   'runtime_compatibility', 'runtime_coverage', 'retrieval_ms', 'rerank_ms', 'total_ms']
    multi_k = len(ks) > 1 or args.ks is not None
    group_cols = ['model', 'effect', 'k'] if multi_k else ['model', 'effect']
    summary = df.groupby(group_cols, as_index=False)[metric_cols].mean()
    summary['users'] = df.groupby(group_cols).size().values
    summary['runtime_metadata_available'] = bool(runtime_map)
    out.mkdir(parents=True, exist_ok=True)
    if multi_k:
        details_file = out / 'preference_ablation_details_multi_k.csv'
        summary_file = out / 'preference_ablation_summary_multi_k.csv'
    else:
        # Backward compatible filenames for the existing React dashboard.
        details_file = out / 'preference_ablation_details.csv'
        summary_file = out / 'preference_ablation_summary.csv'
        df = df.drop(columns=['k'])
    df.to_csv(details_file, index=False)
    summary.to_csv(summary_file, index=False)
    print(summary.to_string(index=False))
    print('Saved to:', summary_file, 'and', details_file)


if __name__ == '__main__':
    main()
