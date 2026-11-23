"""Compare diversity reranking with vs. without directors/actors.

Run from backend/:
    python experiments/compare_director_actor_ablation.py --user 71 --k 10

The same Hybrid model, candidate pool, scores, and genre/tag/decade features
are used in both arms. This is a single-user diagnostic, NOT final evaluation.
No TMDb network requests are made.
"""
import argparse
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import pandas as pd

from recommender_service import RecommendationEngine
from ml_models.movie_credits import load_credits
from ml_models.preference_learner import learn_preferences
from ml_models.diversity_reranker import rerank_personalized


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--user', type=int, default=71)
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--pool', type=int, default=40)
    p.add_argument('--credits', type=Path,
                   default=BASE / 'ml_models/data/processed/movie_credits.csv')
    args = p.parse_args()
    if args.k < 1 or args.pool < args.k:
        p.error('Require 1 <= k <= pool')
    if not args.credits.exists():
        p.error(f'Credits file missing: {args.credits}')

    print('Loading local recommendation models...', flush=True)
    engine = RecommendationEngine(str(BASE / 'ml_models'))
    engine._ensure_resources()
    history = engine.user_history.get('train', {}).get(args.user)
    if not history:
        p.error(f'No training history for user {args.user}')
    if args.user not in engine.itemknn_model.user_to_idx:
        p.error(f'User {args.user} not in ItemKNN model')
    ratings = engine.user_ratings.get(args.user, {})

    # Identical base candidate list and base relevance scores for both arms.
    print(f'Generating {args.pool} Hybrid candidates for user {args.user}...', flush=True)
    ids, scores = engine.hybrid_model.recommend(
        args.user, history, n=args.pool, exclude_seen=True
    )
    if len(ids) < args.k:
        p.error(f'Only {len(ids)} candidates returned; need {args.k}')

    # Create a copy of the feature mapping; never mutate the loaded model.
    basic_features = engine.graph_model.movie_features
    extended_features = dict(basic_features)
    credits = load_credits(args.credits)
    for mid, attrs in credits.items():
        if mid in basic_features:
            extended_features[mid] = {**basic_features[mid], **attrs}

    profile_basic = learn_preferences(history, basic_features, ratings=ratings)
    profile_extended = learn_preferences(history, extended_features, ratings=ratings)

    # Diversity ONLY in both arms; runtime disabled. The only feature
    # difference is whether director/actor metadata participates.
    common_args = dict(limit=args.k, use_diversity=True, use_runtime=False)
    old_ids, _ = rerank_personalized(ids, scores, basic_features, profile_basic, **common_args)
    new_ids, _ = rerank_personalized(ids, scores, extended_features, profile_extended, **common_args)

    titles = {}
    movies_csv = BASE / 'ml_models/data/processed/movies.csv'
    if movies_csv.exists():
        df = pd.read_csv(movies_csv, usecols=['movieId', 'title'])
        titles = dict(zip(df.movieId.astype(int), df.title.astype(str)))

    history_covered = sum(bool(credits.get(int(mid), {}).get('directors')) or
                          bool(credits.get(int(mid), {}).get('actors')) for mid in history[-60:])
    candidate_covered = sum(bool(credits.get(int(mid), {}).get('directors')) or
                            bool(credits.get(int(mid), {}).get('actors')) for mid in ids)

    print('\n--- Metadata coverage ---')
    print('Credits CSV movies:', len(credits))
    print(f'Last 60 history movies with credits: {history_covered}/{min(60, len(history))}')
    print(f'Candidate movies with credits: {candidate_covered}/{len(ids)}')
    print('Director historical pairs:', profile_extended['pair_counts']['director'])
    print('Actor historical pairs:', profile_extended['pair_counts']['actor'])
    print('\n--- SAME CANDIDATES, DIVERSITY-ONLY, NO RUNTIME ---')
    print(f"{'Rank':<5} {'Without director/actor':<46} With director/actor")
    print('-' * 105)
    for i, (a, b) in enumerate(zip(old_ids, new_ids), 1):
        a_title = titles.get(a, str(a))[:44]
        b_title = titles.get(b, str(b))[:44]
        marker = ' *' if a != b else ''
        print(f'{i:<5} {a_title:<46} {b_title}{marker}')

    changed = sum(a != b for a, b in zip(old_ids, new_ids))
    print(f'\nRanks changed: {changed}/{args.k}')
    if profile_extended['pair_counts']['director'] == 0 and profile_extended['pair_counts']['actor'] == 0:
        print('WARNING: No historical director/actor pairs! The test is inconclusive.')
    elif candidate_covered < 2:
        print('WARNING: Fewer than two candidates have credits; comparison is inconclusive.')
    elif changed == 0:
        print('No top-k rank change for this user. Try more metadata or more users;')
        print('a zero change here does not prove the new features are useless.')
    else:
        print('At least one rank changed when only director/actor metadata was added.')
        print('This is a local diagnostic, not statistical significance evidence.')


if __name__ == '__main__':
    main()
