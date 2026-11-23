"""Controlled, paired Director/Actor re-ranking ablation for the local demo.

Place in backend/experiments and run from backend/:
    python experiments/evaluate_director_actor_batch.py --users 5 --ks 10 20 --pool 40 --fetch-credits
    python experiments/evaluate_director_actor_batch.py --users 20 --ks 10 20 --pool 40 --fetch-credits

Both arms use identical Hybrid candidates/base scores and turn runtime OFF.
The three original attribute weights are FIXED identically in both arms at 1/3.
The new arm adds director and actor as separate penalty contributions with
--extra-weight each (default 0.10). Thus changes can only come from the
added metadata penalties, not dilution of existing attribute weights.
The added weight is exploratory, not tuned on the held-out test ratings.

NDCG, recall and precision use positive test.csv ratings (>= 3.5) withheld
by the local per-user chronological split. These results are NOT the project's
separate global-cutoff temporal benchmark and should not be mixed with it.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from ml_models.diversity_reranker import rerank_personalized
from ml_models.movie_credits import extract_credits, load_credits
from ml_models.preference_learner import learn_preferences, similarity

METRICS = ('ndcg', 'recall', 'precision', 'genre_ild', 'tag_ild',
           'decade_ild', 'director_ild', 'actor_ild')
ATTRIBUTES = ('genre', 'tag', 'decade', 'director', 'actor')


def liked_history(history, ratings, max_movies=60):
    """Exactly mirror positive-history selection in learn_preferences()."""
    result = []
    for raw in reversed(list(history)):
        movie = int(raw)
        if ratings and (movie not in ratings or ratings[movie] < 3.5):
            continue
        result.append(movie)
        if len(result) >= max_movies:
            break
    return result


def positive_test_targets(frame):
    positive = frame[frame['rating'] >= 3.5]
    return {int(uid): set(int(mid) for mid in group.movieId)
            for uid, group in positive.groupby('userId')}


def ild(movie_ids, features, attribute):
    sims = []
    for i, first in enumerate(movie_ids):
        for second in movie_ids[i + 1:]:
            score = similarity(features.get(int(first), {}),
                               features.get(int(second), {}), attribute)
            if score is not None:
                sims.append(1.0 - float(score))
    return float(np.mean(sims)) if sims else np.nan


def ranking_metrics(ids, positives, k):
    shown = list(map(int, ids[:k]))
    found = [1 if mid in positives else 0 for mid in shown]
    hits = sum(found)
    dcg = sum(hit / math.log2(i + 2) for i, hit in enumerate(found))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(positives), k)))
    return dict(ndcg=dcg / ideal if ideal else 0.0,
                recall=hits / len(positives) if positives else 0.0,
                precision=hits / k)


def coverage(movie_ids, credit_rows, attribute):
    ids = list(movie_ids)
    if not ids:
        return 0.0
    key = 'directors' if attribute == 'director' else 'actors'
    return sum(bool(credit_rows.get(int(mid), {}).get(key)) for mid in ids) / len(ids)


def fetch_missing_movie_credits(movie_ids, csv_path, tmdb_ids, api_key, session,
                                cached, fetch_limit=None):
    """Resumable TMDb downloads, appending only uncached movies; no new key logged."""
    import requests
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = 0
    failures = 0
    attempted = 0
    remaining = [mid for mid in dict.fromkeys(map(int, movie_ids)) if mid not in cached]
    if remaining:
        print(f'  Credits missing for {len(remaining)} targeted movies.', flush=True)
    with csv_path.open('a', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['movieId', 'directors', 'actors'])
        if stream.tell() == 0:
            writer.writeheader()
        for mid in remaining:
            if fetch_limit is not None and attempted >= fetch_limit:
                break
            attempted += 1
            tmdb = tmdb_ids.get(mid)
            if not tmdb:
                failures += 1
                continue
            response = None
            for retry in range(4):
                try:
                    response = session.get(
                        f'https://api.themoviedb.org/3/movie/{int(tmdb)}',
                        params={'api_key': api_key, 'append_to_response': 'credits'}, timeout=25)
                    if response.status_code in (401, 403):
                        raise RuntimeError('TMDb rejected the API key (401/403). Check backend/.env.')
                    if response.status_code == 429:
                        try:
                            delay = min(max(float(response.headers.get('Retry-After', '5')), 1), 30)
                        except ValueError:
                            delay = 5.0
                        print(f'  TMDb rate limit; waiting {delay:.0f}s...', flush=True)
                        time.sleep(delay)
                        continue
                    if 500 <= response.status_code <= 599:
                        time.sleep(min(2 ** retry, 8))
                        continue
                    break
                except requests.RequestException:
                    if retry < 3:
                        time.sleep(min(2 ** retry, 8))
            if response is None or response.status_code != 200:
                failures += 1
                continue
            attrs = extract_credits(response.json())
            writer.writerow({'movieId': mid,
                             'directors': '|'.join(map(str, sorted(attrs['directors']))),
                             'actors': '|'.join(map(str, sorted(attrs['actors'])))})
            stream.flush()
            cached[mid] = attrs
            new += 1
            if new % 25 == 0:
                print(f'  Fetched {new} new credit records...', flush=True)
            time.sleep(0.1)
    if attempted:
        print(f'  Fetched {new}; failed/unmapped {failures}; still uncached '
              f'{sum(mid not in cached for mid in remaining)}.', flush=True)
    return attempted


def holm_adjust(p_values):
    """Holm familywise adjustment for finite exploratory p-values."""
    result = [np.nan] * len(p_values)
    order = sorted([i for i, p in enumerate(p_values) if np.isfinite(p)],
                   key=lambda i: p_values[i])
    largest = 0.0
    for index, i in enumerate(order):
        largest = max(largest, (len(order) - index) * p_values[i])
        result[i] = min(1.0, largest)
    return result


def summaries(detail, k_values):
    rows = []
    for k in k_values:
        frame = detail[detail['k'] == k]
        for metric in METRICS:
            old = frame[f'old_{metric}'].to_numpy(dtype=float)
            new = frame[f'new_{metric}'].to_numpy(dtype=float)
            valid = np.isfinite(old) & np.isfinite(new)
            diffs = new[valid] - old[valid]
            n = int(valid.sum())
            p = np.nan
            if n >= 10:
                if np.all(np.abs(diffs) < 1e-12):
                    p = 1.0
                else:
                    try:
                        p = float(wilcoxon(diffs, zero_method='wilcox', alternative='two-sided').pvalue)
                    except ValueError:
                        p = np.nan
            rows.append(dict(k=k, metric=metric, paired_users=n,
                             without=float(np.mean(old[valid])) if n else np.nan,
                             with_director_actor=float(np.mean(new[valid])) if n else np.nan,
                             mean_delta=float(np.mean(diffs)) if n else np.nan,
                             p_raw=p))
    adjusted = holm_adjust([r['p_raw'] for r in rows])
    for row, p in zip(rows, adjusted):
        row['p_holm'] = p
        row['significant_holm_0_05'] = bool(np.isfinite(p) and p < 0.05)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--users', type=int, default=5, help='Number of users (start with 5, later 20+)')
    ap.add_argument('--pool', type=int, default=40)
    ap.add_argument('--ks', nargs='+', type=int, default=[10, 20], help='Top-K cutoffs')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--extra-weight', type=float, default=0.10, help='Extra director AND actor penalty weight; default .10 each')
    ap.add_argument('--fetch-credits', action='store_true', help='Use TMDb to fill missing credit metadata')
    ap.add_argument('--max-fetch', type=int, default=None, help='Limit new API requests per run; rerun to resume')
    ap.add_argument('--min-coverage', type=float, default=0.9, help='Min director AND actor history/candidate coverage per user')
    ap.add_argument('--credits', type=Path, default=BACKEND / 'ml_models/data/processed/movie_credits.csv')
    ap.add_argument('--out', type=Path, default=BACKEND / 'ml_models/evaluation/director_actor_batch')
    args = ap.parse_args()
    ks = sorted(set(args.ks))
    if args.users < 1 or args.pool < max(ks) or min(ks) < 1:
        ap.error('--users must be >=1 and require 1 <= each K <= pool')
    if not 0 < args.min_coverage <= 1:
        ap.error('--min-coverage must be between 0 and 1')
    if args.max_fetch is not None and args.max_fetch < 1:
        ap.error('--max-fetch must be >= 1')
    if args.extra_weight < 0:
        ap.error('--extra-weight must be >= 0')

    processed = BACKEND / 'ml_models/data/processed'
    for filename in ('train.csv', 'test.csv'):
        if not (processed / filename).exists():
            ap.error(f'Missing {processed / filename}. Run the local model setup first.')

    test = pd.read_csv(processed / 'test.csv', usecols=['userId', 'movieId', 'rating'])
    positives = positive_test_targets(test)
    from recommender_service import RecommendationEngine
    print('Loading local models (once)...', flush=True)
    engine = RecommendationEngine(str(BACKEND / 'ml_models'))
    engine._ensure_resources()
    histories = engine.user_history.get('train', {})
    eligible = sorted(uid for uid in positives
                      if uid in histories and uid in engine.itemknn_model.user_to_idx
                      and len(histories[uid]) >= 10)
    if not eligible:
        ap.error('No eligible users with held-out positive ratings and model history.')
    selected = np.random.default_rng(args.seed).permutation(eligible)[:args.users]
    print(f'Selected {len(selected)} users from {len(eligible)} eligible '
          f'(seed={args.seed}, first N are stable when increasing --users).', flush=True)

    session = None
    key = None
    if args.fetch_credits:
        import requests
        from dotenv import load_dotenv
        load_dotenv(BACKEND / '.env')
        key = os.getenv('TMDB_API_KEY')
        if not key or key == 'PUT_YOUR_API_KEY_HERE':
            ap.error('Set TMDB_API_KEY in backend/.env; never paste it into chat.')
        session = requests.Session()

    credits = load_credits(args.credits) if args.credits.exists() else {}
    print(f'Credits CSV currently covers {len(credits)} movies.', flush=True)
    basic_features = engine.graph_model.movie_features
    rows = []
    skipped = []
    api_requests = 0
    try:
        for ix, user in enumerate(selected, 1):
            uid = int(user)
            history = histories[uid]
            ratings = engine.user_ratings.get(uid, {})
            liked = liked_history(history, ratings)
            print(f'User {ix}/{len(selected)}: MovieLens {uid}, {len(liked)} positive '
                  'history items; generating Hybrid candidates...', flush=True)
            ids, scores = engine.hybrid_model.recommend(uid, history, n=args.pool, exclude_seen=True)
            ids, scores = [int(v) for v in ids], [float(v) for v in scores]
            if len(ids) < max(ks) or len(ids) != len(set(ids)):
                skipped.append((uid, 'insufficient or duplicate Hybrid candidates'))
                continue
            targets = list(dict.fromkeys(liked + ids))
            if args.fetch_credits:
                remaining_budget = (args.max_fetch - api_requests) if args.max_fetch else None
                if remaining_budget is None or remaining_budget > 0:
                    api_requests += fetch_missing_movie_credits(
                        targets, args.credits, engine.ml_to_tmdb, key, session,
                        credits, fetch_limit=remaining_budget)
            cover = {f'{attribute}_{where}_coverage': coverage(
                mids, credits, attribute)
                     for attribute in ('director', 'actor')
                     for where, mids in (('history', liked), ('candidates', ids))}
            if min(cover.values()) < args.min_coverage:
                print('  Insufficient metadata coverage: ' + ', '.join(
                    f'{label}={value:.0%}' for label, value in cover.items()), flush=True)
                skipped.append((uid, 'credits coverage below threshold'))
                continue

            # Overlay new credit fields without mutating the original graph features.
            enhanced_features = dict(basic_features)
            for movie in targets:
                if movie in credits and movie in basic_features:
                    enhanced_features[movie] = {**basic_features[movie], **credits[movie]}
            profile_old = learn_preferences(history, basic_features, ratings=ratings)
            profile_new = learn_preferences(history, enhanced_features, ratings=ratings)
            if (profile_new['pair_counts']['director'] == 0 or
                    profile_new['pair_counts']['actor'] == 0):
                skipped.append((uid, 'not enough observed director/actor pairs'))
                continue

            # Controlled ablation: preserve the *same* genre/tag/decade
            # contributions across arms. Add only actual director/actor
            # penalties (which are zero for unrelated people).
            core_attributes = ('genre', 'tag', 'decade')
            original_weights = {
                attr: 1.0 / len(core_attributes)
                for attr in core_attributes
            }
            extended_weights = {
                **original_weights,
                'director': args.extra_weight,
                'actor': args.extra_weight,
            }
            old_ids, _ = rerank_personalized(ids, scores, basic_features,
                                             profile_old, limit=max(ks),
                                             attribute_weights=original_weights,
                                             use_diversity=True, use_runtime=False)
            new_ids, _ = rerank_personalized(ids, scores, enhanced_features,
                                             profile_new, limit=max(ks),
                                             attribute_weights=extended_weights,
                                             use_diversity=True, use_runtime=False)
            for k in ks:
                old_top = old_ids[:k]
                new_top = new_ids[:k]
                relevant = positives[uid]
                old_metrics = ranking_metrics(old_top, relevant, k)
                new_metrics = ranking_metrics(new_top, relevant, k)
                for attribute in ATTRIBUTES:
                    old_metrics[f'{attribute}_ild'] = ild(old_top, enhanced_features, attribute)
                    new_metrics[f'{attribute}_ild'] = ild(new_top, enhanced_features, attribute)
                rows.append(dict(user_id=uid, k=k,
                                 history_positive_movies=len(liked),
                                 heldout_positive_movies=len(relevant),
                                 candidate_pool=len(ids),
                                 rank_positions_changed=sum(x != y for x, y in zip(old_top, new_top)),
                                 new_topk_items=len(set(new_top) - set(old_top)),
                                 old_movies='|'.join(map(str, old_top)),
                                 new_movies='|'.join(map(str, new_top)),
                                 director_history_pairs=profile_new['pair_counts']['director'],
                                 actor_history_pairs=profile_new['pair_counts']['actor'],
                                 **cover,
                                 **{f'old_{m}': old_metrics[m] for m in METRICS},
                                 **{f'new_{m}': new_metrics[m] for m in METRICS}))
            print('  Done. Rank changes: ' + ', '.join(
                f'@{k}: {sum(a != b for a, b in zip(old_ids[:k], new_ids[:k]))}/{k}'
                for k in ks), flush=True)
    finally:
        if session is not None:
            session.close()

    args.out.mkdir(parents=True, exist_ok=True)
    suffix = f'u{args.users}_p{args.pool}_s{args.seed}_controlled_w{str(args.extra_weight).replace(".","p")}'
    details_path = args.out / f'director_actor_details_{suffix}.csv'
    summary_path = args.out / f'director_actor_summary_{suffix}.csv'
    notes_path = args.out / f'director_actor_notes_{suffix}.json'
    summary = pd.DataFrame()
    if rows:
        details = pd.DataFrame(rows)
        summary = summaries(details, ks)
        details.to_csv(details_path, index=False)
        summary.to_csv(summary_path, index=False)
    notes = dict(users_requested=args.users, users_selected=list(map(int, selected)),
                 users_evaluated=len(set(row['user_id'] for row in rows)),
                 users_skipped=[{'user_id': uid, 'reason': reason} for uid, reason in skipped],
                 seed=args.seed, pool=args.pool, ks=ks, min_metadata_coverage=args.min_coverage,
                 api_requests_this_run=api_requests,
                 data_split='local per-user chronological train/test from prepare_movielens20m.py',
                 metric_note='NDCG/Recall/Precision use held-out ratings >=3.5; ' 
                             'scores based on identical 40 (or --pool) candidate lists',
                 comparison='Controlled weights: original genre/tag/decade 1/3 each in BOTH arms; only new arm has director/actor extra penalties; runtime off',
                 extra_director_weight=args.extra_weight, extra_actor_weight=args.extra_weight,
                 caveat='Weights were fixed BEFORE this run, not tuned using test labels; this is an exploratory local demo split; '
                        'metadata coverage filter may select a non-representative subset; '
                        'Holm-adjusted p-values, only computed with >=10 paired users',
                 results_ready=bool(rows))
    notes_path.write_text(json.dumps(notes, indent=2), encoding='utf-8')
    print('\n--- BATCH RESULT ---')
    print(f'Evaluated {notes["users_evaluated"]}/{len(selected)} users; '
          f'skipped {len(skipped)}.', flush=True)
    if rows:
        changes = pd.DataFrame(rows).groupby('k').agg(
            mean_positions_changed=('rank_positions_changed', 'mean'),
            users_with_changes=('rank_positions_changed', lambda x: int((x > 0).sum())),
            users=('user_id', 'count'))
        print('\nRank-change diagnostic:\n' + changes.to_string(), flush=True)
        print('\nPaired metric summary (With minus Without):\n' + summary.to_string(index=False), flush=True)
        print(f'\nSaved details: {details_path}\nSaved summary: {summary_path}', flush=True)
    else:
        print('No users met the metadata threshold. Run again with --fetch-credits '
              '(it resumes cached downloads) and review the coverage output.', flush=True)
    print(f'Saved notes: {notes_path}', flush=True)


if __name__ == '__main__':
    main()
