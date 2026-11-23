"""Rank-aware director/actor diversity diagnostic using existing evaluation files.

This does NOT retrain or rerank a model. It re-scores the existing controlled
ablation's actual ranked lists using TMDb credits cached on your computer.

Run from backend (Windows PowerShell):
  python experiments/evaluate_rank_aware_diversity.py

Metric: for each pair of positions i < j, calculate Jaccard distance between
TMDb directors/actors (1 - overlap/union), weighted by
  [1/log2(i+2)] * [1/log2(j+2)]
Then divide by the total weights of PAIRS WITH KNOWN metadata.

Higher = more distinct people earlier in the ranked list, all else equal.
This is a diagnostic, not a guarantee of improved recommendations.
We use exactly the already-computed movie lists, without changing weights.
Missing metadata is excluded, never counted as diversity; reported coverage.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from ml_models.movie_credits import load_credits
from ml_models.preference_learner import similarity

DEFAULT_DETAILS = (
    BACKEND / 'ml_models' / 'evaluation' / 'director_actor_batch' /
    'director_actor_details_u20_p40_s42_controlled_w0p1.csv'
)
DEFAULT_CREDITS = BACKEND / 'ml_models' / 'data' / 'processed' / 'movie_credits.csv'
DEFAULT_OUT = BACKEND / 'ml_models' / 'evaluation' / 'director_actor_batch'


def parse_movies(raw):
    if pd.isna(raw):
        return []
    return [int(part) for part in str(raw).split('|') if part.strip()]


def rank_aware_ild(movies, credits, attribute):
    """Pairwise rank-discounted ILD; only compares observed metadata pairs."""
    numerator = denominator = 0.0
    observed = 0
    for i, first in enumerate(movies):
        for j in range(i + 1, len(movies)):
            sim = similarity(credits.get(first, {}), credits.get(movies[j], {}), attribute)
            if sim is None:
                continue
            weight = 1.0 / (math.log2(i + 2) * math.log2(j + 2))
            numerator += weight * (1.0 - float(sim))
            denominator += weight
            observed += 1
    total_pairs = len(movies) * (len(movies) - 1) // 2
    return (numerator / denominator if denominator else float('nan'),
            observed / total_pairs if total_pairs else float('nan'))


def holm(pvals):
    adjusted = [float('nan')] * len(pvals)
    order = [i for i in sorted(range(len(pvals)), key=lambda i: pvals[i] if np.isfinite(pvals[i]) else np.inf)
             if np.isfinite(pvals[i])]
    largest = 0.0
    for pos, i in enumerate(order):
        largest = max(largest, (len(order) - pos) * pvals[i])
        adjusted[i] = min(1.0, largest)
    return adjusted


def build_summary(details):
    summaries = []
    for (k, attribute), part in details.groupby(['k', 'attribute'], sort=True):
        a = part['old_rank_ild'].to_numpy(dtype=float)
        b = part['new_rank_ild'].to_numpy(dtype=float)
        valid = np.isfinite(a) & np.isfinite(b)
        a, b = a[valid], b[valid]
        delta = b - a
        p = float('nan')
        if len(delta) >= 10:
            if np.all(np.abs(delta) < 1e-12):
                p = 1.0
            else:
                try:
                    p = float(wilcoxon(delta, alternative='two-sided', zero_method='wilcox').pvalue)
                except ValueError:
                    p = float('nan')
        summaries.append(dict(
            k=int(k), attribute=attribute, users=len(delta),
            without=float(np.mean(a)) if len(a) else float('nan'),
            with_director_actor=float(np.mean(b)) if len(b) else float('nan'),
            mean_delta=float(np.mean(delta)) if len(delta) else float('nan'),
            users_improved=int((delta > 1e-10).sum()),
            users_worsened=int((delta < -1e-10).sum()),
            users_unchanged=int((np.abs(delta) <= 1e-10).sum()),
            mean_pair_coverage=float(part[['old_pair_coverage', 'new_pair_coverage']].mean().mean()),
            p_raw=p,
        ))
    adjusted = holm([r['p_raw'] for r in summaries])
    for r, p in zip(summaries, adjusted):
        r['p_holm'] = p
        r['significant_holm_0_05'] = bool(np.isfinite(p) and p < 0.05)
    return pd.DataFrame(summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--details', type=Path, default=DEFAULT_DETAILS)
    parser.add_argument('--credits', type=Path, default=DEFAULT_CREDITS)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    for label, path in [('Details', args.details), ('Credits', args.credits)]:
        if not path.is_file():
            parser.error(f'{label} file not found: {path}')
    df = pd.read_csv(args.details)
    required = {'user_id', 'k', 'old_movies', 'new_movies'}
    if missing := required - set(df.columns):
        parser.error(f'Details file missing columns: {sorted(missing)}')
    credits = load_credits(args.credits)
    print(f'Loaded {len(df)} ranked-list comparisons and {len(credits)} credited movies.', flush=True)
    results = []
    for row in df.itertuples(index=False):
        old, new = parse_movies(row.old_movies), parse_movies(row.new_movies)
        k = int(row.k)
        if len(old) != k or len(new) != k:
            parser.error(f'Unexpected list length for user {row.user_id}, k={k}: '
                         f'old={len(old)}, new={len(new)}')
        for attribute in ('director', 'actor'):
            old_value, old_cov = rank_aware_ild(old, credits, attribute)
            new_value, new_cov = rank_aware_ild(new, credits, attribute)
            results.append({
                'user_id': int(row.user_id), 'k': k, 'attribute': attribute,
                'rank_positions_changed': int(getattr(row, 'rank_positions_changed', 0)),
                'new_topk_items': int(getattr(row, 'new_topk_items', 0)),
                'old_rank_ild': old_value, 'new_rank_ild': new_value,
                'delta': new_value - old_value,
                'old_pair_coverage': old_cov, 'new_pair_coverage': new_cov,
            })
    detailed = pd.DataFrame(results)
    summary = build_summary(detailed)
    args.out.mkdir(parents=True, exist_ok=True)
    details_out = args.out / 'director_actor_rank_aware_details_controlled_u20.csv'
    summary_out = args.out / 'director_actor_rank_aware_summary_controlled_u20.csv'
    detailed.to_csv(details_out, index=False)
    summary.to_csv(summary_out, index=False)
    print('\n--- RANK-AWARE DIVERSITY (With minus Without) ---')
    print(summary.to_string(index=False, float_format=lambda n: f'{n:.6f}'))
    print(f'\nSaved details: {details_out}\nSaved summary: {summary_out}')
    print('IMPORTANT: This only diagnoses position-weighted diversity for the same controlled')
    print('experiment. It does not demonstrate improved recommendation relevance, and')
    print('the held-out test data should not be used to tune hyperparameters.')


if __name__ == '__main__':
    main()
