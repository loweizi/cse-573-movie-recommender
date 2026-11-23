#!/usr/bin/env python3
"""Build leakage-controlled global-time MovieLens 20M evaluation data and KG.
Run from backend/: python prepare_temporal_evaluation.py
Writes only to ml_models/data/temporal_evaluation and ml_models/kg/temporal_evaluation
(or the KG_DIR configured in ml_models.config).
"""
import argparse
import json
import pickle
import re
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from ml_models.config import KG_DIR

ROOT = Path(__file__).resolve().parent
RAW = ROOT.parent / 'data' / 'raw' / 'ml-20m'
DATA_OUT = ROOT / 'ml_models' / 'data' / 'temporal_evaluation'
KG_OUT = KG_DIR / 'temporal_evaluation' / 'movie_kg.gpickle'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--users', type=int, default=5000)
    ap.add_argument('--movies', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--min-train', type=int, default=4)
    args = ap.parse_args()
    if args.users < 1 or args.movies < 1 or args.min_train < 2:
        ap.error('users and movies must be positive; min-train must be >=2')
    for name in ('ratings.csv', 'movies.csv', 'tags.csv'):
        if not (RAW / name).is_file():
            ap.error(f'Missing {RAW / name}')

    print('Reading MovieLens 20M ratings...', flush=True)
    ratings = pd.read_csv(RAW / 'ratings.csv', usecols=['userId','movieId','rating','timestamp'],
                          dtype={'userId':'int32','movieId':'int32','rating':'float32','timestamp':'int64'})
    # Global quantile boundaries are based on interaction timestamps, not row order.
    cutoff_train, cutoff_val = [int(v) for v in np.quantile(ratings.timestamp.to_numpy(), [0.8, 0.9])]
    if cutoff_train >= cutoff_val:
        raise RuntimeError('Timestamp cutoffs are not distinct')
    print('Train cutoff:', pd.to_datetime(cutoff_train, unit='s', utc=True), flush=True)
    print('Validation cutoff:', pd.to_datetime(cutoff_val, unit='s', utc=True), flush=True)

    # Eligibility uses only training-period activity plus whether test data exists.
    pre = ratings[ratings.timestamp <= cutoff_train]
    eligible_train = set(pre.groupby('userId').size().loc[lambda s: s >= args.min_train].index)
    eligible_test = set(ratings.loc[ratings.timestamp > cutoff_val, 'userId'])
    eligible = np.array(sorted(eligible_train & eligible_test), dtype=np.int32)
    if len(eligible) == 0:
        raise RuntimeError('No users have both train and test interactions')
    rng = np.random.default_rng(args.seed)
    users = rng.choice(eligible, size=min(args.users, len(eligible)), replace=False)
    ratings = ratings[ratings.userId.isin(users)].copy()

    # Catalog selection uses ONLY training-period ratings from selected users.
    train_counts = ratings.loc[ratings.timestamp <= cutoff_train].groupby('movieId').size()
    movie_ids = (train_counts.rename('count').reset_index()
                 .sort_values(['count','movieId'], ascending=[False,True], kind='stable')
                 .head(args.movies)['movieId'].astype(int).tolist())
    catalog = set(movie_ids)
    ratings = ratings[ratings.movieId.isin(catalog)].copy()
    # One rating per (user, movie), retaining the most recent. This can remove a
    # training event if the same movie was rated again later, so check eligibility after.
    ratings = ratings.sort_values(['userId','movieId','timestamp'], kind='stable')
    ratings = ratings.drop_duplicates(['userId','movieId'], keep='last')
    train = ratings[ratings.timestamp <= cutoff_train].copy()
    val = ratings[(ratings.timestamp > cutoff_train) & (ratings.timestamp <= cutoff_val)].copy()
    test_pool = ratings[ratings.timestamp > cutoff_val].copy()
    # Only users with enough train interactions and an eligible test target.
    enough_train = set(train.groupby('userId').size().loc[lambda s: s >= args.min_train].index)
    test_users = set(test_pool.userId)
    kept_users = enough_train & test_users
    if not kept_users:
        raise RuntimeError('No users remain after catalog filtering; reduce --min-train')
    train = train[train.userId.isin(kept_users)].copy()
    val = val[val.userId.isin(kept_users)].copy()
    test_pool = test_pool[test_pool.userId.isin(kept_users)].copy()
    # Single test target per user, first eligible event after the validation cutoff.
    test = (test_pool.sort_values(['userId','timestamp','movieId'], kind='stable')
            .groupby('userId', sort=False).head(1).copy())
    # Exclude movies absent from final training data; every test target remains rankable.
    final_catalog = set(train.movieId.astype(int))
    test = test[test.movieId.isin(final_catalog)].copy()
    kept_users = set(test.userId)
    train = train[train.userId.isin(kept_users)].copy()
    val = val[val.userId.isin(kept_users)].copy()
    if test.empty:
        raise RuntimeError('No warm-start test events remain')
    # Recheck catalog after final user filtering. Iteratively remove unrankable targets.
    while True:
        final_catalog = set(train.movieId.astype(int))
        valid = test[test.movieId.isin(final_catalog)]
        if len(valid) == len(test):
            break
        test = valid.copy()
        kept_users = set(test.userId)
        train = train[train.userId.isin(kept_users)].copy()
        val = val[val.userId.isin(kept_users)].copy()
        if test.empty:
            raise RuntimeError('All targets were removed by warm-start filtering')
    final_catalog = set(train.movieId.astype(int))
    val = val[val.movieId.isin(final_catalog)].copy()
    for frame in (train, val, test):
        frame.sort_values(['userId','timestamp','movieId'], inplace=True)
    assert train.timestamp.max() <= cutoff_train
    assert val.empty or ((val.timestamp.min() > cutoff_train) and (val.timestamp.max() <= cutoff_val))
    assert test.timestamp.min() > cutoff_val
    assert set(test.movieId).issubset(set(train.movieId))
    assert set(test.userId) == set(train.userId)
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in [('train',train),('validation',val),('test',test)]:
        frame.to_csv(DATA_OUT / f'{name}.csv', index=False)

    movies = pd.read_csv(RAW / 'movies.csv')
    movies = movies[movies.movieId.isin(final_catalog)].copy()
    movies.to_csv(DATA_OUT / 'movies.csv', index=False)

    print('Building training-time knowledge graph...', flush=True)
    graph = nx.Graph()
    for row in movies.itertuples(index=False):
        mid = int(row.movieId)
        node = f'movie_{mid}'
        graph.add_node(node, type='movie', movie_id=mid, title=str(row.title))
        if pd.notna(row.genres) and row.genres != '(no genres listed)':
            for genre in str(row.genres).split('|'):
                gnode = f'genre_{genre}'
                graph.add_node(gnode, type='genre', name=genre)
                graph.add_edge(node, gnode, relation='HAS_GENRE')
        m = re.search(r'\((\d{4})\)\s*$', str(row.title))
        if m:
            decade = int(m.group(1)) // 10 * 10
            dnode = f'decade_{decade}'
            graph.add_node(dnode, type='decade', decade=decade)
            graph.add_edge(node, dnode, relation='RELEASED_IN')

    tag_counts = {}
    for chunk in pd.read_csv(RAW / 'tags.csv', usecols=['movieId','tag','timestamp'], chunksize=200_000):
        chunk = chunk[(chunk.timestamp <= cutoff_train) & chunk.movieId.isin(final_catalog)]
        chunk = chunk.dropna(subset=['tag']).copy()
        chunk['tag'] = chunk.tag.astype(str).str.strip().str.lower()
        chunk = chunk[chunk.tag.str.len().between(2,80)]
        for (mid, tag), count in chunk.groupby(['movieId','tag']).size().items():
            key = (int(mid), tag)
            tag_counts[key] = tag_counts.get(key, 0) + int(count)
    by_movie = {}
    for (mid, tag), count in tag_counts.items():
        by_movie.setdefault(mid, []).append((tag, count))
    for mid, entries in by_movie.items():
        for tag, _ in sorted(entries, key=lambda x:(-x[1], x[0]))[:10]:
            tnode = f'tag_{tag}'
            graph.add_node(tnode, type='tag', name=tag)
            graph.add_edge(f'movie_{mid}', tnode, relation='HAS_TAG')
    KG_OUT.parent.mkdir(parents=True, exist_ok=True)
    with KG_OUT.open('wb') as f:
        pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)
    meta = {'train_cutoff_unix':cutoff_train, 'validation_cutoff_unix':cutoff_val,
            'train_cutoff_utc':str(pd.to_datetime(cutoff_train,unit='s',utc=True)),
            'validation_cutoff_utc':str(pd.to_datetime(cutoff_val,unit='s',utc=True)),
            'train_interactions':len(train),'validation_interactions':len(val),
            'test_interactions':len(test),'users':train.userId.nunique(),
            'train_movies':len(final_catalog),'kg_nodes':graph.number_of_nodes(),
            'kg_edges':graph.number_of_edges(), 'tag_policy':'tag timestamp <= train cutoff',
            'catalog_policy':'top movies by training-period rating counts among sampled users',
            'test_policy':'first eligible post-validation-cutoff interaction per user; warm-start only',
            'seed':args.seed}
    (DATA_OUT / 'split_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta, indent=2))
    print('Data:', DATA_OUT)
    print('Graph:', KG_OUT)

if __name__ == '__main__':
    main()
