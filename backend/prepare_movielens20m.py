#!/usr/bin/env python3
"""Prepare MovieLens 20M data, fit ItemKNN, and build a GraphRAG-compatible KG."""
import argparse
import pickle
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent
REPO_DIR = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))

from ml_models.config import KG_DIR, MODELS_DIR, PROCESSED_DATA_DIR
from ml_models.itemknn import ItemKNN


def save_pickle_atomic(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    try:
        with temp.open('wb') as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        if temp.stat().st_size == 0:
            raise RuntimeError(f'No bytes written to {temp}')
        temp.replace(path)
        with path.open('rb') as f:
            if not f.read(32):
                raise RuntimeError(f'Cannot read newly saved {path}')
    finally:
        if temp.exists():
            temp.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=REPO_DIR / 'data/raw/ml-20m')
    parser.add_argument('--users', type=int, default=5000)
    parser.add_argument('--movies', type=int, default=5000)
    parser.add_argument('--test-fraction', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    if not 0 < args.test_fraction < 1:
        parser.error('--test-fraction must be between 0 and 1')
    for filename in ('ratings.csv', 'movies.csv', 'tags.csv'):
        if not (args.data_dir / filename).is_file():
            parser.error(f'Missing {args.data_dir / filename}')

    print('Reading MovieLens 20M ratings (this can take a minute)...', flush=True)
    ratings = pd.read_csv(args.data_dir / 'ratings.csv', usecols=['userId', 'movieId', 'rating', 'timestamp'],
                          dtype={'userId': 'int32', 'movieId': 'int32', 'rating': 'float32', 'timestamp': 'int64'})
    # Sample users independently of ratings and choose popular movies using only sampled users.
    user_counts = ratings.groupby('userId').size()
    eligible = user_counts[user_counts >= 20].index.to_numpy()
    rng = np.random.default_rng(args.seed)
    chosen_users = rng.choice(eligible, size=min(args.users, len(eligible)), replace=False)
    ratings = ratings[ratings.userId.isin(chosen_users)].copy()
    movie_counts = ratings.groupby('movieId').size().sort_values(ascending=False)
    chosen_movies = movie_counts.head(args.movies).index
    ratings = ratings[ratings.movieId.isin(chosen_movies)].copy()
    print(f'Selected {ratings.userId.nunique():,} users, {ratings.movieId.nunique():,} movies, '
          f'{len(ratings):,} ratings', flush=True)

    # Per-user chronological split; prevents held-out ratings from entering user histories.
    ratings.sort_values(['userId', 'timestamp', 'movieId'], inplace=True)
    rank = ratings.groupby('userId').cumcount()
    count = ratings.groupby('userId')['userId'].transform('size')
    test_count = np.maximum(1, np.floor(count * args.test_fraction).astype('int64'))
    test_mask = (count >= 2) & (rank >= count - test_count)
    train = ratings.loc[~test_mask, ['userId', 'movieId', 'rating']].copy()
    test = ratings.loc[test_mask, ['userId', 'movieId', 'rating']].copy()
    print(f'Train: {len(train):,}; test: {len(test):,}', flush=True)

    print('Training ItemKNN...', flush=True)
    model = ItemKNN(k=20)
    model.fit(train)
    save_pickle_atomic(model, MODELS_DIR / 'itemknn.pkl')
    print(f'Saved {MODELS_DIR / "itemknn.pkl"}', flush=True)

    histories = train.groupby('userId', sort=False)['movieId'].apply(lambda x: [int(v) for v in x]).to_dict()
    histories = {int(k): v for k, v in histories.items()}
    user_history_data = {
        "train": histories
    }

    save_pickle_atomic(
        user_history_data,
        PROCESSED_DATA_DIR / "user_history.pkl"
    )

    print(
        f'Saved {PROCESSED_DATA_DIR / "user_history.pkl"}',
        flush=True
    )

    movies = pd.read_csv(args.data_dir / 'movies.csv')
    movies = movies[movies.movieId.isin(model.item_ids)].copy()
    movies.to_csv(PROCESSED_DATA_DIR / 'movies.csv', index=False)
    train.to_csv(PROCESSED_DATA_DIR / 'train.csv', index=False)
    test.to_csv(PROCESSED_DATA_DIR / 'test.csv', index=False)

    print('Building movie knowledge graph...', flush=True)
    graph = nx.Graph()
    for row in movies.itertuples(index=False):
        movie_id = int(row.movieId)
        node = f'movie_{movie_id}'
        graph.add_node(node, type='movie', movie_id=movie_id, title=str(row.title))
        genres = str(row.genres)
        if genres and genres != '(no genres listed)':
            for genre in genres.split('|'):
                gnode = f'genre_{genre}'
                graph.add_node(gnode, type='genre', name=genre)
                graph.add_edge(node, gnode, relation='HAS_GENRE')
        import re
        match = re.search(r'\((\d{4})\)\s*$', str(row.title))
        if match:
            decade = (int(match.group(1)) // 10) * 10
            dnode = f'decade_{decade}'
            graph.add_node(dnode, type='decade', decade=decade)
            graph.add_edge(node, dnode, relation='RELEASED_IN')

    selected_movie_ids = set(int(i) for i in model.item_ids)
    # Limit tags to the most frequent per movie to avoid excessive graph size.
    tag_counts = {}
    for chunk in pd.read_csv(args.data_dir / 'tags.csv', usecols=['movieId', 'tag'], chunksize=200_000):
        chunk = chunk[chunk.movieId.isin(selected_movie_ids)].dropna(subset=['tag'])
        chunk['tag'] = chunk.tag.astype(str).str.strip().str.lower()
        chunk = chunk[chunk.tag.str.len().between(2, 80)]
        for (movie_id, tag), n in chunk.groupby(['movieId', 'tag']).size().items():
            key = (int(movie_id), tag)
            tag_counts[key] = tag_counts.get(key, 0) + int(n)
    by_movie = {}
    for (movie_id, tag), n in tag_counts.items():
        by_movie.setdefault(movie_id, []).append((tag, n))
    for movie_id, entries in by_movie.items():
        for tag, _ in sorted(entries, key=lambda v: (-v[1], v[0]))[:10]:
            tnode = f'tag_{tag}'
            graph.add_node(tnode, type='tag', name=tag)
            graph.add_edge(f'movie_{movie_id}', tnode, relation='HAS_TAG')

    save_pickle_atomic(graph, KG_DIR / 'movie_kg.gpickle')
    print(f'Saved {KG_DIR / "movie_kg.gpickle"}', flush=True)
    print(f'KG: {graph.number_of_nodes():,} nodes, {graph.number_of_edges():,} edges')
    print('All artifacts generated and readable.', flush=True)


if __name__ == '__main__':
    main()
