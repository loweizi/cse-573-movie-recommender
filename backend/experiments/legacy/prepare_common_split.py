"""Create shared chronological train/validation/test splits for CSE 573.

Run from backend/: python prepare_common_split.py
Does not modify existing processed datasets or model checkpoints.
"""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT.parent / 'data/raw/ml-20m/ratings.csv'
PROCESSED = ROOT / 'ml_models/data/processed'
OUT = ROOT / 'ml_models/data/evaluation'
MIN_INTERACTIONS = 4


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    users = set(pd.read_csv(PROCESSED / 'train.csv', usecols=['userId'])['userId'].astype(int))
    catalog = set(pd.read_csv(PROCESSED / 'movies.csv', usecols=['movieId'])['movieId'].astype(int))
    chunks = []
    for chunk in pd.read_csv(RAW, usecols=['userId', 'movieId', 'rating', 'timestamp'], chunksize=500_000):
        subset = chunk[chunk['userId'].isin(users) & chunk['movieId'].isin(catalog)]
        if not subset.empty:
            chunks.append(subset.copy())
    if not chunks:
        raise RuntimeError('No ratings found for the selected cohort and catalog')
    ratings = pd.concat(chunks, ignore_index=True)
    ratings = ratings.sort_values(['userId', 'timestamp', 'movieId'], kind='stable')
    # One interaction per user/movie; keep the most recent rating for repeated events.
    ratings = ratings.drop_duplicates(['userId', 'movieId'], keep='last')
    ratings = ratings.sort_values(['userId', 'timestamp', 'movieId'], kind='stable')
    counts = ratings.groupby('userId')['movieId'].transform('size')
    ratings = ratings[counts >= MIN_INTERACTIONS].copy()
    if ratings.empty:
        raise RuntimeError('No users with enough interactions')
    positions = ratings.groupby('userId').cumcount()
    lengths = ratings.groupby('userId')['movieId'].transform('size')
    train = ratings[positions < lengths - 2]
    validation = ratings[positions == lengths - 2]
    test = ratings[positions == lengths - 1]
    for name, frame in [('train', train), ('validation', validation), ('test', test)]:
        frame.to_csv(OUT / f'{name}.csv', index=False)
    assert len(train) + len(validation) + len(test) == len(ratings)
    assert train.userId.nunique() == validation.userId.nunique() == test.userId.nunique()
    assert not (set(zip(train.userId, train.movieId)) & set(zip(test.userId, test.movieId)))
    # Test items not present in training cannot be predicted by a train-only ItemKNN.
    train_catalog = set(train.movieId)
    test_coverage = test.movieId.isin(train_catalog)
    stats = {
        'users': int(train.userId.nunique()),
        'train_interactions': len(train),
        'validation_interactions': len(validation),
        'test_interactions': len(test),
        'train_movies': len(train_catalog),
        'test_items_in_train_catalog': int(test_coverage.sum()),
        'test_items_cold_start': int((~test_coverage).sum()),
        'user_cohort': 'users from existing processed/train.csv',
        'sequence_order': 'timestamp then movieId (tie-breaker)',
        'deduplication': 'latest rating per user/movie',
    }
    (OUT / 'split_metadata.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(json.dumps(stats, indent=2))
    print('Saved to:', OUT)


if __name__ == '__main__':
    main()
