#!/usr/bin/env python3
"""Download MovieLens 20M and rebuild the project's local recommender artifacts.

Run from any working directory: python scripts/setup_models.py
Requires backend/requirements.txt dependencies installed in the active Python environment.
"""
import argparse
import csv
import pickle
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'raw' / 'ml-20m'
URL = 'https://files.grouplens.org/datasets/movielens/ml-20m.zip'
REQUIRED_RAW = ('ratings.csv', 'movies.csv', 'tags.csv')
ARTIFACTS = (
    'backend/ml_models/models/itemknn.pkl',
    'backend/ml_models/data/processed/user_history.pkl',
    'backend/ml_models/data/knowledge_graph/movie_kg.gpickle',
    'backend/ml_models/data/processed/movies.csv',
    'backend/ml_models/data/processed/train.csv',
    'backend/ml_models/data/processed/test.csv',
)


def raw_ready():
    return all((DATA / f).is_file() and (DATA / f).stat().st_size > 0 for f in REQUIRED_RAW)


def download_and_extract():
    if raw_ready():
        print(f'Using existing MovieLens 20M files: {DATA}', flush=True)
        return
    DATA.parent.mkdir(parents=True, exist_ok=True)
    print('Downloading MovieLens 20M (~190 MB compressed)...', flush=True)
    with tempfile.TemporaryDirectory(prefix='movielens-', dir=str(DATA.parent)) as tmp:
        archive = Path(tmp) / 'ml-20m.zip'
        urllib.request.urlretrieve(URL, archive)
        with zipfile.ZipFile(archive) as zf:
            for filename in REQUIRED_RAW:
                member = f'ml-20m/{filename}'
                info = zf.getinfo(member)
                dest = DATA / filename
                dest.parent.mkdir(parents=True, exist_ok=True)
                partial = dest.with_suffix(dest.suffix + '.partial')
                try:
                    with zf.open(info) as source, partial.open('wb') as target:
                        shutil.copyfileobj(source, target)
                    if partial.stat().st_size != info.file_size:
                        raise RuntimeError(f'Incomplete extraction: {filename}')
                    partial.replace(dest)
                finally:
                    partial.unlink(missing_ok=True)
    if not raw_ready():
        raise RuntimeError('MovieLens files missing after extraction')
    print(f'Extracted required files to {DATA}', flush=True)


def validate():
    missing = [str(ROOT / p) for p in ARTIFACTS if not (ROOT / p).is_file() or (ROOT / p).stat().st_size == 0]
    if missing:
        raise RuntimeError('Missing/empty artifacts:\n' + '\n'.join(missing))
    for path in ('backend/ml_models/data/processed/train.csv', 'backend/ml_models/data/processed/test.csv'):
        with (ROOT / path).open(newline='') as f:
            reader = csv.DictReader(f)
            if not {'userId', 'movieId', 'rating'}.issubset(reader.fieldnames or []):
                raise RuntimeError(f'Unexpected columns in {path}')
            if next(reader, None) is None:
                raise RuntimeError(f'No data rows in {path}')
    # Loading pickle is safe only for artifacts generated locally or obtained from trusted sources.
    with (ROOT / 'backend/ml_models/data/processed/user_history.pkl').open('rb') as f:
        history = pickle.load(f)
    if not isinstance(history, dict) or not isinstance(history.get('train'), dict) or not history['train']:
        raise RuntimeError('Invalid user_history.pkl structure')
    print(f'Validated {len(ARTIFACTS)} generated artifacts; {len(history["train"]):,} demo users available.', flush=True)
    for p in ARTIFACTS:
        path = ROOT / p
        print(f'  {p} ({path.stat().st_size / (1024 * 1024):.1f} MiB)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--users', type=int, default=5000)
    parser.add_argument('--movies', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--skip-download', action='store_true', help='Use existing data/raw/ml-20m CSV files')
    parser.add_argument('--check-only', action='store_true', help='Validate existing artifacts without downloading or training')
    args = parser.parse_args()
    if args.check_only:
        validate()
        return
    if args.users <= 0 or args.movies <= 0:
        parser.error('--users and --movies must be positive')
    if args.skip_download:
        if not raw_ready():
            parser.error(f'--skip-download requires ratings.csv, movies.csv, tags.csv in {DATA}')
    else:
        download_and_extract()
    cmd = [sys.executable, str(ROOT / 'backend' / 'prepare_movielens20m.py'),
           '--data-dir', str(DATA), '--users', str(args.users), '--movies', str(args.movies), '--seed', str(args.seed)]
    print('Training with:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    validate()
    print('\nModel setup complete. Start the Flask backend and React frontend as described in SETUP.md.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
