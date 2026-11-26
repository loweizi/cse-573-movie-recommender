"""Fetch TMDb cast/director metadata for MovieLens IDs. Resumable.
Run from backend/: python experiments/build_movie_credits.py --limit 100
Requires TMDB_API_KEY in backend/.env. No credentials are written to CSV.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from ml_models.movie_credits import extract_credits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=100, help='Maximum new movies per run; 0 for all')
    parser.add_argument('--output', type=Path, default=BASE / 'ml_models/data/processed/movie_credits.csv')
    args = parser.parse_args()
    load_dotenv(BASE / '.env')
    key = os.getenv('TMDB_API_KEY')
    if not key:
        parser.error('Set TMDB_API_KEY in backend/.env (do not commit the key)')
    links = pd.read_csv(BASE / 'ml_models/data/processed/links.csv').dropna(subset=['tmdbId'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.output.exists():
        with args.output.open(newline='', encoding='utf-8') as f:
            done = {int(r['movieId']) for r in csv.DictReader(f)}
    count = 0
    with requests.Session() as session, args.output.open('a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['movieId', 'directors', 'actors'])
        if handle.tell() == 0:
            writer.writeheader()
        for row in links.itertuples(index=False):
            mid = int(row.movieId)
            if mid in done:
                continue
            try:
                response = session.get(f'https://api.themoviedb.org/3/movie/{int(row.tmdbId)}',
                                       params={'api_key': key, 'append_to_response': 'credits'}, timeout=20)
                if response.status_code == 429:
                    time.sleep(int(response.headers.get('Retry-After', '5')))
                    continue
                if response.status_code != 200:
                    continue
                credit = extract_credits(response.json())
                writer.writerow({'movieId': mid,
                                 'directors': '|'.join(map(str, sorted(credit['directors']))),
                                 'actors': '|'.join(map(str, sorted(credit['actors'])))})
                handle.flush()
                count += 1
                if args.limit and count >= args.limit:
                    break
                time.sleep(0.1)
            except requests.RequestException as exc:
                print(f'Skipping {mid}: {exc}')
    print(f'Saved {count} new movies to {args.output}')


if __name__ == '__main__':
    main()
