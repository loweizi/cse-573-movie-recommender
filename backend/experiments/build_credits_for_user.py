r"""Fill the TMDb credits CSV for a specific user's training history and Hybrid candidates.

Place in backend/experiments and run from backend/:
    python .\experiments\build_credits_for_user.py --user 71 --pool 40

Requires an existing MovieLens/ItemKNN/Hybrid model setup and TMDB_API_KEY in
backend/.env. Uses MovieLens movieId -> TMDb ID mappings from links.csv.
It appends only previously missing MovieLens movies to movie_credits.csv.
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from ml_models.movie_credits import extract_credits, load_credits
from recommender_service import RecommendationEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--user', type=int, default=71, help='MovieLens user ID')
    parser.add_argument('--pool', type=int, default=40,
                        help='Number of Hybrid candidates to fetch metadata for')
    parser.add_argument('--output', type=Path, default=BACKEND / 'ml_models/data/processed/movie_credits.csv')
    args = parser.parse_args()
    if args.pool <= 0:
        parser.error('--pool must be positive')

    load_dotenv(BACKEND / '.env')
    api_key = os.getenv('TMDB_API_KEY')
    if not api_key or api_key == 'PUT_YOUR_API_KEY_HERE':
        parser.error('Please set a valid TMDB_API_KEY in backend/.env (do not share it).')

    print('Loading local models and training history...', flush=True)
    engine = RecommendationEngine(str(BACKEND / 'ml_models'))
    engine._ensure_resources()
    history = engine.user_history.get('train', {}).get(args.user)
    if not history:
        parser.error(f'No training history found for MovieLens user {args.user}')
    if args.user not in engine.itemknn_model.user_to_idx:
        parser.error(f'User {args.user} not found in ItemKNN model')

    print(f'Generating {args.pool} Hybrid candidates for user {args.user}...', flush=True)
    candidates, _ = engine.hybrid_model.recommend(
        args.user, history, n=args.pool, exclude_seen=True
    )
    # The preference learner considers at most 60 recent positively-rated movies.
    # Downloading the last 60 (including less-positive ones) is conservative.
    history_ids = [int(mid) for mid in history[-60:]]
    candidate_ids = [int(mid) for mid in candidates]
    prioritized = list(dict.fromkeys(history_ids + candidate_ids))

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    already = load_credits(output) if output.exists() else {}
    missing = [mid for mid in prioritized if mid not in already]
    print(f'Training-history movies: {len(history_ids)}; candidates: {len(candidate_ids)}')
    print(f'Already cached among targets: {len(prioritized) - len(missing)}; new to fetch: {len(missing)}', flush=True)

    added = 0
    failed = []
    with requests.Session() as session, output.open('a', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=['movieId', 'directors', 'actors'])
        if file.tell() == 0:
            writer.writeheader()
        for i, mid in enumerate(missing, start=1):
            tmdb_id = engine.ml_to_tmdb.get(mid)
            if not tmdb_id:
                failed.append((mid, 'no TMDb mapping'))
                continue
            response = None
            for attempt in range(3):
                try:
                    response = session.get(
                        f'https://api.themoviedb.org/3/movie/{int(tmdb_id)}',
                        params={'api_key': api_key, 'append_to_response': 'credits'},
                        timeout=25,
                    )
                    if response.status_code == 429:
                        retry_after = response.headers.get('Retry-After', '5')
                        try:
                            delay = min(max(float(retry_after), 1.0), 30.0)
                        except ValueError:
                            delay = 5.0
                        print(f'Rate limited; waiting {delay:.0f}s...', flush=True)
                        time.sleep(delay)
                        continue
                    if response.status_code >= 500:
                        time.sleep(2 ** attempt)
                        continue
                    break
                except requests.RequestException as exc:
                    if attempt == 2:
                        failed.append((mid, str(exc)))
                    else:
                        time.sleep(2 ** attempt)
            if response is None or response.status_code != 200:
                if not any(failed_mid == mid for failed_mid, _ in failed):
                    status = response.status_code if response is not None else 'request failed'
                    failed.append((mid, f'HTTP {status}'))
                continue
            attrs = extract_credits(response.json())
            writer.writerow({
                'movieId': mid,
                'directors': '|'.join(map(str, sorted(attrs['directors']))),
                'actors': '|'.join(map(str, sorted(attrs['actors']))),
            })
            file.flush()  # Safely resumable if interrupted.
            already[mid] = attrs
            added += 1
            if added % 10 == 0:
                print(f'Fetched {added} movies...', flush=True)
            time.sleep(0.1)

    def covered(ids):
        return sum(bool(already.get(mid, {}).get('directors')) or
                   bool(already.get(mid, {}).get('actors')) for mid in ids)

    print('\n--- Finished ---')
    print(f'New movie credits saved: {added}')
    print(f'History coverage: {covered(history_ids)}/{len(history_ids)}')
    print(f'Candidate coverage: {covered(candidate_ids)}/{len(candidate_ids)}')
    print(f'CSV: {output}')
    if failed:
        print(f'Missing/failed TMDb lookups: {len(failed)} (showing at most 10)')
        for mid, reason in failed[:10]:
            print(f'  MovieLens movieId {mid}: {reason}')
    print('Next: python .\\experiments\\compare_director_actor_ablation.py --user '
          f'{args.user} --k 10 --pool {args.pool}')


if __name__ == '__main__':
    main()
