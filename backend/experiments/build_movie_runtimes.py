import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

BASE = Path(__file__).resolve().parents[1]
load_dotenv(BASE / ".env")

LINKS = BASE / "ml_models/data/processed/links.csv"
OUTPUT = BASE / "ml_models/data/processed/movie_runtimes.csv"

API_KEY = os.getenv("TMDB_API_KEY")

if not API_KEY:
    raise RuntimeError("TMDB_API_KEY is missing from backend/.env")

links = pd.read_csv(LINKS)
links = links.dropna(subset=["movieId", "tmdbId"])
links = links[["movieId", "tmdbId"]].drop_duplicates("movieId")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

if OUTPUT.exists():
    existing = pd.read_csv(OUTPUT)
    records = existing.to_dict("records")
    completed = set(existing["movieId"].astype(int))
else:
    records = []
    completed = set()

session = requests.Session()

for index, row in enumerate(links.itertuples(index=False), 1):
    movie_id = int(row.movieId)

    if movie_id in completed:
        continue

    tmdb_id = int(row.tmdbId)

    try:
        response = session.get(
            f"https://api.themoviedb.org/3/movie/{tmdb_id}",
            params={"api_key": API_KEY},
            timeout=15,
        )

        if response.status_code == 429:
            time.sleep(5)
            continue

        if response.status_code == 200:
            runtime = response.json().get("runtime")

            if runtime is not None and runtime > 0:
                records.append({
                    "movieId": movie_id,
                    "runtime": runtime,
                })

    except requests.RequestException as exc:
        print(f"Failed movie {movie_id}: {exc}")

    if index % 100 == 0:
        pd.DataFrame(records).to_csv(OUTPUT, index=False)
        print(f"Processed {index}/{len(links)} movies")

    time.sleep(0.05)

pd.DataFrame(records, columns=["movieId", "runtime"]).to_csv(
    OUTPUT, index=False
)

print(f"Saved {len(records)} movie runtimes to {OUTPUT}")