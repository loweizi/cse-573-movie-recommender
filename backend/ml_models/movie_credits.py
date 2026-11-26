"""Read and merge TMDb credit metadata keyed by MovieLens movieId."""
import csv
from pathlib import Path


def parse_ids(value):
    return {int(x) for x in str(value or '').split('|') if x.strip().isdigit()}


def load_credits(path):
    result = {}
    with Path(path).open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        if not {'movieId', 'directors', 'actors'}.issubset(reader.fieldnames or []):
            raise ValueError('Credits CSV needs movieId,directors,actors')
        for row in reader:
            mid = int(row['movieId'])
            result[mid] = {'directors': parse_ids(row['directors']),
                           'actors': parse_ids(row['actors'])}
    return result


def extract_credits(details, cast_limit=10):
    credits = (details or {}).get('credits') or {}
    directors = {int(p['id']) for p in credits.get('crew', [])
                 if p.get('job') == 'Director' and p.get('id') is not None}
    cast = sorted((p for p in credits.get('cast', []) if p.get('id') is not None),
                  key=lambda p: p.get('order', 9999))
    actors = {int(p['id']) for p in cast[:cast_limit]}
    return {'directors': directors, 'actors': actors}
