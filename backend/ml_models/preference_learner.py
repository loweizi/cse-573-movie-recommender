"""Learn historical movie-attribute diversity and movie-length preferences."""
import math
from itertools import combinations

ATTRIBUTES = {'genre': 'genres', 'tag': 'tags', 'decade': 'decades', 'director': 'directors', 'actor': 'actors'}


def similarity(left, right, attribute):
    key = ATTRIBUTES[attribute]
    a, b = set(left.get(key) or ()), set(right.get(key) or ())
    if not a or not b:
        return None  # Missing metadata is not evidence of dissimilarity.
    return len(a & b) / len(a | b)


def learn_preferences(history, movie_features, ratings=None, runtimes=None,
                      positive_threshold=3.5, max_movies=60):
    """Apply slide's weighted pairwise diversity and weighted runtime moments.

    ratings: {MovieLens movieId: rating}. Without ratings, history is treated as
    implicit positive feedback, explicitly identified in the result.
    runtimes: {MovieLens movieId: runtime_minutes}.
    """
    ratings = ratings or {}
    runtimes = runtimes or {}
    has_ratings = bool(ratings)
    liked = []
    for mid in reversed(list(history)):
        mid = int(mid)
        if has_ratings and (mid not in ratings or ratings[mid] < positive_threshold):
            continue
        weight = max(float(ratings[mid]) - 3.0, 0.1) if has_ratings else 1.0
        liked.append((mid, weight))
        if len(liked) >= max_movies:
            break
    scores = {}
    pair_counts = {}
    for attr in ATTRIBUTES:
        numerator = denominator = 0.0
        count = 0
        for (a, wa), (b, wb) in combinations(liked, 2):
            sim = similarity(movie_features.get(a, {}), movie_features.get(b, {}), attr)
            if sim is None:
                continue
            w = wa * wb
            numerator += w * (1 - sim)
            denominator += w
            count += 1
        scores[attr] = round(numerator / denominator, 4) if denominator else None
        pair_counts[attr] = count

    observed = [(float(runtimes[mid]), weight) for mid, weight in liked
                if mid in runtimes and runtimes[mid] is not None
                and float(runtimes[mid]) > 0]
    total = sum(w for _, w in observed)
    mean = sum(t*w for t, w in observed) / total if total else None
    variance = sum(w*(t-mean)**2 for t, w in observed) / total if total else None
    # Sigma floor avoids a zero denominator and overconfident penalties.
    sigma = max(math.sqrt(variance), 15.0) if variance is not None else None
    return {
        'diversity': scores,
        'pair_counts': pair_counts,
        'runtime_mean': round(mean, 2) if mean is not None else None,
        'runtime_sigma': round(sigma, 2) if sigma is not None else None,
        'runtime_sample_size': len(observed),
        'positive_movie_count': len(liked),
        'feedback_source': 'explicit_ratings' if has_ratings else 'implicit_history',
    }


def runtime_compatibility(runtime, profile):
    mu, sigma = profile.get('runtime_mean'), profile.get('runtime_sigma')
    if runtime is None or mu is None or sigma is None or runtime <= 0:
        return None
    return math.exp(-((runtime - mu)**2) / (2 * sigma**2))
