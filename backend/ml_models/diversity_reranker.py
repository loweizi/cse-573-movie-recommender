"""Greedy personalized reranking following the R&D slide's equations."""

from .preference_learner import runtime_compatibility, similarity


def rerank_personalized(
    movie_ids,
    scores,
    movie_features,
    profile,
    runtimes=None,
    limit=10,
    eta=0.25,
    runtime_weight=0.15,
    attribute_weights=None,
    use_diversity=True,
    use_runtime=True,
):
    """Rank = S(u,c) - eta * max_j sum_a q_a D(u,a) sim_a(c,j).

    S combines normalized base relevance and runtime compatibility.
    Scores returned are personalized ranking scores (not raw model scores).
    """
    if not movie_ids:
        return [], []
    runtimes = runtimes or {}
    # Preserve existing weighting when credits are unavailable. Only add a new
    # attribute when the user profile has enough observed pairs to estimate it.
    available = [a for a in ("genre", "tag", "decade", "director", "actor")
                 if profile.get("diversity", {}).get(a) is not None]
    weights = attribute_weights if attribute_weights is not None else (
        {a: 1 / len(available) for a in available} if available else {})
    low, high = min(scores), max(scores)
    base = [(float(s) - low) / (high - low) if high > low else 0.5 for s in scores]
    remaining = list(range(len(movie_ids)))
    chosen = []
    ranked_scores = []

    while remaining and len(chosen) < limit:

        def rank(index):
            movie = int(movie_ids[index])
            compatibility = (
                runtime_compatibility(runtimes.get(movie), profile)
                if use_runtime
                else None
            )
            # No runtime metadata => preserve baseline score, don't penalize.
            relevance = (
                (1 - runtime_weight) * base[index] + runtime_weight * compatibility
                if compatibility is not None
                else base[index]
            )
            penalty = 0.0
            for prior in chosen if use_diversity else []:
                previous = int(movie_ids[prior])
                overlap = 0.0
                for attr, q in weights.items():
                    diversity = profile["diversity"].get(attr)
                    if diversity is None:
                        continue
                    sim = similarity(
                        movie_features.get(movie, {}),
                        movie_features.get(previous, {}),
                        attr,
                    )
                    if sim is not None:
                        overlap += q * diversity * sim
                penalty = max(penalty, overlap)
            return relevance - eta * penalty

        winner = max(remaining, key=lambda i: (rank(i), -i))
        ranked_scores.append(float(rank(winner)))
        remaining.remove(winner)
        chosen.append(winner)
    return [int(movie_ids[i]) for i in chosen], ranked_scores
