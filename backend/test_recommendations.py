
import requests

BASE_URL = "http://localhost:8000/api/movielens"
USER_ID = 71

MODES = [
    "itemknn",
    "sasrec",
    "graphrag",
    "hybrid",
    "hybrid_sasrec",
]


def get_recommendations(mode):
    response = requests.get(
        f"{BASE_URL}/recommendations/{USER_ID}",
        params={"mode": mode, "n": 10},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["recommendations"]


def get_user_history():
    response = requests.get(
        f"{BASE_URL}/users/{USER_ID}",
        timeout=30,
    )
    response.raise_for_status()

    data = response.json()

    return {
        movie["movieId"]
        for movie in data["ratings"]
    }


def main():
    history = get_user_history()
    results = {}

    print(f"\nTesting recommendations for user {USER_ID}")
    print(f"Movies in demo history: {len(history)}")

    for mode in MODES:
        print(f"\n{'=' * 50}")
        print(f"MODEL: {mode.upper()}")
        print("=" * 50)

        try:
            recommendations = get_recommendations(mode)
            results[mode] = recommendations

            movie_ids = [
                movie["movieId"]
                for movie in recommendations
            ]

            seen_movies = set(movie_ids) & history

            print(f"Recommendations: {len(movie_ids)}")
            print(f"Unique movies: {len(set(movie_ids))}")
            print(f"Seen movies: {len(seen_movies)}")

            if seen_movies:
                print(f"WARNING: Seen movie IDs: {sorted(seen_movies)}")
            else:
                print("PASS: No movies overlap with demo history")

            if len(movie_ids) != len(set(movie_ids)):
                print("WARNING: Duplicate recommendations detected")

            for i, movie in enumerate(recommendations, 1):
                print(
                    f"{i:2}. {movie['title']} "
                    f"(ID: {movie['movieId']}, "
                    f"Score: {movie['score']:.4f})"
                )

        except Exception as error:
            print(f"ERROR: {error}")

    print(f"\n{'=' * 50}")
    print("RANKING COMPARISONS")
    print("=" * 50)

    comparisons = [
        ("itemknn", "hybrid"),
        ("sasrec", "hybrid_sasrec"),
    ]

    for baseline, hybrid in comparisons:
        if baseline not in results or hybrid not in results:
            continue

        baseline_ids = [
            movie["movieId"]
            for movie in results[baseline]
        ]

        hybrid_ids = [
            movie["movieId"]
            for movie in results[hybrid]
        ]

        overlap = set(baseline_ids) & set(hybrid_ids)

        print(f"\n{baseline} vs {hybrid}")
        print(f"Common movies: {len(overlap)}/10")
        print(f"Identical ranking: {baseline_ids == hybrid_ids}")

        baseline_positions = {
            movie_id: rank
            for rank, movie_id in enumerate(baseline_ids, 1)
        }

        hybrid_positions = {
            movie_id: rank
            for rank, movie_id in enumerate(hybrid_ids, 1)
        }

        for movie_id in overlap:
            print(
                f"Movie {movie_id}: "
                f"rank {baseline_positions[movie_id]} "
                f"-> {hybrid_positions[movie_id]}"
            )


if __name__ == "__main__":
    main()
