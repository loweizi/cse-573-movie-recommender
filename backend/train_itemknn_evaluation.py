"""Train ItemKNN on the shared chronological training split.
Run from backend/: python train_itemknn_evaluation.py
"""

from pathlib import Path

import pandas as pd
from ml_models.itemknn import ItemKNN

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "ml_models/data/evaluation/train.csv"
OUTPUT = ROOT / "ml_models/models/evaluation/itemknn.pkl"


def main():
    train = pd.read_csv(TRAIN, usecols=["userId", "movieId", "rating"])
    print(
        f"Training ItemKNN on {train.userId.nunique()} users, "
        f"{train.movieId.nunique()} movies, {len(train)} interactions",
        flush=True,
    )
    model = ItemKNN(k=20)
    model.fit(train)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    model.save(OUTPUT)
    print(f"Saved: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
