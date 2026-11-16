
"""Train evaluation SASRec on the common, training-only chronological split.

Run from backend/:

python -m ml_models.sasrec_train \
    --ratings ml_models/data/evaluation/train.csv \
    --movies ml_models/data/processed/movies.csv \
    --epochs 10
"""

import argparse
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ml_models.sasrec import SASRec


class SequenceDataset(Dataset):
    """Create training sequences from chronological user histories."""

    def __init__(self, histories, max_len=50, stride=25):
        self.samples = []
        self.max_len = max_len

        for history in histories.values():
            # Evaluation input is already split; do not remove any interactions.
            train = history  # Already training-only: evaluation/validation and test are excluded

            if len(train) < 2:
                continue

            ends = set(range(2, len(train) + 1, stride))
            ends.add(len(train))

            for end in sorted(ends):
                start = max(0, end - max_len - 1)
                self.samples.append(train[start:end])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        history = self.samples[index]

        inputs = history[:-1][-self.max_len:]
        targets = history[1:][-self.max_len:]

        pad = self.max_len - len(inputs)

        padded_inputs = [0] * pad + inputs
        padded_targets = [0] * pad + targets

        return (
            torch.tensor(padded_inputs, dtype=torch.long),
            torch.tensor(padded_targets, dtype=torch.long),
        )


def load_histories(
    ratings_path,
    movies_path=None,
    users_path=None,
    max_users=5000,
):
    """Load and prepare chronological MovieLens interaction histories."""

    print("Loading MovieLens ratings...")

    ratings = pd.read_csv(
        ratings_path,
        usecols=["userId", "movieId", "timestamp"],
    )

    # Restrict movies to the processed movie catalog.
    if movies_path:
        allowed_movies = set(
            pd.read_csv(
                movies_path,
                usecols=["movieId"],
            )["movieId"]
        )

        ratings = ratings[
            ratings["movieId"].isin(allowed_movies)
        ].copy()

    # Use an explicitly supplied cohort if available.
    if users_path:
        allowed_users = set(
            pd.read_csv(
                users_path,
                usecols=["userId"],
            )["userId"]
        )

        ratings = ratings[
            ratings["userId"].isin(allowed_users)
        ].copy()

    # Otherwise, limit the number of users for faster training.
    elif max_users is not None:
        selected_users = sorted(
            ratings["userId"].unique()
        )[:max_users]

        ratings = ratings[
            ratings["userId"].isin(selected_users)
        ].copy()

    if ratings.empty:
        raise ValueError(
            "No ratings remain after filtering movies and users."
        )

    # Ensure interactions are ordered chronologically.
    ratings = ratings.sort_values(
        ["userId", "timestamp", "movieId"]
    )

    # Build movie ID mappings.
    # Index 0 is reserved for sequence padding.
    movie_ids = sorted(
        int(movie_id)
        for movie_id in ratings["movieId"].unique()
    )

    item_to_idx = {
        movie_id: index + 1
        for index, movie_id in enumerate(movie_ids)
    }

    idx_to_item = {
        index: movie_id
        for movie_id, index in item_to_idx.items()
    }

    # Build user interaction histories.
    histories = defaultdict(list)

    for row in ratings.itertuples(index=False):
        user_id = int(row.userId)
        movie_id = int(row.movieId)

        histories[user_id].append(
            item_to_idx[movie_id]
        )

    # Keep every training user in checkpoint histories for evaluator compatibility.
    # SequenceDataset itself skips histories too short for next-item training.

    if not histories:
        raise ValueError(
            "No users with at least four interactions after filtering."
        )

    return histories, item_to_idx, idx_to_item


def main():
    parser = argparse.ArgumentParser(
        description="Train SASRec on MovieLens interactions."
    )

    parser.add_argument("--ratings", default="ml_models/data/evaluation/train.csv")
    parser.add_argument("--movies", default="ml_models/data/processed/movies.csv")
    parser.add_argument("--users", default=None)

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-len", type=int, default=50)
    parser.add_argument("--max-users", type=int, default=5000)

    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--layers", type=int, default=2)

    parser.add_argument("--lr", type=float, default=0.001)

    parser.add_argument(
        "--output",
        default="ml_models/models/evaluation/sasrec.pt",
    )

    args = parser.parse_args()

    # Reproducibility
    random.seed(42)
    torch.manual_seed(42)

    # Load and prepare training data.
    histories, item_to_idx, idx_to_item = load_histories(
        ratings_path=args.ratings,
        movies_path=args.movies,
        users_path=args.users,
        max_users=args.max_users,
    )

    dataset = SequenceDataset(
        histories,
        max_len=args.max_len,
    )

    if len(dataset) == 0:
        raise ValueError("No valid training sequences were generated.")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )

    # Select GPU when available.
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Initialize SASRec.
    model = SASRec(
        len(item_to_idx),
        args.hidden_dim,
        args.heads,
        args.layers,
        args.max_len,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-5,
    )

    criterion = nn.CrossEntropyLoss(
        ignore_index=0
    )

    print(
        f"Device: {device}; "
        f"users: {len(histories)}; "
        f"movies: {len(item_to_idx)}; "
        f"samples: {len(dataset)}"
    )

    # Training loop
    for epoch in range(args.epochs):
        model.train()

        total_loss = 0.0

        for sequences, targets in loader:
            sequences = sequences.to(device)
            targets = targets.to(device)

            # Forward pass
            hidden = model(sequences)

            # Calculate scores for all movie embeddings.
            logits = hidden @ model.item_embedding.weight.T

            # Prevent the model from recommending the padding token.
            # Padding targets are ignored by CrossEntropyLoss.
            logits[..., 0] = -1e9

            # Calculate next-item prediction loss.
            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

            # Detect invalid losses before backpropagation.
            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    "Non-finite SASRec training loss detected. "
                    "Check the model's attention masks and numerical stability."
                )

            # Clear previous gradients.
            optimizer.zero_grad()

            # Backpropagation
            loss.backward()

            # Prevent exploding gradients.
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
                error_if_nonfinite=True,
            )

            # Update model weights.
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(loader)

        print(
            f"Epoch {epoch + 1}/{args.epochs}: "
            f"loss={average_loss:.4f}",
            flush=True,
        )

    # Save trained model and metadata.
    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "model_state": model.cpu().state_dict(),
            "num_items": len(item_to_idx),
            "max_len": args.max_len,
            "hidden_dim": args.hidden_dim,
            "num_heads": args.heads,
            "num_layers": args.layers,
            "item_to_idx": item_to_idx,
            "idx_to_item": idx_to_item,
            "histories": histories,
        },
        output,
    )

    print(f"Saved {output}")

    print(
        "NOTE: Evaluation trainer uses pre-split train.csv. Add validation, "
        "early stopping, and controlled evaluation before "
        "using results in your research report."
    )


if __name__ == "__main__":
    main()
