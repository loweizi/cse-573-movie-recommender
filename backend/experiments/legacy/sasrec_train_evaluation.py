
import argparse
import random
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ml_models.sasrec import SASRec


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "ml_models" / "data" / "evaluation"
MODEL_DIR = BASE_DIR / "ml_models" / "models" / "evaluation"


class SequenceDataset(Dataset):
    def __init__(self, histories, max_len=50, stride=25):
        self.samples = []
        self.max_len = max_len

        for history in histories.values():
            if len(history) < 2:
                continue

            ends = set(range(2, len(history) + 1, stride))
            ends.add(len(history))

            for end in sorted(ends):
                start = max(0, end - max_len - 1)
                self.samples.append(history[start:end])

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


def load_histories():
    train_path = DATA_DIR / "train.csv"

    train = pd.read_csv(train_path)

    if "timestamp" not in train.columns:
        raise ValueError(
            "Evaluation train.csv must contain timestamps."
        )

    train = train.sort_values(
        ["userId", "timestamp", "movieId"]
    )

    movie_ids = sorted(
        int(movie_id)
        for movie_id in train["movieId"].unique()
    )

    item_to_idx = {
        movie_id: index + 1
        for index, movie_id in enumerate(movie_ids)
    }

    idx_to_item = {
        index: movie_id
        for movie_id, index in item_to_idx.items()
    }

    histories = {}

    for user_id, group in train.groupby("userId", sort=True):
        histories[int(user_id)] = [
            item_to_idx[int(movie_id)]
            for movie_id in group["movieId"]
        ]

    return histories, item_to_idx, idx_to_item


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-len", type=int, default=50)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.001)

    args = parser.parse_args()

    random.seed(42)
    torch.manual_seed(42)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading chronological evaluation histories...", flush=True)

    histories, item_to_idx, idx_to_item = load_histories()

    dataset = SequenceDataset(
        histories,
        max_len=args.max_len,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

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

    criterion = nn.CrossEntropyLoss(ignore_index=0)

    print(
        f"Device: {device}; "
        f"users: {len(histories)}; "
        f"movies: {len(item_to_idx)}; "
        f"samples: {len(dataset)}",
        flush=True,
    )

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for sequences, targets in loader:
            sequences = sequences.to(device)
            targets = targets.to(device)

            hidden = model(sequences)

            logits = hidden @ model.item_embedding.weight.T
            logits[..., 0] = -1e9

            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    "Non-finite SASRec training loss detected."
                )

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()
            total_loss += loss.item()

        average_loss = total_loss / len(loader)

        print(
            f"Epoch {epoch + 1}/{args.epochs}: "
            f"loss={average_loss:.4f}",
            flush=True,
        )

    output_path = MODEL_DIR / "sasrec.pt"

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
        output_path,
    )

    print(f"Saved: {output_path}", flush=True)


if __name__ == "__main__":
    main()
