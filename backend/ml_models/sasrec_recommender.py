"""Load a trained SASRec model and retrieve ranked MovieLens movie IDs."""
import argparse
from pathlib import Path

import torch

from .sasrec import SASRec


class SASRecRecommender:
    def __init__(self, checkpoint_path=None):
        if checkpoint_path is None:
            checkpoint_path = Path(__file__).resolve().parent / 'models' / 'sasrec.pt'
        # Only load checkpoints generated locally or obtained from a trusted source.
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        self.max_len = checkpoint['max_len']
        self.idx_to_item = checkpoint['idx_to_item']
        self.histories = checkpoint['histories']
        self.model = SASRec(
            checkpoint['num_items'], checkpoint['hidden_dim'],
            checkpoint['num_heads'], checkpoint['num_layers'], checkpoint['max_len'],
        )
        self.model.load_state_dict(checkpoint['model_state'])
        self.model.eval()

    @torch.no_grad()
    def recommend(self, user_id, top_k=100, split='full'):
        """Return [{'movie_id': ..., 'score': ...}] sorted by model score.

        split='train' uses only training events (exclude last two), for held-out
        evaluation. split='validation' excludes the final test event. split='full'
        is for interactive demo only, not offline held-out evaluation.
        """
        user_id = int(user_id)
        history = self.histories.get(user_id)
        if not history:
            return []
        if split == 'train':
            history = history[:-2]
        elif split == 'validation':
            history = history[:-1]
        elif split != 'full':
            raise ValueError('split must be full, train, or validation')
        if not history or top_k <= 0:
            return []
        recent = history[-self.max_len:]
        padded = [0] * (self.max_len - len(recent)) + recent
        scores = self.model.score_items(torch.tensor([padded], dtype=torch.long))[0]
        scores[0] = float('-inf')
        scores[list(set(history))] = float('-inf')
        count = min(top_k, len(self.idx_to_item))
        values, indices = torch.topk(scores, count)
        return [
            {'movie_id': self.idx_to_item[idx], 'score': float(score)}
            for score, idx in zip(values.tolist(), indices.tolist())
            if score != float('-inf')
        ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--user-id', type=int, required=True)
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--split', choices=['full', 'train', 'validation'], default='full')
    parser.add_argument('--checkpoint', default='ml_models/models/sasrec.pt')
    args = parser.parse_args()
    recommender = SASRecRecommender(args.checkpoint)
    for rank, result in enumerate(recommender.recommend(args.user_id, args.top_k, args.split), 1):
        print(f"{rank}. MovieLens ID {result['movie_id']}, score {result['score']:.4f}")


if __name__ == '__main__':
    main()
