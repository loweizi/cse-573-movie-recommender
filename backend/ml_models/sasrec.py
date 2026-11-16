"""SASRec: causal self-attention for sequential next-item recommendation."""
import torch
from torch import nn


class SASRec(nn.Module):
    def __init__(self, num_items, hidden_dim=64, num_heads=2, num_layers=2,
                 max_len=50, dropout=0.2):
        super().__init__()
        self.max_len = max_len
        self.item_embedding = nn.Embedding(num_items + 1, hidden_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_len, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 4,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, sequences):
        if sequences.ndim != 2 or sequences.size(1) > self.max_len:
            raise ValueError('Expected [batch, sequence_length <= max_len]')
        batch, length = sequences.shape
        positions = torch.arange(length, device=sequences.device)[None, :].expand(batch, -1)
        padding = sequences.eq(0)
        x = self.dropout(self.item_embedding(sequences) + self.position_embedding(positions))
        x = x.masked_fill(padding.unsqueeze(-1), 0.0)
        causal_mask = torch.triu(torch.ones(length, length, dtype=torch.bool,
                                            device=sequences.device), diagonal=1)
        # Right-aligned, nonempty histories ensure the final position is never padding.
        x = self.encoder(x, mask=causal_mask)
        return self.norm(x)

    def score_items(self, sequences):
        return self.forward(sequences)[:, -1] @ self.item_embedding.weight.T
