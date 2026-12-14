"""LSTM for a single district's PM2.5 series. Accepts (B,T,N,F) generically
(reshapes to (B*N,T,F) internally), but every caller in this pipeline passes
N=1 -- one independent model is trained per district, never pooled across
districts."""

import torch
import torch.nn as nn


class PlainLSTM(nn.Module):
    def __init__(self, n_features, hidden_dim=32, num_layers=1, lookahead=1, dropout=0.1, cell="lstm"):
        super().__init__()
        self.lookahead = lookahead
        input_dim = 2 * n_features  # value + observed-mask concatenated
        self.cell = cell
        if cell == "transformer":
            # small Transformer encoder of the same width: input projection + learned position embedding,
            # num_layers encoder layers (4 heads, feed-forward 2 x hidden_dim); the last hour's output feeds the head
            self.proj = nn.Linear(input_dim, hidden_dim)
            self.pos = nn.Parameter(torch.zeros(1, 24, hidden_dim))   # one embedding per input hour (24 h window)
            nn.init.normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(hidden_dim, nhead=4, dim_feedforward=2 * hidden_dim,
                                               dropout=dropout, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        else:
            rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]   # cell="gru": same model with a GRU layer instead of the LSTM
            self.lstm = rnn(input_dim, hidden_dim, num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        # applied to the LSTM's final hidden state before the head -- unlike
        # nn.LSTM's own `dropout` arg (which only fires between STACKED
        # layers and is a no-op at num_layers=1, the default everywhere in
        # this pipeline), this actually regularizes every model regardless
        # of num_layers. Set --dropout 0 to disable.
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, lookahead)

    def forward(self, X, X_mask):
        B, T, N, F = X.shape
        x = torch.cat([X, X_mask.float()], dim=-1)
        x = x.permute(0, 2, 1, 3).reshape(B * N, T, 2 * F)
        if self.cell == "transformer":
            out = self.encoder(self.proj(x) + self.pos[:, :T])
        else:
            out, _ = self.lstm(x)
        last = self.dropout(out[:, -1, :])
        pred = self.head(last).reshape(B, N, self.lookahead).permute(0, 2, 1)
        return pred.unsqueeze(-1)


def masked_mse_loss(pred, target, target_mask):
    diff2 = (pred - target) ** 2 * target_mask.float()
    n_valid = target_mask.float().sum().clamp(min=1.0)
    return diff2.sum() / n_valid


def masked_mae(pred, target, target_mask):
    diff = (pred - target).abs() * target_mask.float()
    n_valid = target_mask.float().sum().clamp(min=1.0)
    return (diff.sum() / n_valid).item()


def masked_rmse(pred, target, target_mask):
    diff2 = ((pred - target) ** 2) * target_mask.float()
    n_valid = target_mask.float().sum().clamp(min=1.0)
    return (diff2.sum() / n_valid).sqrt().item()


def masked_mape(pred, target, target_mask, eps=1e-3):
    valid = target_mask.float() * (target.abs() > eps).float()
    ape = (pred - target).abs() / target.abs().clamp(min=eps) * valid
    n_valid = valid.sum().clamp(min=1.0)
    return (100.0 * ape.sum() / n_valid).item()
