"""LSTM for a single district's PM2.5 series. Accepts (B,T,N,F) generically
(reshapes to (B*N,T,F) internally), but every caller in this pipeline passes
N=1 -- one independent model is trained per district, never pooled across
districts."""

import torch
import torch.nn as nn


def last_observed_pm25(X, X_mask):
    """Most recent observed value of feature 0 (PM2.5) in each input window, in the
    same standardised units as the target; 0 (= the client's training mean) when the
    window has no observed PM2.5. X: (B,T,N,F) -> (B,N)."""
    m = X_mask[..., 0].float()                                   # (B,T,N)
    t = torch.arange(1, m.shape[1] + 1, device=X.device, dtype=m.dtype).view(1, -1, 1)
    idx = (m * t).argmax(dim=1, keepdim=True)                    # last observed step
    val = X[..., 0].gather(1, idx).squeeze(1)                    # (B,N)
    return torch.where(m.sum(dim=1) > 0, val, torch.zeros_like(val))


class PlainLSTM(nn.Module):
    def __init__(self, n_features, hidden_dim=32, num_layers=1, lookahead=1, dropout=0.1,
                 residual=False):
        super().__init__()
        self.lookahead = lookahead
        # residual=True: the head predicts the CHANGE from the last observed PM2.5 and
        # that value is added back, so persistence is the starting point. Adds no
        # parameters; the target and input PM2.5 share the client's scaling, so the
        # skip is exact in standardised units.
        self.residual = residual
        input_dim = 2 * n_features  # value + observed-mask concatenated
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True,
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
        out, _ = self.lstm(x)
        last = self.dropout(out[:, -1, :])
        pred = self.head(last).reshape(B, N, self.lookahead).permute(0, 2, 1)
        if self.residual:
            pred = pred + last_observed_pm25(X, X_mask).unsqueeze(1)
        return pred.unsqueeze(-1)


class MultiHeadLSTM(PlainLSTM):
    """Pooled (centralized) variant: one shared LSTM, one output head per client.
    forward takes the client id of every sample (B,) -- or use ClientView to fix it."""
    def __init__(self, n_features, hidden_dim=32, num_layers=1, lookahead=1, dropout=0.1,
                 residual=False, n_clients=2):
        super().__init__(n_features, hidden_dim, num_layers, lookahead, dropout, residual)
        del self.head
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, lookahead) for _ in range(n_clients)])

    def forward(self, X, X_mask, client):
        B, T, N, F = X.shape
        x = torch.cat([X, X_mask.float()], dim=-1).permute(0, 2, 1, 3).reshape(B * N, T, 2 * F)
        out, _ = self.lstm(x)
        last = self.dropout(out[:, -1, :])
        allh = torch.stack([h(last) for h in self.heads], dim=1)            # (B*N, C, L)
        cid = client.long().repeat_interleave(N).view(-1, 1, 1).expand(-1, 1, self.lookahead)
        pred = allh.gather(1, cid).squeeze(1).reshape(B, N, self.lookahead).permute(0, 2, 1)
        if self.residual:
            pred = pred + last_observed_pm25(X, X_mask).unsqueeze(1)
        return pred.unsqueeze(-1)


class ClientView(nn.Module):
    """Wraps a MultiHeadLSTM so it behaves like a single-client model(X, X_mask)."""
    def __init__(self, model, client):
        super().__init__()
        self.model, self.client = model, client

    def forward(self, X, X_mask):
        return self.model(X, X_mask, torch.full((X.shape[0],), self.client, device=X.device))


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
