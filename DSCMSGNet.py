"""DSCMSGNet for daily MDA8 ozone estimation. Input [B,L,N,C], output [B,N]."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class MultiScaleEncoder(nn.Module):
    """Shared causal attention over segments at three dominant periods."""

    def __init__(self, d_model, d_ff, n_heads, dropout):
        super().__init__()
        self.top_k = 3
        self.attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout)
        )

    @torch.no_grad()
    def periods(self, x):
        # Rank nonzero frequencies over this batch, nodes and channels.
        spectrum = torch.fft.rfft(x.float(), dim=1)
        amplitude = spectrum.abs().mean(dim=(0, 2, 3))
        bins = amplitude[1:].topk(self.top_k).indices + 1
        return (x.size(1) // bins).tolist()

    def forward(self, x):
        b, length, n, d = x.shape
        series = x.transpose(1, 2).reshape(b * n, length, d)
        scales = []
        for period in self.periods(x):
            pad = (-length) % period
            segments = F.pad(series, (0, 0, 0, pad)).reshape(-1, period, d)
            # Right padding cannot affect preceding positions under a causal mask.
            mask = torch.ones(period, period, dtype=torch.bool, device=x.device).triu(1)
            h, _ = self.attention(segments, segments, segments,
                                  attn_mask=mask, need_weights=False)
            h = self.norm1(segments + self.dropout(h))
            h = self.norm2(h + self.ff(h))
            h = F.gelu(self.norm(h)).reshape(b, n, length + pad, d)
            scales.append(h[:, :, :length].transpose(1, 2))
        return scales


class CrossScaleInteraction(nn.Module):
    """Bidirectional projections between adjacent branches."""

    def __init__(self, d_model):
        super().__init__()
        self.fuse12 = nn.Linear(d_model, d_model)
        self.fuse21 = nn.Linear(d_model, d_model)
        self.fuse23 = nn.Linear(d_model, d_model)
        self.fuse32 = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, s1, s2, s3):
        first = self.norm(s1 + F.relu(self.fuse21(s2)))
        middle = self.norm(s2 + F.relu(self.fuse12(s1)))
        middle = self.norm(middle + F.relu(self.fuse32(s3)))
        last = self.norm(s3 + F.relu(self.fuse23(s2)))
        return first, middle, last


class DynamicGraphLearner(nn.Module):
    """A[b, i, j] weights source j at receiving node i."""

    def __init__(self, node_dim, tau=1.0):
        super().__init__()
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("tau must be finite and positive")
        self.tau = tau
        self.fc1 = nn.Linear(node_dim, node_dim // 2)
        self.fc2 = nn.Linear(node_dim // 2, node_dim // 4)

    def forward(self, node_feat):
        h = self.fc2(F.relu(self.fc1(node_feat)))
        z = F.normalize(h.float(), dim=-1, eps=1e-8)
        scores = (z @ z.transpose(-1, -2)) / self.tau
        diagonal = torch.eye(z.size(1), dtype=torch.bool, device=z.device)
        scores = scores.masked_fill(diagonal, -torch.inf)
        # Stable row normalization with the denominator constant in Eq. (10).
        log_den = torch.logaddexp(scores.logsumexp(-1, keepdim=True),
                                  scores.new_tensor(math.log(1e-8)))
        return (scores - log_den).exp().to(node_feat.dtype)


class DynamicGraphConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Linear(dim, dim)

    def forward(self, x, adjacency):
        return self.fc(torch.matmul(adjacency[:, None], x))


class Predict(nn.Module):
    """MSGNet Predict, shared-channel mode for a single target."""

    def __init__(self, seq_len, dropout):
        super().__init__()
        self.seq2pred = nn.Linear(seq_len, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.seq2pred(x))


class DSCMSGNet(nn.Module):
    """One estimate per station or grid cell. Node count may vary between calls."""

    def __init__(self, input_dim=12, seq_len=30, d_model=128, d_ff=256,
                 n_heads=4, dropout=0.15, tau=1.0):
        super().__init__()
        if seq_len < 6 or d_model < 4 or n_heads < 1 or d_model % n_heads:
            raise ValueError("Need L >= 6 and d_model >= 4 divisible by n_heads")
        self.seq_len = seq_len
        self.embedding = nn.Linear(input_dim, d_model)
        position = torch.arange(seq_len).float()[:, None]
        frequency = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.) / d_model))
        angles = position * frequency
        pe = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
        self.register_buffer("position", pe[None, :, None, :d_model])
        self.pre = nn.Sequential(nn.Dropout(dropout), nn.LayerNorm(d_model))
        self.encoder = MultiScaleEncoder(d_model, d_ff, n_heads, dropout)
        self.cross_scale = CrossScaleInteraction(d_model)
        self.dynamic_graph_learner = DynamicGraphLearner(d_model, tau)
        self.dynamic_conv = DynamicGraphConv(d_model)
        self.projection = nn.Linear(d_model, 1)
        self.seq2pred = Predict(seq_len, dropout)

    def forward(self, x, return_graph=False):
        if (x.ndim != 4 or x.size(0) < 1 or x.size(1) != self.seq_len
                or x.size(2) < 2 or x.size(3) != self.embedding.in_features):
            raise ValueError("Expected [batch, seq_len, nodes >= 2, input_dim]")
        embedded = self.pre(self.embedding(x) + self.position)
        s1, s2, s3 = self.cross_scale(*self.encoder(embedded))
        features = s1 + s2 + s3
        adjacency = self.dynamic_graph_learner(features[:, -1])
        fused = features + self.dynamic_conv(features, adjacency)
        # Apply the MSGNet projection and temporal head independently at each node.
        series = self.projection(fused).squeeze(-1).transpose(1, 2)
        prediction = self.seq2pred(series).squeeze(-1)
        return (prediction, adjacency) if return_graph else prediction
