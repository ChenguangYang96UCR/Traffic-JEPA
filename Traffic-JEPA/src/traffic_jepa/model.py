from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def normalize_adjacency(adjacency: Tensor) -> Tensor:
    """Return D^-1/2 (A + I) D^-1/2 for a dense adjacency matrix."""
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be square with shape [num_nodes, num_nodes]")
    adjacency = adjacency.float()
    adjacency = adjacency + torch.eye(adjacency.shape[0], device=adjacency.device)
    degree = adjacency.sum(dim=-1).clamp_min(1e-8)
    inv_sqrt_degree = degree.rsqrt()
    return inv_sqrt_degree[:, None] * adjacency * inv_sqrt_degree[None, :]


class GraphTemporalBlock(nn.Module):
    """A small residual block that mixes graph neighbours and causal time context."""

    def __init__(self, dim: int, temporal_kernel: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        if temporal_kernel < 1:
            raise ValueError("temporal_kernel must be positive")
        self.temporal_kernel = temporal_kernel
        self.self_proj = nn.Linear(dim, dim)
        self.neighbour_proj = nn.Linear(dim, dim)
        self.temporal = nn.Conv1d(dim, dim, temporal_kernel, groups=dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, adjacency: Tensor) -> Tensor:
        # x: [batch, time, nodes, dim]
        neighbours = torch.einsum("nm,btmd->btnd", adjacency, x)
        spatial = self.self_proj(x) + self.neighbour_proj(neighbours)

        batch, time, nodes, dim = spatial.shape
        temporal = spatial.permute(0, 2, 3, 1).reshape(batch * nodes, dim, time)
        temporal = F.pad(temporal, (self.temporal_kernel - 1, 0))
        temporal = self.temporal(temporal)
        temporal = temporal.reshape(batch, nodes, dim, time).permute(0, 3, 1, 2)

        x = self.norm1(x + self.dropout(F.gelu(spatial + temporal)))
        return self.norm2(x + self.dropout(self.ffn(x)))


class TrafficEncoder(nn.Module):
    """Encode raw node observations without collapsing the road-network dimension."""

    def __init__(
        self,
        input_dim: int,
        dim: int,
        num_nodes: int,
        depth: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, dim)
        self.node_embedding = nn.Parameter(torch.empty(num_nodes, dim))
        nn.init.normal_(self.node_embedding, std=0.02)
        self.blocks = nn.ModuleList(
            GraphTemporalBlock(dim, dropout=dropout) for _ in range(depth)
        )

    def forward(self, x: Tensor, adjacency: Tensor) -> Tensor:
        z = self.input_proj(x) + self.node_embedding[None, None, :, :]
        for block in self.blocks:
            z = block(z, adjacency)
        return z


class TemporalHierarchyEncoder(nn.Module):
    """Pool lower-level latent windows into a coarser, distinct latent space."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        window: int,
        stride: int,
        depth: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if window < 1 or stride < 1:
            raise ValueError("window and stride must be positive")
        self.window = window
        self.stride = stride
        self.project = nn.Sequential(
            nn.Linear(input_dim * 2, output_dim),
            nn.GELU(),
            nn.LayerNorm(output_dim),
        )
        self.blocks = nn.ModuleList(
            GraphTemporalBlock(output_dim, dropout=dropout) for _ in range(depth)
        )

    def forward(self, lower: Tensor, adjacency: Tensor) -> Tensor:
        if lower.shape[1] < self.window:
            raise ValueError(
                f"sequence length {lower.shape[1]} is shorter than hierarchy window {self.window}"
            )
        # unfold result: [B, T_upper, N, D, window]
        windows = lower.unfold(dimension=1, size=self.window, step=self.stride)
        mean = windows.mean(dim=-1)
        last = windows[..., -1]
        z = self.project(torch.cat((mean, last), dim=-1))
        for block in self.blocks:
            z = block(z, adjacency)
        return z


class LatentPredictor(nn.Module):
    """A node-shared causal GRU predictor operating in one hierarchy level."""

    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.project = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def teacher_forced(self, z: Tensor) -> Tensor:
        batch, time, nodes, dim = z.shape
        if time < 2:
            raise ValueError("each hierarchy level needs at least two time steps")
        sequence = z[:, :-1].permute(0, 2, 1, 3).reshape(batch * nodes, time - 1, dim)
        hidden, _ = self.gru(sequence)
        prediction = sequence + self.project(hidden)
        return prediction.reshape(batch, nodes, time - 1, dim).permute(0, 2, 1, 3)

    def rollout(self, context: Tensor, horizon: int) -> Tensor:
        if horizon < 1:
            raise ValueError("horizon must be positive")
        batch, time, nodes, dim = context.shape
        sequence = context.permute(0, 2, 1, 3).reshape(batch * nodes, time, dim)
        hidden_sequence, hidden_state = self.gru(sequence)
        current = sequence[:, -1]
        predictions: list[Tensor] = []
        for _ in range(horizon):
            current = current + self.project(hidden_sequence[:, -1])
            predictions.append(current)
            hidden_sequence, hidden_state = self.gru(current[:, None], hidden_state)
        result = torch.stack(predictions, dim=1)
        return result.reshape(batch, nodes, horizon, dim).permute(0, 2, 1, 3)


@dataclass(frozen=True)
class TrafficHJEPAConfig:
    num_nodes: int
    input_dim: int = 1
    output_dim: int = 1
    latent_dims: tuple[int, ...] = (64, 96, 128)
    hierarchy_strides: tuple[int, ...] = (3, 4)
    hierarchy_windows: tuple[int, ...] = (3, 4)
    encoder_depth: int = 2
    upper_depth: int = 1
    forecast_horizon: int = 12
    dropout: float = 0.1

    def __post_init__(self) -> None:
        upper_levels = len(self.latent_dims) - 1
        if len(self.hierarchy_strides) != upper_levels:
            raise ValueError("hierarchy_strides must have one entry per upper level")
        if len(self.hierarchy_windows) != upper_levels:
            raise ValueError("hierarchy_windows must have one entry per upper level")
        if min(self.latent_dims) < 1 or self.num_nodes < 1:
            raise ValueError("num_nodes and latent dimensions must be positive")


@dataclass
class TrafficHJEPAOutput:
    forecast: Tensor
    latents: tuple[Tensor, ...]
    latent_predictions: tuple[Tensor, ...]
    future_level1_latents: Tensor


class TrafficHJEPA(nn.Module):
    """A temporal hierarchy of graph-aware JEPA latent dynamics models."""

    def __init__(self, config: TrafficHJEPAConfig, adjacency: Tensor) -> None:
        super().__init__()
        self.config = config
        if adjacency.shape != (config.num_nodes, config.num_nodes):
            raise ValueError("adjacency shape does not match config.num_nodes")
        self.register_buffer("adjacency", normalize_adjacency(adjacency))

        self.level1_encoder = TrafficEncoder(
            config.input_dim,
            config.latent_dims[0],
            config.num_nodes,
            config.encoder_depth,
            config.dropout,
        )
        self.upper_encoders = nn.ModuleList(
            TemporalHierarchyEncoder(
                input_dim=config.latent_dims[level - 1],
                output_dim=config.latent_dims[level],
                window=config.hierarchy_windows[level - 1],
                stride=config.hierarchy_strides[level - 1],
                depth=config.upper_depth,
                dropout=config.dropout,
            )
            for level in range(1, len(config.latent_dims))
        )
        self.predictors = nn.ModuleList(
            LatentPredictor(dim, config.dropout) for dim in config.latent_dims
        )
        self.forecast_head = nn.Sequential(
            nn.LayerNorm(config.latent_dims[0]),
            nn.Linear(config.latent_dims[0], config.latent_dims[0]),
            nn.GELU(),
            nn.Linear(config.latent_dims[0], config.output_dim),
        )

    def encode(self, x: Tensor) -> tuple[Tensor, ...]:
        if x.ndim != 4:
            raise ValueError("x must have shape [batch, time, nodes, features]")
        if x.shape[2] != self.config.num_nodes or x.shape[3] != self.config.input_dim:
            raise ValueError("x node or feature dimension does not match model config")

        latents = [self.level1_encoder(x, self.adjacency)]
        for encoder in self.upper_encoders:
            latents.append(encoder(latents[-1], self.adjacency))
        return tuple(latents)

    def forward(self, x: Tensor, forecast_horizon: int | None = None) -> TrafficHJEPAOutput:
        horizon = forecast_horizon or self.config.forecast_horizon
        latents = self.encode(x)
        latent_predictions = tuple(
            predictor.teacher_forced(z) for predictor, z in zip(self.predictors, latents)
        )
        future_level1 = self.predictors[0].rollout(latents[0], horizon)
        forecast = self.forecast_head(future_level1)
        return TrafficHJEPAOutput(
            forecast=forecast,
            latents=latents,
            latent_predictions=latent_predictions,
            future_level1_latents=future_level1,
        )

