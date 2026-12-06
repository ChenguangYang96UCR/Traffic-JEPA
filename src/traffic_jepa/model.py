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
    future_latents: tuple[Tensor, ...] = ()
    future_latent_targets: tuple[Tensor, ...] = ()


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
            future_latents=(future_level1,),
        )


def _row_normalize(matrix: Tensor) -> Tensor:
    return matrix.float() / matrix.float().sum(dim=-1, keepdim=True).clamp_min(1e-8)


class MultiScaleTemporalChannelAlignment(nn.Module):
    """ASTPKEFormer-inspired channel gating and multi-kernel temporal filtering."""

    def __init__(self, input_dim: int, output_dim: int, kernels: tuple[int, ...]) -> None:
        super().__init__()
        if not kernels or any(kernel < 1 or kernel % 2 == 0 for kernel in kernels):
            raise ValueError("MTCA kernels must be non-empty positive odd integers")
        self.input_proj = nn.Linear(input_dim, output_dim)
        hidden = max(output_dim // 2, 4)
        self.channel_gate = nn.Sequential(
            nn.Linear(output_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, output_dim),
            nn.Sigmoid(),
        )
        self.temporal_branches = nn.ModuleList(
            nn.Conv1d(
                output_dim,
                output_dim,
                kernel,
                padding=kernel // 2,
                groups=output_dim,
            )
            for kernel in kernels
        )
        self.merge = nn.Sequential(
            nn.Linear(output_dim * len(kernels), output_dim),
            nn.GELU(),
            nn.LayerNorm(output_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        feature = self.input_proj(x)
        feature = feature * self.channel_gate(feature)
        batch, time, nodes, dim = feature.shape
        sequence = feature.permute(0, 2, 3, 1).reshape(batch * nodes, dim, time)
        branches = [branch(sequence) for branch in self.temporal_branches]
        merged = torch.cat(branches, dim=1)
        merged = merged.reshape(batch, nodes, -1, time).permute(0, 3, 1, 2)
        return self.merge(merged)


class FactorizedSpatioTemporalBlock(nn.Module):
    """Temporal self-attention followed by node-wise spatial self-attention."""

    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("latent dimension must be divisible by transformer heads")
        self.temporal_norm = nn.LayerNorm(dim)
        self.temporal_attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.spatial_norm = nn.LayerNorm(dim)
        self.spatial_attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor, *, causal: bool = False) -> Tensor:
        batch, time, nodes, dim = x.shape
        temporal = self.temporal_norm(x).permute(0, 2, 1, 3).reshape(
            batch * nodes, time, dim
        )
        mask = None
        if causal:
            mask = torch.triu(
                torch.ones(time, time, device=x.device, dtype=torch.bool), diagonal=1
            )
        temporal, _ = self.temporal_attention(
            temporal, temporal, temporal, attn_mask=mask, need_weights=False
        )
        temporal = temporal.reshape(batch, nodes, time, dim).permute(0, 2, 1, 3)
        x = x + temporal

        spatial = self.spatial_norm(x).reshape(batch * time, nodes, dim)
        spatial, _ = self.spatial_attention(spatial, spatial, spatial, need_weights=False)
        x = x + spatial.reshape(batch, time, nodes, dim)
        return x + self.ffn(self.ffn_norm(x))


class PriorAwareTrafficEncoder(nn.Module):
    """Traffic encoder with MTCA, calendar priors, graph priors, and ST attention."""

    def __init__(
        self,
        input_dim: int,
        value_channels: tuple[int, ...],
        dim: int,
        num_nodes: int,
        adjacency: Tensor,
        time_of_day_channel: int | None,
        day_of_week_channel: int | None,
        steps_per_day: int,
        time_dim: int,
        graph_dim: int,
        adaptive_dim: int,
        kernels: tuple[int, ...],
        depth: int,
        heads: int,
        dropout: float,
        max_history: int,
    ) -> None:
        super().__init__()
        if not value_channels:
            raise ValueError("at least one value channel is required")
        if max(value_channels) >= input_dim:
            raise ValueError("value channel is outside input_dim")
        self.value_channels = value_channels
        self.time_of_day_channel = time_of_day_channel
        self.day_of_week_channel = day_of_week_channel
        self.steps_per_day = steps_per_day
        self.max_history = max_history
        self.mtca = MultiScaleTemporalChannelAlignment(len(value_channels), dim, kernels)

        self.time_of_day_embedding = (
            nn.Embedding(steps_per_day, time_dim) if time_of_day_channel is not None else None
        )
        self.day_of_week_embedding = (
            nn.Embedding(7, time_dim) if day_of_week_channel is not None else None
        )

        forward_graph = _row_normalize(adjacency)
        backward_graph = _row_normalize(adjacency.T)
        self.register_buffer("forward_graph", forward_graph)
        self.register_buffer("backward_graph", backward_graph)
        self.forward_graph_mlp = nn.Sequential(
            nn.Linear(num_nodes, graph_dim), nn.GELU(), nn.LayerNorm(graph_dim)
        )
        self.backward_graph_mlp = nn.Sequential(
            nn.Linear(num_nodes, graph_dim), nn.GELU(), nn.LayerNorm(graph_dim)
        )
        self.adaptive_embedding = nn.Parameter(
            torch.empty(max_history, num_nodes, adaptive_dim)
        )
        nn.init.normal_(self.adaptive_embedding, std=0.02)

        fusion_dim = dim + 2 * graph_dim + adaptive_dim
        if self.time_of_day_embedding is not None:
            fusion_dim += time_dim
        if self.day_of_week_embedding is not None:
            fusion_dim += time_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
        )
        self.blocks = nn.ModuleList(
            FactorizedSpatioTemporalBlock(dim, heads, dropout) for _ in range(depth)
        )

    def calendar_embedding(self, x: Tensor) -> Tensor | None:
        parts = []
        if self.time_of_day_embedding is not None:
            indices = x[..., self.time_of_day_channel].round().long()
            parts.append(self.time_of_day_embedding(indices.clamp(0, self.steps_per_day - 1)))
        if self.day_of_week_embedding is not None:
            indices = x[..., self.day_of_week_channel].round().long()
            parts.append(self.day_of_week_embedding(indices.clamp(0, 6)))
        return torch.cat(parts, dim=-1) if parts else None

    def forward(self, x: Tensor) -> Tensor:
        batch, time, nodes, _ = x.shape
        if time > self.max_history:
            raise ValueError(f"sequence length {time} exceeds max_history={self.max_history}")
        parts = [self.mtca(x[..., self.value_channels])]
        calendar = self.calendar_embedding(x)
        if calendar is not None:
            parts.append(calendar)

        graph = torch.cat(
            (
                self.forward_graph_mlp(self.forward_graph),
                self.backward_graph_mlp(self.backward_graph),
            ),
            dim=-1,
        )
        parts.append(graph[None, None].expand(batch, time, -1, -1))
        parts.append(self.adaptive_embedding[:time][None].expand(batch, -1, -1, -1))
        z = self.fusion(torch.cat(parts, dim=-1))
        for block in self.blocks:
            z = block(z)
        return z


class FutureQueryPredictor(nn.Module):
    """Predict a complete latent horizon from history-only cross-attention queries."""

    def __init__(
        self,
        dim: int,
        heads: int,
        depth: int,
        dropout: float,
        max_horizon: int,
    ) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("latent dimension must be divisible by transformer heads")
        self.max_horizon = max_horizon
        self.future_queries = nn.Parameter(torch.empty(max_horizon, dim))
        nn.init.normal_(self.future_queries, std=0.02)
        self.context_blocks = nn.ModuleList(
            FactorizedSpatioTemporalBlock(dim, heads, dropout) for _ in range(depth)
        )
        self.query_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.cross_attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.future_blocks = nn.ModuleList(
            FactorizedSpatioTemporalBlock(dim, heads, dropout) for _ in range(depth)
        )
        self.condition_gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
        self.delta_head = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim)
        )

    def _encode_context(self, context: Tensor, *, causal: bool) -> Tensor:
        encoded = context
        for block in self.context_blocks:
            encoded = block(encoded, causal=causal)
        return encoded

    def teacher_forced(self, z: Tensor) -> Tensor:
        if z.shape[1] < 2:
            raise ValueError("each hierarchy level needs at least two time steps")
        context = z[:, :-1]
        encoded = self._encode_context(context, causal=True)
        return context + self.delta_head(encoded)

    def forecast(
        self,
        context: Tensor,
        horizon: int,
        upper_condition: Tensor | None = None,
    ) -> Tensor:
        if not 1 <= horizon <= self.max_horizon:
            raise ValueError(f"horizon must be in [1, {self.max_horizon}]")
        encoded = self._encode_context(context, causal=False)
        batch, time, nodes, dim = encoded.shape
        memory = self.context_norm(encoded).permute(0, 2, 1, 3).reshape(
            batch * nodes, time, dim
        )
        last = encoded[:, -1:].expand(-1, horizon, -1, -1)
        query = last + self.future_queries[:horizon][None, :, None, :]
        flat_query = self.query_norm(query).permute(0, 2, 1, 3).reshape(
            batch * nodes, horizon, dim
        )
        predicted, _ = self.cross_attention(
            flat_query, memory, memory, need_weights=False
        )
        predicted = predicted.reshape(batch, nodes, horizon, dim).permute(0, 2, 1, 3)
        predicted = last + self.delta_head(predicted)
        if upper_condition is not None:
            if upper_condition.shape != predicted.shape:
                raise ValueError("upper_condition shape must match the predicted latent shape")
            gate = self.condition_gate(torch.cat((predicted, upper_condition), dim=-1))
            predicted = predicted + gate * upper_condition
        for block in self.future_blocks:
            predicted = block(predicted, causal=True)
        return predicted


@dataclass(frozen=True)
class PriorTrafficHJEPAConfig(TrafficHJEPAConfig):
    value_channels: tuple[int, ...] = (0,)
    time_of_day_channel: int | None = None
    day_of_week_channel: int | None = None
    steps_per_day: int = 288
    mtca_kernels: tuple[int, ...] = (1, 3, 5, 7, 9)
    transformer_heads: int = 4
    predictor_depth: int = 1
    time_embedding_dim: int = 8
    graph_embedding_dim: int = 16
    adaptive_embedding_dim: int = 16
    max_history: int = 288
    max_horizon: int = 288
    top_down: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if any(dim % self.transformer_heads for dim in self.latent_dims):
            raise ValueError("every latent dimension must be divisible by transformer_heads")


class PriorAwareTrafficHJEPA(nn.Module):
    """ASTPKE-inspired encoder with top-down hierarchical JEPA future prediction."""

    def __init__(self, config: PriorTrafficHJEPAConfig, adjacency: Tensor) -> None:
        super().__init__()
        self.config = config
        if adjacency.shape != (config.num_nodes, config.num_nodes):
            raise ValueError("adjacency shape does not match config.num_nodes")
        normalized_adjacency = normalize_adjacency(adjacency)
        self.register_buffer("adjacency", normalized_adjacency)
        self.level1_encoder = PriorAwareTrafficEncoder(
            input_dim=config.input_dim,
            value_channels=config.value_channels,
            dim=config.latent_dims[0],
            num_nodes=config.num_nodes,
            adjacency=adjacency,
            time_of_day_channel=config.time_of_day_channel,
            day_of_week_channel=config.day_of_week_channel,
            steps_per_day=config.steps_per_day,
            time_dim=config.time_embedding_dim,
            graph_dim=config.graph_embedding_dim,
            adaptive_dim=config.adaptive_embedding_dim,
            kernels=config.mtca_kernels,
            depth=config.encoder_depth,
            heads=config.transformer_heads,
            dropout=config.dropout,
            max_history=config.max_history,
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
            FutureQueryPredictor(
                dim=dim,
                heads=config.transformer_heads,
                depth=config.predictor_depth,
                dropout=config.dropout,
                max_horizon=config.max_horizon,
            )
            for dim in config.latent_dims
        )
        self.top_down_projections = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(config.latent_dims[level]),
                nn.Linear(config.latent_dims[level], config.latent_dims[level - 1]),
            )
            for level in range(1, len(config.latent_dims))
        )
        calendar_dim = config.time_embedding_dim * sum(
            channel is not None
            for channel in (config.time_of_day_channel, config.day_of_week_channel)
        )
        self.future_calendar_projection = (
            nn.Sequential(
                nn.LayerNorm(calendar_dim),
                nn.Linear(calendar_dim, config.latent_dims[0]),
            )
            if calendar_dim
            else None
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
        latents = [self.level1_encoder(x)]
        for encoder in self.upper_encoders:
            latents.append(encoder(latents[-1], self.adjacency))
        return tuple(latents)

    def _level_horizons(self, horizon: int) -> list[int]:
        lengths = [horizon]
        for window, stride in zip(
            self.config.hierarchy_windows, self.config.hierarchy_strides
        ):
            if lengths[-1] < window:
                raise ValueError("forecast horizon is too short for the configured hierarchy")
            lengths.append(1 + (lengths[-1] - window) // stride)
        return lengths

    @staticmethod
    def _resize_time(condition: Tensor, length: int) -> Tensor:
        if condition.shape[1] == length:
            return condition
        batch, time, nodes, dim = condition.shape
        sequence = condition.permute(0, 2, 3, 1).reshape(batch * nodes, dim, time)
        resized = F.interpolate(sequence, size=length, mode="linear", align_corners=False)
        return resized.reshape(batch, nodes, dim, length).permute(0, 3, 1, 2)

    def forward(
        self,
        x: Tensor,
        forecast_horizon: int | None = None,
        future_inputs: Tensor | None = None,
    ) -> TrafficHJEPAOutput:
        horizon = forecast_horizon or self.config.forecast_horizon
        latents = self.encode(x)
        latent_predictions = tuple(
            predictor.teacher_forced(z) for predictor, z in zip(self.predictors, latents)
        )
        level_horizons = self._level_horizons(horizon)
        future: list[Tensor | None] = [None] * len(latents)
        upper_condition = None
        future_calendar_condition = None
        if future_inputs is not None and self.future_calendar_projection is not None:
            calendar = self.level1_encoder.calendar_embedding(future_inputs)
            if calendar is not None:
                future_calendar_condition = self.future_calendar_projection(calendar)
        for level in reversed(range(len(latents))):
            level_condition = upper_condition
            if level == 0 and future_calendar_condition is not None:
                level_condition = (
                    future_calendar_condition
                    if level_condition is None
                    else level_condition + future_calendar_condition
                )
            future[level] = self.predictors[level].forecast(
                latents[level], level_horizons[level], level_condition
            )
            if level > 0:
                projected = self.top_down_projections[level - 1](future[level])
                upper_condition = (
                    self._resize_time(projected, level_horizons[level - 1])
                    if self.config.top_down
                    else None
                )
        future_latents = tuple(item for item in future if item is not None)
        forecast = self.forecast_head(future_latents[0])
        future_targets = self.encode(future_inputs) if future_inputs is not None else ()
        return TrafficHJEPAOutput(
            forecast=forecast,
            latents=latents,
            latent_predictions=latent_predictions,
            future_level1_latents=future_latents[0],
            future_latents=future_latents,
            future_latent_targets=future_targets,
        )

