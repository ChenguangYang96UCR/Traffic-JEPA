from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def load_array(path: str | Path, key: str = "data") -> np.ndarray:
    """Load a time-series or adjacency array from .npy or .npz."""
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path)
    if path.suffix != ".npz":
        raise ValueError(f"expected a .npy or .npz file, got {path}")
    with np.load(path) as archive:
        if key in archive:
            return archive[key]
        if len(archive.files) == 1:
            return archive[archive.files[0]]
        raise KeyError(f"{path} contains keys {archive.files}; specify the intended key")


@dataclass(frozen=True)
class StandardScaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> StandardScaler:
        mean = np.nanmean(values, axis=(0, 1), dtype=np.float64).astype(np.float32)
        std = np.nanstd(values, axis=(0, 1), dtype=np.float64).astype(np.float32)
        if not np.all(np.isfinite(mean)):
            raise ValueError("at least one feature has no finite training observations")
        std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0).astype(np.float32)
        return cls(mean=mean, std=std)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.mean) / self.std).astype(np.float32)

    def inverse_target(self, values: torch.Tensor, channel: int) -> torch.Tensor:
        mean = torch.as_tensor(self.mean[channel], device=values.device, dtype=values.dtype)
        std = torch.as_tensor(self.std[channel], device=values.device, dtype=values.dtype)
        return values * std + mean

    def state_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


class TrafficWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        normalized_data: np.ndarray,
        starts: np.ndarray,
        history: int,
        horizon: int,
        input_channels: Sequence[int],
        target_channel: int,
    ) -> None:
        self.data = normalized_data
        self.starts = starts.astype(np.int64)
        self.history = history
        self.horizon = horizon
        self.input_channels = tuple(input_channels)
        self.target_channel = target_channel

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = int(self.starts[index])
        split = start + self.history
        x = self.data[start:split, :, self.input_channels]
        y = self.data[split : split + self.horizon, :, self.target_channel : self.target_channel + 1]
        # A normalized zero is the training mean and is a neutral fill value for missing history.
        x_tensor = torch.from_numpy(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0))
        return x_tensor, torch.from_numpy(y)


@dataclass
class TrafficDataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    scaler: StandardScaler
    num_nodes: int
    num_features: int
    split_points: tuple[int, int]


def _window_starts(
    length: int,
    history: int,
    horizon: int,
    train_end: int,
    val_end: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    starts = np.arange(0, length - history - horizon + 1, dtype=np.int64)
    target_start = starts + history
    target_end = target_start + horizon
    train = starts[target_end <= train_end]
    validation = starts[(target_start >= train_end) & (target_end <= val_end)]
    test = starts[(target_start >= val_end) & (target_end <= length)]
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError(
            "one chronological split contains no complete windows; reduce history/horizon "
            "or provide a longer time series"
        )
    return train, validation, test


def build_data_bundle(
    data: np.ndarray,
    *,
    history: int,
    horizon: int,
    batch_size: int,
    input_channels: Sequence[int] | None = None,
    target_channel: int = 0,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    null_value: float = float("nan"),
    num_workers: int = 0,
    seed: int = 42,
) -> TrafficDataBundle:
    if data.ndim == 2:
        data = data[..., None]
    if data.ndim != 3:
        raise ValueError("traffic data must have shape [time, nodes, features]")
    if history < 1 or horizon < 1:
        raise ValueError("history and horizon must be positive")
    if not 0 < train_ratio < 1 or not 0 < val_ratio < 1 or train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than one")

    data = data.astype(np.float32, copy=True)
    if np.isnan(null_value):
        data[~np.isfinite(data)] = np.nan
    else:
        data[np.isclose(data, null_value) | ~np.isfinite(data)] = np.nan

    length, num_nodes, num_features = data.shape
    input_channels = tuple(range(num_features)) if input_channels is None else tuple(input_channels)
    if not input_channels or min(input_channels) < 0 or max(input_channels) >= num_features:
        raise ValueError("input_channels are outside the available feature range")
    if target_channel < 0 or target_channel >= num_features:
        raise ValueError("target_channel is outside the available feature range")

    train_end = int(length * train_ratio)
    val_end = int(length * (train_ratio + val_ratio))
    scaler = StandardScaler.fit(data[:train_end])
    normalized = scaler.transform(data)
    train_starts, val_starts, test_starts = _window_starts(
        length, history, horizon, train_end, val_end
    )

    def dataset(starts: np.ndarray) -> TrafficWindowDataset:
        return TrafficWindowDataset(
            normalized, starts, history, horizon, input_channels, target_channel
        )

    generator = torch.Generator().manual_seed(seed)
    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
    }
    return TrafficDataBundle(
        train_loader=DataLoader(
            dataset(train_starts), shuffle=True, generator=generator, **loader_options
        ),
        val_loader=DataLoader(dataset(val_starts), shuffle=False, **loader_options),
        test_loader=DataLoader(dataset(test_starts), shuffle=False, **loader_options),
        scaler=scaler,
        num_nodes=num_nodes,
        num_features=num_features,
        split_points=(train_end, val_end),
    )

