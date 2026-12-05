"""Train Traffic H-JEPA for a few steps on a synthetic diffusion process."""

from __future__ import annotations

import argparse

import torch

from traffic_jepa import (
    TrafficHJEPA,
    TrafficHJEPAConfig,
    TrafficHJEPALoss,
)


def ring_adjacency(num_nodes: int) -> torch.Tensor:
    adjacency = torch.zeros(num_nodes, num_nodes)
    index = torch.arange(num_nodes)
    adjacency[index, (index + 1) % num_nodes] = 1
    adjacency[index, (index - 1) % num_nodes] = 1
    return adjacency


def synthetic_batch(
    batch_size: int,
    history: int,
    horizon: int,
    adjacency: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    total = history + horizon
    state = torch.randn(batch_size, adjacency.shape[0], device=device) * 0.2
    adjacency = adjacency.to(device)
    degree = adjacency.sum(-1, keepdim=True).clamp_min(1)
    diffusion = adjacency / degree
    values = []
    for step in range(total):
        periodic = 0.15 * torch.sin(torch.tensor(step / 4.0, device=device))
        state = 0.75 * state + 0.2 * (state @ diffusion.T) + periodic
        state = state + 0.01 * torch.randn_like(state)
        values.append(state)
    sequence = torch.stack(values, dim=1).unsqueeze(-1)
    return sequence[:, :history], sequence[:, history:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    torch.manual_seed(7)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_nodes, history, horizon = 16, 24, 12
    adjacency = ring_adjacency(num_nodes)
    config = TrafficHJEPAConfig(
        num_nodes=num_nodes,
        latent_dims=(32, 48, 64),
        hierarchy_strides=(3, 2),
        hierarchy_windows=(3, 2),
        forecast_horizon=horizon,
        dropout=0.0,
    )
    model = TrafficHJEPA(config, adjacency).to(device)
    objective = TrafficHJEPALoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)

    model.train()
    for step in range(1, args.steps + 1):
        history_x, target = synthetic_batch(
            args.batch_size, history, horizon, adjacency, device
        )
        output = model(history_x)
        losses = objective(output, target)
        optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 5 == 0:
            print(
                f"step={step:03d} loss={losses['loss'].item():.4f} "
                f"forecast={losses['forecast_loss'].item():.4f} "
                f"latent={losses['latent_loss'].item():.4f}"
            )


if __name__ == "__main__":
    main()

