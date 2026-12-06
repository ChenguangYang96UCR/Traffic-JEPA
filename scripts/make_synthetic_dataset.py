"""Create a file-backed traffic dataset for end-to-end pipeline testing."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/synthetic")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--nodes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    adjacency = np.zeros((args.nodes, args.nodes), dtype=np.float32)
    index = np.arange(args.nodes)
    adjacency[index, (index + 1) % args.nodes] = 1.0
    adjacency[index, (index - 1) % args.nodes] = 1.0
    diffusion = adjacency / adjacency.sum(axis=1, keepdims=True)

    state = rng.normal(scale=0.2, size=args.nodes).astype(np.float32)
    values = []
    for step in range(args.steps):
        daily = 0.5 * np.sin(2 * np.pi * step / 288)
        rush_hour = 0.25 * np.sin(4 * np.pi * step / 288)
        state = 0.72 * state + 0.22 * diffusion.dot(state) + daily + rush_hour
        state += rng.normal(scale=0.03, size=args.nodes)
        time_of_day = np.full(args.nodes, (step % 288) / 288, dtype=np.float32)
        values.append(np.stack((state, time_of_day), axis=-1))
    data = np.asarray(values, dtype=np.float32)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "traffic.npz", data=data)
    np.save(output_dir / "adjacency.npy", adjacency)
    print(f"wrote {output_dir / 'traffic.npz'} with shape {data.shape}")
    print(f"wrote {output_dir / 'adjacency.npy'} with shape {adjacency.shape}")


if __name__ == "__main__":
    main()

