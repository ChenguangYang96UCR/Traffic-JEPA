"""End-to-end training entry point for Traffic H-JEPA."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from traffic_jepa import (
    PriorAwareTrafficHJEPA,
    PriorTrafficHJEPAConfig,
    TrafficHJEPA,
    TrafficHJEPAConfig,
    TrafficHJEPALoss,
    TrafficHJEPALossConfig,
    TrafficTrainer,
    TrainerConfig,
    build_data_bundle,
    load_array,
)


def integer_tuple(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item) for item in value.split(",") if item)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from error
    if not result or min(result) < 1:
        raise argparse.ArgumentTypeError("all entries must be positive integers")
    return result


def channel_tuple(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item) for item in value.split(",") if item)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated channel indices") from error
    if not result or min(result) < 0:
        raise argparse.ArgumentTypeError("channel indices must be non-negative integers")
    return result


def null_value(value: str) -> float:
    return float("nan") if value.lower() == "nan" else float(value)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return device


def validate_hierarchy(history: int, windows: tuple[int, ...], strides: tuple[int, ...]) -> None:
    length = history
    for level, (window, stride) in enumerate(zip(windows, strides), start=2):
        if length < window:
            raise ValueError(f"history is too short for level {level} window={window}")
        length = 1 + (length - window) // stride
        if length < 2:
            raise ValueError(
                f"level {level} has only {length} time step; increase --history or reduce "
                "--hierarchy-windows/--hierarchy-strides"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help=".npy/.npz array [time, nodes, features]")
    parser.add_argument("--data-key", default="data")
    parser.add_argument("--adjacency", help="optional .npy/.npz adjacency [nodes, nodes]")
    parser.add_argument("--adjacency-key", default="adjacency")
    parser.add_argument("--input-channels", type=channel_tuple)
    parser.add_argument("--target-channel", type=int, default=0)
    parser.add_argument("--null-value", type=null_value, default=float("nan"))
    parser.add_argument(
        "--architecture",
        choices=("baseline", "prior_hjepa"),
        default="baseline",
        help="baseline scaffold or ASTPKE-inspired top-down hierarchical model",
    )
    parser.add_argument("--calendar-features", action="store_true")
    parser.add_argument("--steps-per-day", type=int, default=288)
    parser.add_argument("--start-time-index", type=int, default=0)
    parser.add_argument(
        "--start-day-of-week",
        type=int,
        default=0,
        help="weekday of the first sample using Monday=0 and Sunday=6",
    )
    parser.add_argument("--history", type=int, default=24)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument("--latent-dims", type=integer_tuple, default=(64, 96, 128))
    parser.add_argument("--hierarchy-strides", type=integer_tuple, default=(3, 4))
    parser.add_argument("--hierarchy-windows", type=integer_tuple, default=(3, 4))
    parser.add_argument("--encoder-depth", type=int, default=2)
    parser.add_argument("--upper-depth", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--mtca-kernels", type=integer_tuple, default=(1, 3, 5, 7, 9))
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--predictor-depth", type=int, default=1)
    parser.add_argument("--time-embedding-dim", type=int, default=8)
    parser.add_argument("--graph-embedding-dim", type=int, default=16)
    parser.add_argument("--adaptive-embedding-dim", type=int, default=16)
    parser.add_argument(
        "--top-down",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="condition fine future latents on projected coarse future latents",
    )

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument("--forecast-weight", type=float, default=1.0)
    parser.add_argument("--latent-weight", type=float, default=0.25)
    parser.add_argument("--future-latent-weight", type=float, default=0.25)
    parser.add_argument("--regularizer-weight", type=float, default=0.01)
    parser.add_argument("--detach-latent-targets", action="store_true")

    parser.add_argument("--output-dir", default="runs/traffic_hjepa")
    parser.add_argument("--resume", help="checkpoint path, or 'auto' for output-dir/last.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    validate_hierarchy(args.history, args.hierarchy_windows, args.hierarchy_strides)
    if args.architecture == "prior_hjepa":
        validate_hierarchy(args.horizon, args.hierarchy_windows, args.hierarchy_strides)
    if len(args.latent_dims) != len(args.hierarchy_strides) + 1:
        raise ValueError("--latent-dims must contain exactly one more entry than hierarchy strides")
    if len(args.hierarchy_windows) != len(args.hierarchy_strides):
        raise ValueError("hierarchy windows and strides must have equal lengths")

    raw_data = load_array(args.data, args.data_key)
    if raw_data.ndim == 2:
        raw_data = raw_data[..., None]
    input_channels = args.input_channels or tuple(range(raw_data.shape[-1]))
    bundle = build_data_bundle(
        raw_data,
        history=args.history,
        horizon=args.horizon,
        batch_size=args.batch_size,
        input_channels=input_channels,
        target_channel=args.target_channel,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        null_value=args.null_value,
        num_workers=args.num_workers,
        seed=args.seed,
        add_calendar_features=args.calendar_features,
        steps_per_day=args.steps_per_day,
        start_time_index=args.start_time_index,
        start_day_of_week=args.start_day_of_week,
        return_future_inputs=args.architecture == "prior_hjepa",
    )

    if args.adjacency:
        adjacency = torch.from_numpy(
            load_array(args.adjacency, args.adjacency_key).astype(np.float32)
        )
    else:
        print("warning: no adjacency supplied; using an identity graph", flush=True)
        adjacency = torch.eye(bundle.num_nodes)

    common_model_arguments = {
        "num_nodes": bundle.num_nodes,
        "input_dim": len(bundle.input_channels),
        "output_dim": 1,
        "latent_dims": args.latent_dims,
        "hierarchy_strides": args.hierarchy_strides,
        "hierarchy_windows": args.hierarchy_windows,
        "encoder_depth": args.encoder_depth,
        "upper_depth": args.upper_depth,
        "forecast_horizon": args.horizon,
        "dropout": args.dropout,
    }
    if args.architecture == "prior_hjepa":
        model_config = PriorTrafficHJEPAConfig(
            **common_model_arguments,
            value_channels=tuple(range(len(input_channels))),
            time_of_day_channel=bundle.time_of_day_input_index,
            day_of_week_channel=bundle.day_of_week_input_index,
            steps_per_day=args.steps_per_day,
            mtca_kernels=args.mtca_kernels,
            transformer_heads=args.transformer_heads,
            predictor_depth=args.predictor_depth,
            time_embedding_dim=args.time_embedding_dim,
            graph_embedding_dim=args.graph_embedding_dim,
            adaptive_embedding_dim=args.adaptive_embedding_dim,
            max_history=max(args.history, args.horizon),
            max_horizon=max(args.history, args.horizon),
            top_down=args.top_down,
        )
        model = PriorAwareTrafficHJEPA(model_config, adjacency)
    else:
        model_config = TrafficHJEPAConfig(**common_model_arguments)
        model = TrafficHJEPA(model_config, adjacency)
    loss_config = TrafficHJEPALossConfig(
        forecast_weight=args.forecast_weight,
        latent_weight=args.latent_weight,
        future_latent_weight=args.future_latent_weight,
        regularizer_weight=args.regularizer_weight,
        detach_latent_targets=args.detach_latent_targets,
    )
    trainer_config = TrainerConfig(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        gradient_clip=args.gradient_clip,
        patience=args.patience,
        lr_patience=args.lr_patience,
        lr_factor=args.lr_factor,
        min_learning_rate=args.min_learning_rate,
        amp=args.amp,
        output_dir=args.output_dir,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and (output_dir / "last.pt").exists():
        raise FileExistsError(
            f"{output_dir}/last.pt already exists; choose another --output-dir or use --resume auto"
        )
    run_config = {
        "arguments": vars(args),
        "model": asdict(model_config),
        "loss": asdict(loss_config),
        "trainer": asdict(trainer_config),
        "scaler": bundle.scaler.state_dict(),
        "split_points": bundle.split_points,
        "samples": {
            "train": len(bundle.train_loader.dataset),
            "validation": len(bundle.val_loader.dataset),
            "test": len(bundle.test_loader.dataset),
        },
    }
    # JSON has no NaN literal in strict mode; store the CLI representation as a string.
    run_config["arguments"]["null_value"] = str(args.null_value)
    with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2, sort_keys=True)

    device = resolve_device(args.device)
    print(
        f"device={device} nodes={bundle.num_nodes} features={len(bundle.input_channels)} "
        f"samples=train:{len(bundle.train_loader.dataset)} "
        f"val:{len(bundle.val_loader.dataset)} test:{len(bundle.test_loader.dataset)}",
        flush=True,
    )
    trainer = TrafficTrainer(
        model=model,
        objective=TrafficHJEPALoss(loss_config),
        scaler=bundle.scaler,
        target_channel=args.target_channel,
        config=trainer_config,
        device=device,
    )
    if args.resume:
        resume_path = output_dir / "last.pt" if args.resume == "auto" else Path(args.resume)
        trainer.load_checkpoint(resume_path)
        print(f"resumed from {resume_path} at epoch {trainer.start_epoch}", flush=True)
    trainer.fit(bundle.train_loader, bundle.val_loader, bundle.test_loader)


if __name__ == "__main__":
    main()

