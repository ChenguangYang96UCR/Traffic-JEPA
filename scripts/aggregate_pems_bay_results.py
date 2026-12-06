"""Aggregate multi-seed PEMS-BAY metrics and compare with reported baselines."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

REFERENCE_URL = "https://www.ijcai.org/proceedings/2026/0368.pdf"
HORIZONS = ((3, "15m"), (6, "30m"), (12, "60m"))
METRICS = ("mae", "rmse", "mape")

# Reported PEMS-BAY results from the consistent comparison table in ASTPKEFormer.
# These are literature values, not reruns in this repository.
BASELINES = {
    "Graph WaveNet": {
        "mae@3": 1.30,
        "rmse@3": 2.73,
        "mape@3": 2.71,
        "mae@6": 1.62,
        "rmse@6": 3.67,
        "mape@6": 3.61,
        "mae@12": 1.94,
        "rmse@12": 4.49,
        "mape@12": 4.57,
    },
    "AGCRN": {
        "mae@3": 1.39,
        "rmse@3": 2.93,
        "mape@3": 3.04,
        "mae@6": 1.72,
        "rmse@6": 3.92,
        "mape@6": 3.95,
        "mae@12": 2.00,
        "rmse@12": 4.65,
        "mape@12": 4.72,
    },
    "STID": {
        "mae@3": 1.31,
        "rmse@3": 2.78,
        "mape@3": 2.77,
        "mae@6": 1.63,
        "rmse@6": 3.70,
        "mape@6": 3.70,
        "mae@12": 1.91,
        "rmse@12": 4.34,
        "mape@12": 4.50,
    },
    "MegaCRN": {
        "mae@3": 1.29,
        "rmse@3": 2.72,
        "mape@3": 2.70,
        "mae@6": 1.62,
        "rmse@6": 3.71,
        "mape@6": 3.67,
        "mae@12": 1.93,
        "rmse@12": 4.54,
        "mape@12": 4.67,
    },
    "GMAN": {
        "mae@3": 1.34,
        "rmse@3": 2.89,
        "mape@3": 2.85,
        "mae@6": 1.62,
        "rmse@6": 3.71,
        "mape@6": 3.67,
        "mae@12": 1.87,
        "rmse@12": 4.29,
        "mape@12": 4.40,
    },
    "STAEformer": {
        "mae@3": 1.30,
        "rmse@3": 2.78,
        "mape@3": 2.77,
        "mae@6": 1.61,
        "rmse@6": 3.68,
        "mape@6": 3.66,
        "mae@12": 1.87,
        "rmse@12": 4.33,
        "mape@12": 4.44,
    },
    "HimNet": {
        "mae@3": 1.27,
        "rmse@3": 2.69,
        "mape@3": 2.71,
        "mae@6": 1.62,
        "rmse@6": 3.64,
        "mape@6": 3.55,
        "mae@12": 1.86,
        "rmse@12": 4.34,
        "mape@12": 4.37,
    },
    "ASTPKEFormer": {
        "mae@3": 1.29,
        "rmse@3": 2.75,
        "mape@3": 2.69,
        "mae@6": 1.59,
        "rmse@6": 3.62,
        "mape@6": 3.55,
        "mae@12": 1.86,
        "rmse@12": 4.29,
        "mape@12": 4.40,
    },
}


def required_keys() -> list[str]:
    return [f"{metric}@{step}" for step, _ in HORIZONS for metric in METRICS]


def load_run(run_dir: Path) -> dict[str, object]:
    metrics_path = run_dir / "test_metrics.json"
    config_path = run_dir / "config.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"missing completed-run metrics: {metrics_path}")
    with metrics_path.open(encoding="utf-8") as handle:
        metrics = json.load(handle)
    missing = [key for key in required_keys() if key not in metrics]
    if missing:
        raise ValueError(f"{metrics_path} is missing horizon-12 metrics: {missing}")

    seed: int | str = run_dir.name
    if config_path.exists():
        with config_path.open(encoding="utf-8") as handle:
            config = json.load(handle)
        seed = config.get("arguments", {}).get("seed", seed)
    return {"run_dir": str(run_dir), "seed": seed, "metrics": metrics}


def aggregate(runs: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for key in required_keys() + ["mae", "rmse", "mape"]:
        values = np.asarray([run["metrics"][key] for run in runs], dtype=np.float64)
        result[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        }
    return result


def format_value(summary: dict[str, dict[str, float]], key: str) -> str:
    precision = 3 if key.startswith("mape") else 4
    value = summary[key]
    return f"{value['mean']:.{precision}f} ± {value['std']:.{precision}f}"


def write_csv(
    path: Path, summary: dict[str, dict[str, float]], model_name: str
) -> None:
    keys = required_keys()
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "source", *keys])
        writer.writeheader()
        for model, values in BASELINES.items():
            writer.writerow({"model": model, "source": "reported", **values})
        writer.writerow(
            {
                "model": model_name,
                "source": "this run (mean)",
                **{key: summary[key]["mean"] for key in keys},
            }
        )
        writer.writerow(
            {
                "model": model_name,
                "source": "this run (std)",
                **{key: summary[key]["std"] for key in keys},
            }
        )


def write_markdown(
    path: Path,
    runs: list[dict[str, object]],
    summary: dict[str, dict[str, float]],
    model_name: str,
) -> None:
    lines = [
        "# PEMS-BAY baseline comparison",
        "",
        f"{model_name} values are mean ± sample standard deviation across seeds. Literature ",
        f"values are reported results from [ASTPKEFormer]({REFERENCE_URL}), not reruns in this ",
        "repository. All horizons use 5-minute PEMS-BAY intervals.",
        "",
        "| Model | 15m MAE | 15m RMSE | 30m MAE | 30m RMSE | 60m MAE | 60m RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model, values in BASELINES.items():
        lines.append(
            f"| {model} | {values['mae@3']:.2f} | {values['rmse@3']:.2f} | "
            f"{values['mae@6']:.2f} | {values['rmse@6']:.2f} | "
            f"{values['mae@12']:.2f} | {values['rmse@12']:.2f} |"
        )
    lines.append(
        f"| **{model_name}** | "
        + " | ".join(
            format_value(summary, key)
            for key in ("mae@3", "rmse@3", "mae@6", "rmse@6", "mae@12", "rmse@12")
        )
        + " |"
    )
    lines.extend(
        [
            "",
            "## MAPE comparison",
            "",
            "| Model | 15m MAPE | 30m MAPE | 60m MAPE |",
            "|---|---:|---:|---:|",
        ]
    )
    for model, values in BASELINES.items():
        lines.append(
            f"| {model} | {values['mape@3']:.2f}% | {values['mape@6']:.2f}% | "
            f"{values['mape@12']:.2f}% |"
        )
    lines.append(
        f"| **{model_name}** | "
        + " | ".join(format_value(summary, key) + "%" for key in ("mape@3", "mape@6", "mape@12"))
        + " |"
    )
    lines.extend(
        [
            "",
            f"## Per-seed {model_name} results",
            "",
            "| Seed | 15m MAE | 30m MAE | 60m MAE | Avg MAE | Avg RMSE | Avg MAPE |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for run in runs:
        metrics = run["metrics"]
        lines.append(
            f"| {run['seed']} | {metrics['mae@3']:.4f} | {metrics['mae@6']:.4f} | "
            f"{metrics['mae@12']:.4f} | {metrics['mae']:.4f} | "
            f"{metrics['rmse']:.4f} | {metrics['mape']:.3f}% |"
        )
    lines.extend(
        [
            "",
            "## Interpretation notes",
            "",
            "- Lower is better for every metric.",
            "- Compare horizon-specific values (`@3`, `@6`, `@12`), not a 6-step "
            "average against a 12-step average.",
            "- Reported baselines may differ in preprocessing, masking, implementation, "
            "and random seeds.",
            "- For a strict claim, rerun selected baselines under the same data loader and "
            "metric code.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-name", default="Traffic H-JEPA")
    args = parser.parse_args()

    runs = [load_run(path) for path in args.runs]
    summary = aggregate(runs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump({"runs": runs, "aggregate": summary}, handle, indent=2, sort_keys=True)
    write_csv(args.output_dir / "baseline_comparison.csv", summary, args.model_name)
    write_markdown(
        args.output_dir / "baseline_comparison.md", runs, summary, args.model_name
    )
    print(f"wrote comparison reports to {args.output_dir}")
    print(
        f"{args.model_name}: "
        f"15m MAE={format_value(summary, 'mae@3')}, "
        f"30m MAE={format_value(summary, 'mae@6')}, "
        f"60m MAE={format_value(summary, 'mae@12')}"
    )


if __name__ == "__main__":
    main()

