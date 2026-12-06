from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from .data import StandardScaler
from .metrics import horizon_metrics
from .model import TrafficHJEPA
from .objective import TrafficHJEPALoss


@dataclass(frozen=True)
class TrainerConfig:
    epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    patience: int = 15
    lr_patience: int = 5
    lr_factor: float = 0.5
    min_learning_rate: float = 1e-6
    amp: bool = False
    output_dir: str = "runs/default"


class TrafficTrainer:
    def __init__(
        self,
        model: TrafficHJEPA,
        objective: TrafficHJEPALoss,
        scaler: StandardScaler,
        target_channel: int,
        config: TrainerConfig,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.objective = objective.to(device)
        self.scaler = scaler
        self.target_channel = target_channel
        self.config = config
        self.device = device
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=config.lr_factor,
            patience=config.lr_patience,
            min_lr=config.min_learning_rate,
        )
        self.use_amp = config.amp and device.type == "cuda"
        self.grad_scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.start_epoch = 1
        self.best_val_mae = math.inf
        self.bad_epochs = 0

    def _move_batch(self, batch: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        return tuple(item.to(self.device, non_blocking=True) for item in batch)

    def _forward_batch(self, batch: tuple[Tensor, ...]):
        x, target, *optional = self._move_batch(batch)
        kwargs = {"forecast_horizon": target.shape[1]}
        if optional:
            kwargs["future_inputs"] = optional[0]
        return target, self.model(x, **kwargs)

    def _train_epoch(self, loader: DataLoader) -> dict[str, float]:
        self.model.train()
        totals: dict[str, float] = {}
        examples = 0
        for batch in loader:
            batch_size = batch[0].shape[0]
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp
            ):
                target, output = self._forward_batch(batch)
                losses = self.objective(output, target)
            if not torch.isfinite(losses["loss"]):
                components = ", ".join(
                    f"{name}={float(value.detach()):.6g}" for name, value in losses.items()
                )
                raise FloatingPointError(
                    f"non-finite training loss before backward ({components}). "
                    "Check the data and mixed-precision-sensitive loss terms."
                )
            self.grad_scaler.scale(losses["loss"]).backward()
            self.grad_scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()

            examples += batch_size
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach()) * batch_size
        return {name: value / examples for name, value in totals.items()}

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        predictions = []
        targets = []
        loss_total = 0.0
        examples = 0
        for batch in loader:
            target, output = self._forward_batch(batch)
            losses = self.objective(output, target)
            batch_size = batch[0].shape[0]
            loss_total += float(losses["loss"]) * batch_size
            examples += batch_size
            predictions.append(output.forecast.cpu())
            targets.append(target.cpu())

        prediction = self.scaler.inverse_target(torch.cat(predictions), self.target_channel)
        target = self.scaler.inverse_target(torch.cat(targets), self.target_channel)
        metrics = horizon_metrics(prediction, target)
        metrics["loss"] = loss_total / examples
        return metrics

    def _checkpoint_state(self, epoch: int) -> dict[str, object]:
        return {
            "epoch": epoch,
            "best_val_mae": self.best_val_mae,
            "bad_epochs": self.bad_epochs,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "grad_scaler": self.grad_scaler.state_dict(),
            "model_config": asdict(self.model.config),
            "trainer_config": asdict(self.config),
            "data_scaler": self.scaler.state_dict(),
            "target_channel": self.target_channel,
        }

    def _save_checkpoint(self, filename: str, epoch: int) -> None:
        destination = self.output_dir / filename
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        torch.save(self._checkpoint_state(epoch), temporary)
        os.replace(temporary, destination)

    def load_checkpoint(self, path: str | Path, *, optimizer: bool = True) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model"])
        self.best_val_mae = float(checkpoint.get("best_val_mae", math.inf))
        self.bad_epochs = int(checkpoint.get("bad_epochs", 0))
        self.start_epoch = int(checkpoint["epoch"]) + 1
        if optimizer:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.scheduler.load_state_dict(checkpoint["scheduler"])
            self.grad_scaler.load_state_dict(checkpoint["grad_scaler"])

    def _append_log(self, record: dict[str, object]) -> None:
        with (self.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
    ) -> dict[str, float]:
        for epoch in range(self.start_epoch, self.config.epochs + 1):
            started = perf_counter()
            train_metrics = self._train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)
            self.scheduler.step(val_metrics["mae"])

            improved = val_metrics["mae"] < self.best_val_mae
            if improved:
                self.best_val_mae = val_metrics["mae"]
                self.bad_epochs = 0
            else:
                self.bad_epochs += 1

            record = {
                "epoch": epoch,
                "seconds": round(perf_counter() - started, 3),
                "learning_rate": self.optimizer.param_groups[0]["lr"],
                "train": train_metrics,
                "validation": val_metrics,
            }
            self._append_log(record)
            print(
                f"epoch={epoch:03d} train_loss={train_metrics['loss']:.5f} "
                f"forecast={train_metrics['forecast_loss']:.5f} "
                f"latent={train_metrics['latent_loss']:.5f} "
                f"future_latent={train_metrics['future_latent_loss']:.5f} "
                f"reg={train_metrics['regularizer_loss']:.5f} "
                f"val_mae={val_metrics['mae']:.5f} val_rmse={val_metrics['rmse']:.5f} "
                f"lr={self.optimizer.param_groups[0]['lr']:.2e} "
                f"seconds={record['seconds']:.1f}",
                flush=True,
            )

            self._save_checkpoint("last.pt", epoch)
            if improved:
                self._save_checkpoint("best.pt", epoch)
            if self.bad_epochs >= self.config.patience:
                print(f"early stopping after {self.bad_epochs} epochs without improvement")
                break

        best_path = self.output_dir / "best.pt"
        if not best_path.exists():
            raise RuntimeError("training did not produce a best checkpoint")
        self.load_checkpoint(best_path, optimizer=False)
        test_metrics = self.evaluate(test_loader)
        with (self.output_dir / "test_metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(test_metrics, handle, indent=2, sort_keys=True)
        print(
            f"test_mae={test_metrics['mae']:.5f} test_rmse={test_metrics['rmse']:.5f} "
            f"test_mape={test_metrics['mape']:.3f}%",
            flush=True,
        )
        return test_metrics

