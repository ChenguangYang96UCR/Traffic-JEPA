from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .metrics import masked_huber_loss
from .model import TrafficHJEPAOutput


def gaussian_collapse_regularizer(z: Tensor, eps: float = 1e-4) -> Tensor:
    """A lightweight SIGReg surrogate using mean, variance, and covariance moments.

    The original H-JEPA uses a sketched normality test. This moment-based version is
    intentionally cheaper for the initial traffic prototype and should be compared
    against the exact SIGReg implementation in later experiments.
    """
    # AMP must be disabled here. For traffic batches, B*T*N can easily exceed
    # 200,000, and the unnormalized FP16 covariance product overflows before
    # division even when the final covariance value would be small.
    with torch.autocast(device_type=z.device.type, enabled=False):
        flat = z.float().reshape(-1, z.shape[-1])
        centered = flat - flat.mean(dim=0, keepdim=True)
        mean_loss = flat.mean(dim=0).square().mean()
        std = torch.sqrt(centered.var(dim=0, unbiased=False) + eps)
        variance_loss = F.relu(1.0 - std).mean()

        covariance = centered.T @ centered / max(flat.shape[0] - 1, 1)
        off_diagonal = covariance - torch.diag_embed(torch.diagonal(covariance))
        covariance_loss = off_diagonal.square().sum() / covariance.shape[0]
        return mean_loss + variance_loss + 0.01 * covariance_loss


@dataclass(frozen=True)
class TrafficHJEPALossConfig:
    forecast_weight: float = 1.0
    latent_weight: float = 0.25
    future_latent_weight: float = 0.25
    regularizer_weight: float = 0.01
    detach_latent_targets: bool = False


class TrafficHJEPALoss(nn.Module):
    def __init__(self, config: TrafficHJEPALossConfig | None = None) -> None:
        super().__init__()
        self.config = config or TrafficHJEPALossConfig()

    def forward(self, output: TrafficHJEPAOutput, target: Tensor) -> dict[str, Tensor]:
        if output.forecast.shape != target.shape:
            raise ValueError(
                f"forecast shape {tuple(output.forecast.shape)} does not match "
                f"target shape {tuple(target.shape)}"
            )
        forecast_loss = masked_huber_loss(output.forecast, target)

        latent_losses = []
        regularizer_losses = []
        for prediction, latent in zip(output.latent_predictions, output.latents):
            latent_target = latent[:, 1:]
            if self.config.detach_latent_targets:
                latent_target = latent_target.detach()
            latent_losses.append(F.mse_loss(prediction, latent_target))
            regularizer_losses.append(gaussian_collapse_regularizer(latent))

        latent_loss = torch.stack(latent_losses).mean()
        if output.future_latent_targets:
            if len(output.future_latents) != len(output.future_latent_targets):
                raise ValueError("future latent prediction and target levels do not match")
            future_latent_losses = []
            for prediction, latent_target in zip(
                output.future_latents, output.future_latent_targets
            ):
                if prediction.shape != latent_target.shape:
                    raise ValueError(
                        "future latent prediction shape "
                        f"{tuple(prediction.shape)} does not match target "
                        f"{tuple(latent_target.shape)}"
                    )
                if self.config.detach_latent_targets:
                    latent_target = latent_target.detach()
                future_latent_losses.append(F.mse_loss(prediction, latent_target))
            future_latent_loss = torch.stack(future_latent_losses).mean()
        else:
            future_latent_loss = forecast_loss.new_zeros(())
        regularizer_loss = torch.stack(regularizer_losses).mean()
        total = (
            self.config.forecast_weight * forecast_loss
            + self.config.latent_weight * latent_loss
            + self.config.future_latent_weight * future_latent_loss
            + self.config.regularizer_weight * regularizer_loss
        )
        return {
            "loss": total,
            "forecast_loss": forecast_loss.detach(),
            "latent_loss": latent_loss.detach(),
            "future_latent_loss": future_latent_loss.detach(),
            "regularizer_loss": regularizer_loss.detach(),
        }

