from __future__ import annotations

import torch
from torch import Tensor


def valid_mask(target: Tensor) -> Tensor:
    return torch.isfinite(target)


def masked_huber_loss(prediction: Tensor, target: Tensor, delta: float = 1.0) -> Tensor:
    # Keep the large masked reduction in FP32 under CUDA AMP.
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        prediction_float = prediction.float()
        target_float = target.float()
        mask = valid_mask(target_float)
        safe_target = torch.where(mask, target_float, prediction_float.detach())
        error = (prediction_float - safe_target).abs()
        loss = torch.where(
            error < delta,
            0.5 * error.square(),
            delta * (error - 0.5 * delta),
        )
        return (
            loss.masked_select(mask).mean()
            if mask.any()
            else prediction_float.sum() * 0.0
        )


def regression_metrics(prediction: Tensor, target: Tensor) -> dict[str, float]:
    mask = valid_mask(target)
    if not mask.any():
        return {"mae": float("nan"), "rmse": float("nan"), "mape": float("nan")}
    error = prediction[mask] - target[mask]
    mae = error.abs().mean()
    rmse = error.square().mean().sqrt()

    mape_mask = mask & (target.abs() > 1e-5)
    if mape_mask.any():
        mape = ((prediction[mape_mask] - target[mape_mask]).abs() / target[mape_mask].abs()).mean()
        mape_value = 100.0 * mape.item()
    else:
        mape_value = float("nan")
    return {"mae": mae.item(), "rmse": rmse.item(), "mape": mape_value}


def horizon_metrics(prediction: Tensor, target: Tensor) -> dict[str, float]:
    metrics = regression_metrics(prediction, target)
    for index in range(prediction.shape[1]):
        for name, value in regression_metrics(
            prediction[:, index : index + 1], target[:, index : index + 1]
        ).items():
            metrics[f"{name}@{index + 1}"] = value
    return metrics

