import numpy as np
import torch

from traffic_jepa import build_data_bundle, horizon_metrics, masked_huber_loss


def test_chronological_splits_and_training_only_scaler() -> None:
    values = np.arange(120, dtype=np.float32)[:, None, None]
    bundle = build_data_bundle(
        values,
        history=12,
        horizon=6,
        batch_size=8,
        train_ratio=0.6,
        val_ratio=0.2,
    )
    assert bundle.split_points == (72, 96)
    assert np.isclose(bundle.scaler.mean[0], values[:72].mean())

    train_starts = bundle.train_loader.dataset.starts
    val_starts = bundle.val_loader.dataset.starts
    test_starts = bundle.test_loader.dataset.starts
    assert np.all(train_starts + 12 + 6 <= 72)
    assert np.all(val_starts + 12 >= 72)
    assert np.all(test_starts + 12 >= 96)


def test_masked_loss_and_metrics_ignore_nan_targets() -> None:
    prediction = torch.tensor([[[[1.0]], [[3.0]]]])
    target = torch.tensor([[[[2.0]], [[float("nan")]]]])
    loss = masked_huber_loss(prediction, target)
    assert torch.isclose(loss, torch.tensor(0.5))
    metrics = horizon_metrics(prediction, target)
    assert metrics["mae"] == 1.0
    assert metrics["rmse"] == 1.0

