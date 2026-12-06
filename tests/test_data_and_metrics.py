import numpy as np
import torch

from traffic_jepa import build_data_bundle, horizon_metrics, masked_huber_loss
from traffic_jepa.objective import gaussian_collapse_regularizer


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


def test_large_half_precision_regularizer_is_computed_in_float32() -> None:
    torch.manual_seed(0)
    # The raw FP16 covariance accumulation would exceed 65,504.
    latent = (8 * torch.randn(2, 4096, 4, 16)).half()
    regularizer = gaussian_collapse_regularizer(latent)
    assert regularizer.dtype == torch.float32
    assert torch.isfinite(regularizer)


def test_calendar_features_are_unscaled_and_future_inputs_are_returned() -> None:
    values = np.arange(96, dtype=np.float32)[:, None, None]
    bundle = build_data_bundle(
        values,
        history=8,
        horizon=4,
        batch_size=2,
        add_calendar_features=True,
        steps_per_day=12,
        start_time_index=3,
        start_day_of_week=6,
        return_future_inputs=True,
    )
    x, target, future_x = bundle.train_loader.dataset[0]
    assert x.shape == (8, 1, 3)
    assert target.shape == (4, 1, 1)
    assert future_x.shape == (4, 1, 3)
    assert x[0, 0, 1].item() == 3
    assert x[0, 0, 2].item() == 6
    assert future_x[0, 0, 1].item() == 11
    assert bundle.time_of_day_input_index == 1
    assert bundle.day_of_week_input_index == 2

