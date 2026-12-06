import torch

from traffic_jepa import (
    PriorAwareTrafficHJEPA,
    PriorTrafficHJEPAConfig,
    TrafficHJEPA,
    TrafficHJEPAConfig,
    TrafficHJEPALoss,
)


def test_forward_shapes_and_backward() -> None:
    torch.manual_seed(0)
    batch, history, nodes, horizon = 2, 24, 8, 6
    adjacency = torch.eye(nodes)
    config = TrafficHJEPAConfig(
        num_nodes=nodes,
        input_dim=2,
        output_dim=1,
        latent_dims=(16, 24, 32),
        hierarchy_strides=(3, 2),
        hierarchy_windows=(3, 2),
        forecast_horizon=horizon,
        dropout=0.0,
    )
    model = TrafficHJEPA(config, adjacency)
    x = torch.randn(batch, history, nodes, 2)
    target = torch.randn(batch, horizon, nodes, 1)

    output = model(x)
    assert output.forecast.shape == target.shape
    assert [z.shape[1] for z in output.latents] == [24, 8, 4]

    losses = TrafficHJEPALoss()(output, target)
    losses["loss"].backward()
    assert model.level1_encoder.input_proj.weight.grad is not None


def test_rejects_too_short_hierarchy_input() -> None:
    config = TrafficHJEPAConfig(
        num_nodes=4,
        latent_dims=(8, 12, 16),
        hierarchy_strides=(3, 2),
        hierarchy_windows=(3, 2),
    )
    model = TrafficHJEPA(config, torch.eye(4))
    x = torch.randn(1, 5, 4, 1)
    try:
        model(x)
    except ValueError as error:
        assert "shorter than hierarchy window" in str(error)
    else:
        raise AssertionError("expected a short-sequence ValueError")


def test_prior_hjepa_uses_top_level_for_future_forecast() -> None:
    torch.manual_seed(0)
    batch, history, nodes, horizon = 2, 8, 4, 8
    config = PriorTrafficHJEPAConfig(
        num_nodes=nodes,
        input_dim=3,
        output_dim=1,
        latent_dims=(8, 12, 16),
        hierarchy_strides=(2, 2),
        hierarchy_windows=(2, 2),
        forecast_horizon=horizon,
        value_channels=(0,),
        time_of_day_channel=1,
        day_of_week_channel=2,
        steps_per_day=12,
        mtca_kernels=(1, 3),
        transformer_heads=4,
        encoder_depth=1,
        upper_depth=1,
        predictor_depth=1,
        max_history=8,
        max_horizon=8,
        dropout=0.0,
    )
    model = PriorAwareTrafficHJEPA(config, torch.eye(nodes))
    x = torch.randn(batch, history, nodes, 3)
    future_x = torch.randn(batch, horizon, nodes, 3)
    x[..., 1] = torch.arange(history)[None, :, None] % 12
    future_x[..., 1] = torch.arange(horizon)[None, :, None] % 12
    x[..., 2] = 1
    future_x[..., 2] = 1

    output = model(x, future_inputs=future_x)
    assert output.forecast.shape == (batch, horizon, nodes, 1)
    assert [item.shape[1] for item in output.future_latents] == [8, 4, 2]
    assert [item.shape[1] for item in output.future_latent_targets] == [8, 4, 2]

    changed_future_values = future_x.clone()
    changed_future_values[..., 0] += 1000
    changed_output = model(x, future_inputs=changed_future_values)
    assert torch.allclose(output.forecast, changed_output.forecast)
    assert not torch.allclose(
        output.future_latent_targets[0], changed_output.future_latent_targets[0]
    )

    output.forecast.square().mean().backward()
    top_gradient = model.predictors[-1].cross_attention.in_proj_weight.grad
    assert top_gradient is not None
    assert torch.isfinite(top_gradient).all()
    assert top_gradient.abs().sum() > 0

