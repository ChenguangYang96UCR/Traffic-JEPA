import torch

from traffic_jepa import TrafficHJEPA, TrafficHJEPAConfig, TrafficHJEPALoss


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

