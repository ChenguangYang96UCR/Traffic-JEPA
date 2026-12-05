# Traffic-JEPA

A minimal Hierarchical JEPA research scaffold for road-network sensor forecasting. The model
preserves the node dimension, learns latent dynamics at multiple temporal scales, and uses a
supervised forecasting head to predict future traffic speed or flow.

## Current implementation

- Input shape: `[batch, history, nodes, features]`
- A level-1 encoder with graph-neighbour mixing and causal temporal convolutions
- A configurable temporal hierarchy with per-level `window` and `stride` values
- An independent causal latent predictor at each level
- Autoregressive level-1 latent rollout followed by a forecasting head
- Latent prediction loss, supervised Huber loss, and lightweight collapse regularization
- A synthetic traffic-diffusion smoke-training script

> `gaussian_collapse_regularizer` is an inexpensive SIGReg surrogate intended for early
> experiments. It constrains the mean, variance, and covariance of the embeddings; it is not an
> exact implementation of the sketched normality test used by the original H-JEPA paper.

## Installation and quick start

Python 3.10--3.12 is recommended:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python scripts/smoke_train.py --steps 20
pytest
```

## Using real traffic data

Prepare the following tensors:

- `x`: historical observations with shape `[B, T_in, N, F_in]`
- `y`: forecasting targets with shape `[B, T_out, N, F_out]`
- `adjacency`: road-network adjacency matrix with shape `[N, N]`

```python
from traffic_jepa import TrafficHJEPA, TrafficHJEPAConfig, TrafficHJEPALoss

config = TrafficHJEPAConfig(
    num_nodes=207,
    input_dim=3,       # e.g. speed + time of day + day of week
    output_dim=1,
    latent_dims=(64, 96, 128),
    hierarchy_strides=(3, 4),
    hierarchy_windows=(3, 4),
    forecast_horizon=12,
)
model = TrafficHJEPA(config, adjacency)
objective = TrafficHJEPALoss()

output = model(x)
losses = objective(output, y)
losses["loss"].backward()
```

Split the data chronologically into training, validation, and test sets. Compute normalization
statistics from the training split only. Calendar features may be supplied as input channels, but
variables that would be unknown at inference time must not leak into the model.

## Recommended research path

1. Add a METR-LA data loader, masked MAE, and the standard evaluation protocol.
2. Compare a single-level model, a multi-scale model with a shared latent space, and the current
   H-JEPA model with distinct latent spaces.
3. Add exact SIGReg, EMA/stop-gradient ablations, and conditioning on known future covariates.
4. Extend the experiments to PEMS-BAY, PEMS04/08, and LargeST.

