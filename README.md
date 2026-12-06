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

The opt-in `prior_hjepa` architecture adds the traffic-specific components needed for a stronger
hierarchical experiment:

- ASTPKEFormer-inspired multi-scale temporal-channel alignment (MTCA)
- time-of-day, day-of-week, forward-graph, backward-graph, and adaptive embeddings
- factorized temporal and spatial Transformer attention
- direct future-latent prediction at every hierarchy level
- gated top-down conditioning from coarse future latents to fine future latents
- future latent targets used only by the loss; the prediction path receives history only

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

To verify the complete file-backed training path without downloading a public dataset:

```bash
python scripts/make_synthetic_dataset.py --output-dir data/synthetic
python scripts/train.py \
  --data data/synthetic/traffic.npz \
  --adjacency data/synthetic/adjacency.npy \
  --input-channels 0,1 \
  --target-channel 0 \
  --output-dir runs/synthetic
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

### File format

The training entry point accepts either:

- a `.npy` array with shape `[time, nodes, features]`; or
- a `.npz` archive containing that array under the `data` key.

The adjacency file must be a `.npy` square matrix or a `.npz` archive with an `adjacency` key.
Use `--data-key` and `--adjacency-key` for different archive keys. If no adjacency is supplied, the
trainer uses an identity graph and prints a warning.

Missing observations should be stored as `NaN`. For datasets that use another sentinel, pass, for
example, `--null-value 0`. Missing history is replaced by the normalized training mean, while
missing forecast targets are excluded from the loss and metrics.

### Full training command

```bash
python -u scripts/train.py \
  --data /path/to/traffic.npz \
  --data-key data \
  --adjacency /path/to/adjacency.npy \
  --input-channels 0,1,2 \
  --target-channel 0 \
  --history 24 \
  --horizon 12 \
  --latent-dims 64,96,128 \
  --hierarchy-strides 3,4 \
  --hierarchy-windows 3,4 \
  --batch-size 32 \
  --epochs 100 \
  --patience 15 \
  --learning-rate 1e-3 \
  --device cuda \
  --amp \
  --output-dir runs/metr_la
```

For a background job:

```bash
mkdir -p runs/metr_la
nohup python -u scripts/train.py [arguments above] > runs/metr_la/train.log 2>&1 &
tail -f runs/metr_la/train.log
```

Use a PyTorch build compatible with the installed NVIDIA driver. `--device auto` falls back to CPU
when CUDA is unavailable; `--device cuda` fails immediately instead of silently using CPU.

### Outputs and resuming

Each run directory contains:

- `config.json`: CLI, model, loss, split, and normalization configuration
- `metrics.jsonl`: one training/validation record per epoch
- `last.pt`: latest model, optimizer, scheduler, and AMP state
- `best.pt`: checkpoint with the lowest validation MAE
- `test_metrics.json`: overall and per-horizon MAE, RMSE, and MAPE

Resume an interrupted run with the same model and data arguments:

```bash
python scripts/train.py [same arguments] --epochs 150 --resume auto
```

The test set is evaluated only after training stops, using `best.pt`. Validation and test metrics
are inverse-transformed to the original traffic units.

### Mixed-precision safety

The masked forecasting reduction and collapse regularizer always run in FP32, even when `--amp` is
enabled. Large traffic batches can contain hundreds of thousands of node embeddings; accumulating
their covariance in FP16 can overflow before normalization. Training now fails immediately with a
component-wise diagnostic if a non-finite loss is detected, instead of allowing AMP to skip every
optimizer step silently.

## PEMS-BAY paper-comparison pipeline

Run the standard 12-step PEMS-BAY experiment for seeds 42, 43, and 44, then aggregate the
15/30/60-minute metrics and generate literature-baseline comparison reports:

```bash
mkdir -p runs/pems_bay_h12_p12_hjepa
nohup bash scripts/run_pems_bay_pipeline.sh \
  > runs/pems_bay_h12_p12_hjepa/pipeline.log 2>&1 &
tail -f runs/pems_bay_h12_p12_hjepa/pipeline.log
```

The pipeline runs one seed at a time on one GPU. Existing `last.pt` files are resumed; runs with an
existing `test_metrics.json` are skipped. Override settings with environment variables:

```bash
GPU_ID=1 EPOCHS=150 BATCH_SIZE=64 NUM_WORKERS=8 \
  OUTPUT_ROOT=runs/pems_bay_experiment_2 \
  bash scripts/run_pems_bay_pipeline.sh
```

Important variables include `DATA_PATH`, `ADJ_PATH`, `OUTPUT_ROOT`, `SEEDS`, `DEVICE`, `GPU_ID`,
`AMP`, `EPOCHS`, `BATCH_SIZE`, `NUM_WORKERS`, and `PYTHON_BIN`. The final `comparison/` directory
contains `summary.json`, `baseline_comparison.csv`, and `baseline_comparison.md`. Literature values
in the report are labeled as reported results rather than local reruns.

### Prior-aware hierarchical pipeline

Run the ASTPKE-inspired, top-down Traffic H-JEPA variant in a separate output directory:

```bash
mkdir -p runs/pems_bay_prior_hjepa
nohup bash scripts/run_pems_bay_prior_hjepa.sh \
  > runs/pems_bay_prior_hjepa/pipeline.log 2>&1 &
tail -f runs/pems_bay_prior_hjepa/pipeline.log
```

This pipeline appends categorical calendar features without normalizing them. PEMS-BAY begins on
Sunday, so it uses `--start-day-of-week 6` with Monday equal to zero. Its default batch size is 8
because spatial self-attention is substantially more memory intensive than the baseline graph
mixing block. Override `BATCH_SIZE`, `GPU_ID`, `EPOCHS`, and the other environment variables in the
same way as the baseline pipeline.

## Recommended research path

1. Add a METR-LA data loader, masked MAE, and the standard evaluation protocol.
2. Compare a single-level model, a multi-scale model with a shared latent space, and the current
   H-JEPA model with distinct latent spaces.
3. Add exact SIGReg, EMA/stop-gradient ablations, and conditioning on known future covariates.
4. Extend the experiments to PEMS-BAY, PEMS04/08, and LargeST.

