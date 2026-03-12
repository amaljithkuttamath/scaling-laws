# scaling-laws

Do scaling laws hold at toy scale?

## Background

Kaplan et al. (2020) and Hoffmann et al. (2022, "Chinchilla") showed that LLM validation loss follows a power law with respect to model size:

```
L(N) = a * N^(-b) + c
```

where N is the parameter count. This relationship governs how labs like Anthropic decide model sizes and training budgets. Chinchilla further showed that the compute-optimal ratio of parameters to training tokens is roughly 1:20.

This project reproduces these findings at toy scale by training small transformers (100K to 10M parameters) on TinyStories and fitting the power law curve.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

For faster runs (suitable for CI):

```bash
python run.py --tokens-per-model 500000 --device cpu
```

## What it does

1. Trains five transformer LMs of increasing size on TinyStories
2. Records validation loss for each
3. Fits L(N) = a * N^(-b) + c via scipy
4. Generates publication-quality plots in `results/`

## Results

Check `results/` for the latest plots, or trigger the **Generate Results** GitHub Action to regenerate them.

- `results/scaling_curve.png` - Loss vs model size with fitted power law
- `results/loss_trajectories.png` - Training loss curves for all sizes
- `results/compute_optimal.png` - Compute-optimal frontier visualization
- `results/scaling_data.json` - Raw numerical results

## Tests

```bash
pip install pytest
pytest tests/ -v
```

## Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--tokens-per-model` | 5,000,000 | Training tokens per model |
| `--device` | auto | `cpu`, `mps`, `cuda`, or `auto` |
| `--seq-len` | 256 | Sequence length |
| `--batch-size` | 32 | Batch size |
| `--lr` | 3e-4 | Learning rate |
