"""Single entry point: train all models, fit scaling law, generate plots."""

import argparse
import json
import os

import numpy as np

from model import MODEL_CONFIGS, build_model
from train import train_model
from fit import fit_scaling_law, predict
from plot import plot_scaling_curve, plot_loss_trajectories, plot_compute_optimal

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def main():
    parser = argparse.ArgumentParser(description="Reproduce scaling laws at toy scale.")
    parser.add_argument("--tokens-per-model", type=int, default=5_000_000,
                        help="Training tokens per model (default: 5M)")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device: cpu, mps, cuda, or auto")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    if args.device == "auto":
        import torch
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Train all model configs
    results = []
    trajectories = {}

    for cfg in MODEL_CONFIGS:
        print(f"\n{'='*60}")
        print(f"Training {cfg['name']} model...")
        print(f"{'='*60}")
        model = build_model(cfg)
        n_params = model.param_count()
        print(f"  Parameters: {n_params:,}")

        metrics = train_model(
            model,
            train_tokens=args.tokens_per_model,
            device=device,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            lr=args.lr,
        )

        results.append({
            "name": cfg["name"],
            "config": cfg,
            "param_count": n_params,
            "train_tokens": args.tokens_per_model,
            "final_train_loss": metrics["final_train_loss"],
            "final_val_loss": metrics["final_val_loss"],
        })
        trajectories[cfg["name"]] = metrics["loss_trajectory"]
        print(f"  Val loss: {metrics['final_val_loss']:.4f}")

    # 2. Save raw results
    data_path = os.path.join(RESULTS_DIR, "scaling_data.json")
    with open(data_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved raw results to {data_path}")

    # 3. Fit power law
    param_counts = [r["param_count"] for r in results]
    val_losses = [r["final_val_loss"] for r in results]
    model_names = [r["name"] for r in results]
    token_counts = [r["train_tokens"] for r in results]

    print("\nFitting scaling law L(N) = a * N^(-b) + c ...")
    fit_result = fit_scaling_law(np.array(param_counts), np.array(val_losses))
    print(f"  a = {fit_result['a']:.4f}")
    print(f"  b = {fit_result['b']:.4f}")
    print(f"  c = {fit_result['c']:.4f}")
    print(f"  R^2 = {fit_result['r_squared']:.4f}")

    # 4. Generate plots
    print("\nGenerating plots...")
    plot_scaling_curve(param_counts, val_losses, fit_result, model_names)
    plot_loss_trajectories(trajectories)
    plot_compute_optimal(param_counts, token_counts, val_losses, model_names)

    # 5. Summary table
    predicted = predict(np.array(param_counts), fit_result)
    print(f"\n{'='*72}")
    print(f"{'Model':<8} {'Params':>10} {'Tokens':>10} {'Val Loss':>10} {'Predicted':>10}")
    print(f"{'-'*72}")
    for i, r in enumerate(results):
        print(f"{r['name']:<8} {r['param_count']:>10,} {r['train_tokens']:>10,} "
              f"{r['final_val_loss']:>10.4f} {predicted[i]:>10.4f}")
    print(f"{'='*72}")


if __name__ == "__main__":
    main()
