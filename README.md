# PDE-Robust-DE for PINNs

This repository contains a focused implementation of PDE-Robust Differential Evolution (PDE-Robust-DE) for hyperparameter optimization of Physics-Informed Neural Networks.

## Supported Benchmarks

The runtime supports four verified trainers:

- `ode`
- `heat`
- `burgers`
- `wave`

Unsupported benchmark names fail immediately. No placeholder metrics are used.

## Run PDE-Robust-DE

Single benchmark and seed:

```powershell
python scripts\run_pde_robust_de.py ode --seed 0 --generations 10 --pop-size 20 --steps 1200
```

Ten-seed confirmation batch:

```powershell
python scripts\run_pde_robust_de.py heat --seeds 0 1 2 3 4 5 6 7 8 9 --generations 10 --pop-size 20 --steps 1200
```

Use `--quick` for a short smoke test. Results are written to `outputs/pde_robust_de/<benchmark>/`, including one JSON file per run and `pde_robust_de_summary.json` for a seed batch.

## Run on Google Colab

Open [pde_robust_de_colab.ipynb](notebooks/pde_robust_de_colab.ipynb) in Colab and authorize the Google Drive mount. Run all cells with `MODE = "smoke"` to check the workflow. For a full run, select a GPU runtime, set `MODE = "long"`, and choose the benchmark, seeds, and budget.

Find the live log, checkpoints, final metrics, and convergence plot under `My Drive/OptimizationOverviewPINN/runs/<benchmark>/<mode>/<run-name>/`. After a disconnect, rerun with the same settings and device type to resume from the completed trainings. Use the **Check results** cell to inspect saved progress.

## Controlled Comparison

Compare PDE-Robust-DE with fixed-parameter DE, random search, GA, PSO, GSA, ACO, a two-stage 70/30 baseline, and a repeated default PINN configuration using the same candidate budget:

```powershell
python scripts\run_comparison.py --steps 1200 --evals 80
```

The comparison writes raw seed-level results and publication figures to `outputs/pde_robust_de_comparison/`, including final error distributions, evaluation-based convergence, an accuracy heatmap, success rate, runtime-accuracy trade-off, and a PDE-Robust-DE ablation. The two-stage method is a same-codebase reimplementation for controlled comparison; its published numbers must not be copied into the results.

## Project Layout

```text
src/benchmarks/       Verified ODE, Heat, Burgers, and Wave benchmarks
src/models/           PINN MLP model
src/training/         PINN training and benchmark factory
src/hpo/              PDE-Robust-DE and its search-space utilities
scripts/              PDE-Robust-DE runner and controlled comparison runner
paper/                Manuscript
outputs/              Local experiment results, ignored by Git
```

## Tests

```powershell
pytest -q
```

PyTorch is required for genuine PINN training. The project no longer falls back to synthetic or placeholder metrics.
