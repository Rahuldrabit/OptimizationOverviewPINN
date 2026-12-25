"""CLI runner for PDE-Robust-DE (v2 L-SHADE default, v1 JADE optional)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from statistics import mean, stdev
from pathlib import Path

# Add project root and src to path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
if str(project_root / "src") not in sys.path:
    sys.path.insert(0, str(project_root / "src"))

from hpo.pde_robust_optimizer import run_pde_robust_opt
from utils import ensure_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PDE-Robust-DE for PINN Hyperparameter Optimization")
    parser.add_argument("benchmark", nargs="?", default="ode", help="Benchmark PDE type (default: ode)")
    parser.add_argument("--seed", type=int, default=None, help="Single random seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Run a reproducible seed batch")
    parser.add_argument("--generations", type=int, default=10, help="Generations count (default: 10)")
    parser.add_argument("--pop-size", type=int, default=20, help="Population size (default: 20)")
    parser.add_argument("--evals", type=int, default=None, help="Total candidate evaluation budget (overrides generations)")
    parser.add_argument("--steps", type=int, default=1200, help="PINN training steps per candidate (default: 1200)")
    parser.add_argument("--algorithm", choices=["lshade", "jade"], default="lshade", help="Optimizer variant (default: lshade)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Training device (default: auto)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel CPU worker processes per generation (default: 1)")
    parser.add_argument("--lpsr", action="store_true", help="Enable Linear Population Size Reduction")
    parser.add_argument("--surrogate", action="store_true", help="Enable pure-NumPy RBF/LCB surrogate pre-screening")
    parser.add_argument("--lbfgs-step-budget", action="store_true", help="Scale outer L-BFGS steps by 1/lbfgs_max_iter for fair compute")
    parser.add_argument("--no-memoize", action="store_true", help="Disable exact TrainConfig memoization")
    parser.add_argument("--retrain-best", action="store_true", help="Retrain the best configuration once after search")
    parser.add_argument("--quick", action="store_true", help="Quick mode with reduced budget (5 gens, pop 6, 150 steps)")
    parser.add_argument("--out-dir", default=None, help="Output directory (default: outputs/pde_robust_de/<benchmark>)")

    args = parser.parse_args()

    n_gens = 5 if args.quick else args.generations
    pop = 6 if args.quick else args.pop_size
    n_steps = 150 if args.quick else args.steps
    total_evals = args.evals

    if args.seeds is not None and args.seed is not None:
        parser.error("Use either --seed or --seeds, not both")
    seeds = args.seeds or [args.seed if args.seed is not None else 0]
    out_dir = args.out_dir or os.path.join("outputs", "pde_robust_de", args.benchmark)
    ensure_dir(out_dir)

    budget_str = f"Total Evals: {total_evals}" if total_evals is not None else f"Generations: {n_gens}"
    print(f"\n{'='*76}")
    print(f"RUNNING PDE-ROBUST-DE ({args.algorithm.upper()}) ON '{args.benchmark.upper()}' BENCHMARK")
    print(f"{budget_str} | Pop Size: {pop} | Seeds: {seeds} | Steps: {n_steps} | Device: {args.device} | Workers: {args.workers}")
    print(f"LPSR: {args.lpsr} | Surrogate: {args.surrogate} | L-BFGS Budget: {args.lbfgs_step_budget}")
    print(f"{'='*76}\n")

    results = []
    for seed in seeds:
        seed_dir = out_dir if len(seeds) == 1 else os.path.join(out_dir, f"seed_{seed}")
        metrics = run_pde_robust_opt(
            out_dir=seed_dir,
            benchmark_type=args.benchmark,
            seed=seed,
            n_generations=n_gens,
            sol_per_pop=pop,
            n_steps=n_steps,
            device=args.device,
            n_workers=args.workers,
            algorithm=args.algorithm,
            use_lpsr=args.lpsr,
            total_evals=total_evals,
            use_surrogate=args.surrogate,
            lbfgs_step_budget=args.lbfgs_step_budget,
            memoize=not args.no_memoize,
            retrain_best=args.retrain_best,
        )
        results.append(
            {
                "seed": seed,
                "val_rel_l2": metrics["val_rel_l2"],
                "val_mse": metrics["val_mse"],
                "runtime_sec": metrics.get("runtime_sec", 0.0),
                "n_evaluations": metrics.get("n_evaluations"),
                "n_cache_hits": metrics.get("n_cache_hits", 0),
                "n_aborted": metrics.get("n_aborted", 0),
                "config": metrics["config"],
            }
        )
        print(
            f"Seed {seed}: Val Rel L2 = {metrics['val_rel_l2']:.6e} | "
            f"{metrics.get('runtime_sec', 0.0):.2f}s | "
            f"cache_hits={metrics.get('n_cache_hits', 0)} | aborted={metrics.get('n_aborted', 0)}"
        )

    summary = {
        "benchmark": args.benchmark,
        "algorithm": args.algorithm,
        "device": args.device,
        "workers": args.workers,
        "use_lpsr": args.lpsr,
        "use_surrogate": args.surrogate,
        "lbfgs_step_budget": args.lbfgs_step_budget,
        "seeds": seeds,
        "generations": n_gens,
        "population_size": pop,
        "total_evals": total_evals,
        "steps": n_steps,
        "results": results,
        "mean_val_rel_l2": mean(row["val_rel_l2"] for row in results),
        "std_val_rel_l2": stdev(row["val_rel_l2"] for row in results) if len(results) > 1 else 0.0,
        "mean_runtime_sec": mean(row["runtime_sec"] for row in results),
    }
    summary_file = os.path.join(out_dir, "pde_robust_de_summary.json")
    with open(summary_file, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"\nSummary saved to: {summary_file}\n")


if __name__ == "__main__":
    main()
