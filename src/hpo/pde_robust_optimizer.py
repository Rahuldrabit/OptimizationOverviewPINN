from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from typing import Any, Callable
from uuid import uuid4

import numpy as np

try:
    from ..training.pinn_trainer import TrainConfig, resolve_device, train_pinn
    from ..utils import ensure_dir, save_json
    from .search_space import (
        SearchSpace,
        decode_solution,
        latin_hypercube_sample,
    )
    from .fuzzy_controller import compute_population_diversity
except (ImportError, ValueError):
    from training.pinn_trainer import TrainConfig, resolve_device, train_pinn
    from utils import ensure_dir, save_json
    from hpo.search_space import (
        SearchSpace,
        decode_solution,
        latin_hypercube_sample,
    )
    from hpo.fuzzy_controller import compute_population_diversity


def _decode_solution(
    solution: np.ndarray,
    space: SearchSpace,
    base: TrainConfig,
    log_scale: bool = False,
) -> TrainConfig:
    return decode_solution(solution, space, base, log_scale=log_scale)


def _config_cache_key(cfg: TrainConfig) -> tuple[Any, ...]:
    """Hashable canonical key for memoizing exact decoded TrainConfig evaluations."""
    return (
        cfg.seed,
        cfg.device,
        cfg.benchmark_type,
        cfg.t0,
        cfg.t1,
        cfg.n_eval,
        cfg.hidden_layers,
        cfg.hidden_width,
        cfg.activation,
        cfg.optimizer,
        cfg.lbfgs_max_iter,
        cfg.lbfgs_step_budget,
        round(float(cfg.lr), 12),
        cfg.n_steps,
        cfg.n_collocation,
        round(float(cfg.w_phys), 10),
        round(float(cfg.w_ic), 10),
        cfg.loss_check_every,
        cfg.use_taylor,
        cfg.stall_patience,
        cfg.stall_rel_tol,
        cfg.loss_tol,
    )


def _eval_config_worker(cfg: TrainConfig) -> dict[str, Any]:
    """Top-level worker for ProcessPoolExecutor (limits OpenMP threads per CPU worker)."""
    try:
        import torch

        if hasattr(torch, "set_num_threads") and str(cfg.device).lower() == "cpu":
            torch.set_num_threads(1)
    except Exception:
        pass
    return train_pinn(cfg)


def _atomic_write_json(path: str, payload: Any) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.{uuid4().hex}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _sample_cauchy_f(rng: np.random.Generator, loc: float, scale: float = 0.1) -> float:
    """Sample positive Cauchy(loc, scale) truncated at 1.0 (standard JADE/SHADE)."""
    for _ in range(32):
        val = float(loc + scale * rng.standard_cauchy())
        if val > 0.0:
            return min(1.0, val)
    return float(np.clip(loc, 0.1, 1.0))


def _sample_normal_cr(rng: np.random.Generator, loc: float, scale: float = 0.1) -> float:
    """Sample CR ~ Normal(loc, scale) clipped to [0, 1] (0 if terminal loc < 0)."""
    if loc < 0.0:
        return 0.0
    return float(np.clip(rng.normal(loc, scale), 0.0, 1.0))


def _boundary_repair(
    trial: np.ndarray,
    parent: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    rng: np.random.Generator,
    bounce_back: bool,
) -> np.ndarray:
    if not bounce_back:
        return np.clip(trial, lb, ub)
    out = trial.copy()
    low_mask = out < lb
    if np.any(low_mask):
        out[low_mask] = lb[low_mask] + rng.random(int(np.sum(low_mask))) * (parent[low_mask] - lb[low_mask])
    high_mask = out > ub
    if np.any(high_mask):
        out[high_mask] = ub[high_mask] - rng.random(int(np.sum(high_mask))) * (ub[high_mask] - parent[high_mask])
    return np.clip(out, lb, ub)


class _RBFSurrogate:
    """Lightweight pure-NumPy RBF + LCB surrogate on log10(val_rel_l2)."""

    def __init__(self, lb: np.ndarray, ub: np.ndarray, beta: float = 0.25) -> None:
        self.lb = lb
        self.ub = ub
        self.span = np.where((ub - lb) > 0.0, ub - lb, 1.0)
        self.beta = beta
        self.x_norm: np.ndarray | None = None
        self.y_mean: float = 0.0
        self.weights: np.ndarray | None = None
        self.lengthscale: float = 1.0

    def fit(self, xs: list[np.ndarray], ys: list[float]) -> bool:
        if len(xs) < 6:
            return False
        x_arr = np.asarray([(np.asarray(x, dtype=float) - self.lb) / self.span for x in xs], dtype=float)
        # Clamp log10 errors so NaN penalties (1e6) do not dominate the RBF surface.
        y_arr = np.array([min(6.0, math.log10(max(1e-12, float(y)))) for y in ys], dtype=float)
        self.x_norm = x_arr
        self.y_mean = float(np.mean(y_arr))
        y_centered = y_arr - self.y_mean

        diff = x_arr[:, None, :] - x_arr[None, :, :]
        sq_dist = np.sum(diff * diff, axis=2)
        pos_dists = np.sqrt(sq_dist[sq_dist > 1e-12])
        self.lengthscale = float(np.median(pos_dists)) if pos_dists.size > 0 else 1.0
        self.lengthscale = max(0.15, min(2.5, self.lengthscale))

        # Multiquadric kernel with ridge regularization for robustness to duplicate configs.
        k = np.sqrt(sq_dist + self.lengthscale * self.lengthscale)
        k[np.diag_indices_from(k)] += 1e-3
        try:
            self.weights = np.linalg.solve(k, y_centered)
        except np.linalg.LinAlgError:
            self.weights, *_ = np.linalg.lstsq(k, y_centered, rcond=None)
        return True

    def score_lcb(self, candidates: np.ndarray) -> np.ndarray:
        """Return Lower Confidence Bound (lower is better)."""
        assert self.x_norm is not None and self.weights is not None
        c_norm = (candidates - self.lb) / self.span
        diff = c_norm[:, None, :] - self.x_norm[None, :, :]
        sq_dist = np.sum(diff * diff, axis=2)
        k = np.sqrt(sq_dist + self.lengthscale * self.lengthscale)
        mu = self.y_mean + k @ self.weights
        d_min = np.sqrt(np.min(sq_dist, axis=1))
        return mu - self.beta * d_min


def _generate_trial(
    idx: int,
    pop: np.ndarray,
    fitnesses: np.ndarray,
    archive: list[np.ndarray],
    F: float,
    CR: float,
    lb: np.ndarray,
    ub: np.ndarray,
    rng: np.random.Generator,
    algorithm: str,
    p_best_rate: float,
    use_archive: bool,
    bounce_back: bool,
) -> np.ndarray:
    pop_size, dim = pop.shape
    if algorithm == "lshade":
        # DE/current-to-pbest/1 with optional external archive
        p_count = max(2, int(math.ceil(p_best_rate * pop_size)))
        p_count = min(pop_size, p_count)
        order = np.argsort(fitnesses)
        pbest_idx = int(order[int(rng.integers(0, p_count))])
        x_pbest = pop[pbest_idx]

        candidates = [k for k in range(pop_size) if k != idx]
        r1 = int(rng.choice(candidates))

        union_size = pop_size + (len(archive) if use_archive else 0)
        # Pick r2 from P U A excluding idx and r1
        for _ in range(32):
            r2 = int(rng.integers(0, union_size))
            if r2 != idx and r2 != r1:
                break
        else:
            r2 = [k for k in candidates if k != r1][0]
        x_r2 = pop[r2] if r2 < pop_size else archive[r2 - pop_size]

        mutant = pop[idx] + F * (x_pbest - pop[idx]) + F * (pop[r1] - x_r2)
    else:
        # Original v1 DE/rand/1
        candidates = [k for k in range(pop_size) if k != idx]
        r1, r2, r3 = rng.choice(candidates, 3, replace=False)
        mutant = pop[r1] + F * (pop[r2] - pop[r3])

    # Binomial crossover (vectorized)
    cross_mask = rng.random(dim) < CR
    cross_mask[int(rng.integers(0, dim))] = True
    trial = np.where(cross_mask, mutant, pop[idx])
    return _boundary_repair(trial, pop[idx], lb, ub, rng, bounce_back)


def _update_shade_memory(
    mem_F: np.ndarray,
    mem_CR: np.ndarray,
    mem_idx: int,
    successful_F: list[float],
    successful_CR: list[float],
    old_fits: list[float],
    new_fits: list[float],
) -> int:
    """Update SHADE circular memory using log-relative improvement weights."""
    if not successful_F:
        return mem_idx
    deltas = np.array(
        [
            max(0.0, math.log10(max(1e-12, float(o))) - math.log10(max(1e-12, float(n))))
            for o, n in zip(old_fits, new_fits)
        ],
        dtype=float,
    )
    delta_sum = float(np.sum(deltas))
    if delta_sum <= 1e-12:
        weights = np.full(len(successful_F), 1.0 / len(successful_F), dtype=float)
    else:
        weights = deltas / delta_sum

    sf = np.asarray(successful_F, dtype=float)
    scr = np.asarray(successful_CR, dtype=float)

    denom_f = float(np.sum(weights * sf))
    if denom_f > 1e-12:
        mem_F[mem_idx] = float(np.clip(np.sum(weights * sf * sf) / denom_f, 0.1, 1.0))

    if float(np.max(scr)) <= 0.0:
        # Terminal CR value (L-SHADE convention)
        mem_CR[mem_idx] = -1.0
    else:
        denom_cr = float(np.sum(weights * scr))
        if denom_cr > 1e-12:
            mem_CR[mem_idx] = float(np.clip(np.sum(weights * scr * scr) / denom_cr, 0.0, 1.0))

    return (mem_idx + 1) % len(mem_F)


def run_pde_robust_opt(
    out_dir: str,
    benchmark_type: str = "ode",
    seed: int = 0,
    n_generations: int = 10,
    sol_per_pop: int = 20,
    n_steps: int = 1200,
    adaptive: bool = True,
    bounce_back: bool = True,
    *,
    device: str = "auto",
    n_workers: int = 1,
    algorithm: str = "lshade",
    use_log_space: bool | None = None,
    use_lhs: bool | None = None,
    use_archive: bool | None = None,
    use_lpsr: bool = False,
    total_evals: int | None = None,
    use_surrogate: bool = False,
    surrogate_candidates: int = 8,
    surrogate_warmup: int = 16,
    lbfgs_step_budget: bool = False,
    loss_check_every: int = 50,
    use_taylor: bool = True,
    stall_patience: int = 2,
    stall_rel_tol: float = 1e-6,
    loss_tol: float = 1e-9,
    memoize: bool = True,
    retrain_best: bool = False,
    memory_size: int = 5,
    p_best_rate: float = 0.2,
    archive_rate: float = 1.4,
    min_pop_size: int = 4,
    checkpoint_path: str | None = None,
    log_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """PDE-Robust-DE hyperparameter optimizer for PINNs.

    ``algorithm="lshade"`` (v2, default) enables:
      - ``DE/current-to-pbest/1`` with external archive
      - SHADE circular historical memory with Cauchy ``F`` and log-error-weighted Lehmer means
      - Log-scale search coordinates for ``hidden_width``, ``w_phys``, ``w_ic``, ``n_collocation``
      - Uniform categorical decoding and stratified Latin Hypercube initialization
      - Optional Linear Population Size Reduction (``use_lpsr=True``)
      - Optional pure-NumPy RBF/LCB surrogate pre-screening (``use_surrogate=True``)

    ``algorithm="jade"`` preserves the original v1 ``DE/rand/1`` + JADE baseline for ablation.
    """
    algo = str(algorithm).lower()
    if algo not in {"lshade", "jade"}:
        raise ValueError(f"Unsupported algorithm '{algorithm}'. Choose 'lshade' or 'jade'.")

    if use_log_space is None:
        use_log_space = algo == "lshade"
    if use_lhs is None:
        use_lhs = algo == "lshade"
    if use_archive is None:
        use_archive = algo == "lshade"

    if sol_per_pop < 4:
        raise ValueError("sol_per_pop must be at least 4.")

    resolved_device = resolve_device(device)
    # Parallel ProcessPoolExecutor is only beneficial/safe on CPU by default.
    effective_workers = max(1, int(n_workers))
    if resolved_device == "cuda" and effective_workers > 1:
        effective_workers = 1

    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    space = SearchSpace()
    base = TrainConfig(
        seed=seed,
        device=resolved_device,
        n_steps=n_steps,
        benchmark_type=benchmark_type,
        lbfgs_step_budget=lbfgs_step_budget,
        loss_check_every=loss_check_every,
        use_taylor=use_taylor,
        stall_patience=stall_patience,
        stall_rel_tol=stall_rel_tol,
        loss_tol=loss_tol,
    )
    lb, ub = space.get_bounds(log_scale=use_log_space)
    dim = len(lb)

    budget = int(total_evals) if total_evals is not None else int(sol_per_pop) * (int(n_generations) + 1)
    if budget < sol_per_pop:
        raise ValueError(f"total_evals ({budget}) must be >= sol_per_pop ({sol_per_pop}).")

    # Optional checkpoint replay for Colab/Drive resilience
    saved_evals: list[dict[str, Any]] = []
    if checkpoint_path and os.path.isfile(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if isinstance(loaded, list):
            saved_evals = loaded

    eval_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
    obs_x: list[np.ndarray] = []
    obs_y: list[float] = []
    raw_history: list[float] = []
    best_history: list[float] = []
    n_cache_hits = 0
    n_aborted = 0
    n_unique_trainings = 0
    eval_cursor = 0
    best_metrics_record: dict[str, Any] | None = None
    best_fit = float("inf")
    best_ind: np.ndarray | None = None

    def _evaluate_batch(xs: list[np.ndarray], generation: int) -> list[dict[str, Any]]:
        nonlocal eval_cursor, n_cache_hits, n_aborted, n_unique_trainings
        nonlocal best_fit, best_ind, best_metrics_record

        cfgs = [_decode_solution(x, space, base, log_scale=use_log_space) for x in xs]
        results: list[dict[str, Any] | None] = [None] * len(xs)
        to_run_indices: list[int] = []
        to_run_cfgs: list[TrainConfig] = []

        for idx, cfg in enumerate(cfgs):
            key = _config_cache_key(cfg)
            replay_pos = eval_cursor + idx
            if replay_pos < len(saved_evals):
                row = saved_evals[replay_pos]
                metrics = dict(row["metrics"])
                results[idx] = metrics
                if memoize and key not in eval_cache:
                    eval_cache[key] = metrics
            elif memoize and key in eval_cache:
                results[idx] = dict(eval_cache[key])
                n_cache_hits += 1
            else:
                to_run_indices.append(idx)
                to_run_cfgs.append(cfg)

        if to_run_cfgs:
            if effective_workers > 1 and len(to_run_cfgs) > 1:
                with ProcessPoolExecutor(max_workers=effective_workers) as pool:
                    run_outputs = list(pool.map(_eval_config_worker, to_run_cfgs))
                for idx, cfg, metrics in zip(to_run_indices, to_run_cfgs, run_outputs):
                    results[idx] = metrics
                    n_unique_trainings += 1
                    if memoize:
                        eval_cache[_config_cache_key(cfg)] = dict(metrics)
            else:
                for pos, (idx, cfg) in enumerate(zip(to_run_indices, to_run_cfgs)):
                    metrics = train_pinn(cfg)
                    results[idx] = metrics
                    n_unique_trainings += 1
                    if memoize:
                        eval_cache[_config_cache_key(cfg)] = dict(metrics)
                    if log_callback is not None:
                        fit_live = float(metrics["val_rel_l2"])
                        best_live = min(best_fit, fit_live)
                        log_callback(
                            {
                                "eval": eval_cursor + idx + 1,
                                "budget": budget,
                                "generation": generation,
                                "val_rel_l2": fit_live,
                                "best_rel_l2": best_live,
                                "aborted": bool(metrics.get("aborted", False)),
                                "steps_run": int(metrics.get("steps_run", n_steps)),
                                "train_time_sec": float(metrics.get("train_time_sec", 0.0)),
                            }
                        )

        final_results: list[dict[str, Any]] = []
        for idx, (x, cfg, metrics) in enumerate(zip(xs, cfgs, results)):
            assert metrics is not None
            fit = float(metrics["val_rel_l2"])
            if metrics.get("aborted", False):
                n_aborted += 1
            obs_x.append(np.asarray(x, dtype=float).copy())
            obs_y.append(fit)
            raw_history.append(fit)
            if fit < best_fit:
                best_fit = fit
                best_ind = np.asarray(x, dtype=float).copy()
                best_metrics_record = dict(metrics)
            best_history.append(best_fit)
            final_results.append(metrics)

            eval_cursor += 1
            if checkpoint_path and eval_cursor > len(saved_evals):
                saved_evals.append(
                    {
                        "eval": eval_cursor,
                        "generation": generation,
                        "metrics": metrics,
                    }
                )
            if log_callback is not None and (effective_workers > 1 or idx not in to_run_indices):
                log_callback(
                    {
                        "eval": eval_cursor,
                        "budget": budget,
                        "generation": generation,
                        "val_rel_l2": fit,
                        "best_rel_l2": best_fit,
                        "aborted": bool(metrics.get("aborted", False)),
                        "steps_run": int(metrics.get("steps_run", n_steps)),
                        "train_time_sec": float(metrics.get("train_time_sec", 0.0)),
                    }
                )

        if checkpoint_path and to_run_cfgs:
            _atomic_write_json(checkpoint_path, saved_evals)

        return final_results

    # Initialize population
    if use_lhs:
        pop = latin_hypercube_sample(sol_per_pop, lb, ub, rng)
    else:
        pop = lb + (ub - lb) * rng.random(size=(sol_per_pop, dim))

    init_metrics = _evaluate_batch([pop[i] for i in range(sol_per_pop)], generation=0)
    fitnesses = np.array([float(m["val_rel_l2"]) for m in init_metrics], dtype=float)

    generation_history = [float(best_fit)]
    diversity_history = [
        {"generation": 0, "diversity": compute_population_diversity(pop, lb, ub), "pop_size": len(pop)}
    ]

    # Adaptive parameter state
    if algo == "lshade":
        mem_F = np.full(max(1, int(memory_size)), 0.5, dtype=float)
        mem_CR = np.full(max(1, int(memory_size)), 0.5, dtype=float)
        mem_idx = 0
    else:
        mu_F = 0.5
        mu_CR = 0.5
        c_rate = 0.1

    archive: list[np.ndarray] = []
    surrogate = _RBFSurrogate(lb, ub) if use_surrogate else None
    gen = 0
    min_pop = max(4, min(int(min_pop_size), sol_per_pop))

    while len(raw_history) < budget:
        remaining = budget - len(raw_history)
        cur_pop_size = len(pop)
        n_trials = min(cur_pop_size, remaining)

        # Fit surrogate once per generation if enabled and warmed up
        surrogate_ready = False
        if surrogate is not None and len(obs_x) >= max(6, int(surrogate_warmup)):
            surrogate_ready = surrogate.fit(obs_x, obs_y)

        trials: list[np.ndarray] = []
        trial_Fs: list[float] = []
        trial_CRs: list[float] = []

        for i in range(n_trials):
            if adaptive:
                if algo == "lshade":
                    r_mem = int(rng.integers(0, len(mem_F)))
                    F = _sample_cauchy_f(rng, float(mem_F[r_mem]), 0.1)
                    CR = _sample_normal_cr(rng, float(mem_CR[r_mem]), 0.1)
                else:
                    F = float(np.clip(rng.normal(mu_F, 0.1), 0.1, 1.0))
                    CR = float(np.clip(rng.normal(mu_CR, 0.1), 0.0, 1.0))
            else:
                F = 0.5
                CR = 0.7

            if surrogate_ready and surrogate_candidates > 1:
                pool_trials = []
                for _ in range(int(surrogate_candidates)):
                    cand = _generate_trial(
                        i, pop, fitnesses, archive, F, CR, lb, ub, rng,
                        algorithm=algo, p_best_rate=p_best_rate,
                        use_archive=use_archive, bounce_back=bounce_back,
                    )
                    pool_trials.append(cand)
                pool_arr = np.asarray(pool_trials, dtype=float)
                scores = surrogate.score_lcb(pool_arr)
                trial = pool_trials[int(np.argmin(scores))]
            else:
                trial = _generate_trial(
                    i, pop, fitnesses, archive, F, CR, lb, ub, rng,
                    algorithm=algo, p_best_rate=p_best_rate,
                    use_archive=use_archive, bounce_back=bounce_back,
                )

            trials.append(trial)
            trial_Fs.append(F)
            trial_CRs.append(CR)

        trial_metrics = _evaluate_batch(trials, generation=gen + 1)

        next_pop = pop.copy()
        next_fitnesses = fitnesses.copy()
        successful_F: list[float] = []
        successful_CR: list[float] = []
        old_fits: list[float] = []
        new_fits: list[float] = []

        for i in range(n_trials):
            trial_fit = float(trial_metrics[i]["val_rel_l2"])
            if trial_fit < fitnesses[i]:
                if use_archive:
                    archive.append(pop[i].copy())
                old_fits.append(float(fitnesses[i]))
                new_fits.append(trial_fit)
                next_pop[i] = trials[i]
                next_fitnesses[i] = trial_fit
                successful_F.append(trial_Fs[i])
                successful_CR.append(trial_CRs[i])

        pop = next_pop
        fitnesses = next_fitnesses

        # Trim external archive if needed
        max_archive = max(0, int(round(archive_rate * len(pop)))) if use_archive else 0
        while len(archive) > max_archive:
            drop_idx = int(rng.integers(0, len(archive)))
            archive.pop(drop_idx)

        # Adapt parameters
        if adaptive and successful_F:
            if algo == "lshade":
                mem_idx = _update_shade_memory(
                    mem_F, mem_CR, mem_idx, successful_F, successful_CR, old_fits, new_fits
                )
            else:
                mu_F = (1.0 - c_rate) * mu_F + c_rate * (
                    sum(f * f for f in successful_F) / sum(successful_F)
                )
                mu_CR = (1.0 - c_rate) * mu_CR + c_rate * float(np.mean(successful_CR))

        # Optional Linear Population Size Reduction (LPSR)
        if use_lpsr and len(raw_history) < budget:
            progress = min(1.0, len(raw_history) / float(budget))
            target_pop = int(round((min_pop - sol_per_pop) * progress + sol_per_pop))
            target_pop = max(min_pop, min(len(pop), target_pop))
            if target_pop < len(pop):
                keep = np.argsort(fitnesses)[:target_pop]
                pop = pop[keep]
                fitnesses = fitnesses[keep]
                max_archive = max(0, int(round(archive_rate * len(pop)))) if use_archive else 0
                while len(archive) > max_archive:
                    drop_idx = int(rng.integers(0, len(archive)))
                    archive.pop(drop_idx)

        gen += 1
        generation_history.append(float(best_fit))
        diversity_history.append(
            {
                "generation": gen,
                "diversity": compute_population_diversity(pop, lb, ub),
                "pop_size": len(pop),
            }
        )

    assert best_ind is not None and best_metrics_record is not None

    if retrain_best:
        best_cfg = _decode_solution(best_ind, space, base, log_scale=use_log_space)
        best_metrics = train_pinn(best_cfg)
    else:
        best_metrics = dict(best_metrics_record)

    runtime_sec = time.perf_counter() - started
    best_metrics["history"] = best_history
    best_metrics["raw_history"] = raw_history
    best_metrics["generation_history"] = generation_history
    best_metrics["n_evaluations"] = len(raw_history)
    best_metrics["n_unique_trainings"] = n_unique_trainings
    best_metrics["n_cache_hits"] = n_cache_hits
    best_metrics["n_aborted"] = n_aborted
    best_metrics["runtime_sec"] = round(runtime_sec, 4)
    best_metrics["diversity_history"] = diversity_history
    best_metrics["optimizer_name"] = "PDE-Robust-DE-v2" if algo == "lshade" else "PDE-Robust-DE"
    best_metrics["algorithm"] = algo
    best_metrics["device"] = resolved_device
    best_metrics["n_workers"] = effective_workers
    best_metrics["use_log_space"] = use_log_space
    best_metrics["use_lhs"] = use_lhs
    best_metrics["use_archive"] = use_archive
    best_metrics["use_lpsr"] = use_lpsr
    best_metrics["use_surrogate"] = use_surrogate
    best_metrics["use_taylor"] = use_taylor
    best_metrics["stall_patience"] = stall_patience
    best_metrics["lbfgs_step_budget"] = lbfgs_step_budget

    ensure_dir(out_dir)
    save_json(f"{out_dir}/pde_robust_de_best_metrics.json", best_metrics)
    return best_metrics
