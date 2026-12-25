from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any

try:
    from ..utils import set_seed, try_set_torch_seed
    from .benchmark_factory import (
        get_benchmark,
        train_pinn_ode,
        train_pinn_heat,
        train_pinn_burgers,
        train_pinn_wave,
    )
except (ImportError, ValueError):
    from utils import set_seed, try_set_torch_seed
    from training.benchmark_factory import (
        get_benchmark,
        train_pinn_ode,
        train_pinn_heat,
        train_pinn_burgers,
        train_pinn_wave,
    )


def resolve_device(device: str = "auto") -> str:
    """Resolve 'auto'/'cuda'/'cpu' to an available PyTorch device string."""
    req = str(device).lower()
    if req == "cpu":
        return "cpu"
    try:
        import torch

        has_cuda = bool(hasattr(torch, "cuda") and torch.cuda.is_available())
    except ImportError:
        has_cuda = False
    if req == "auto":
        return "cuda" if has_cuda else "cpu"
    if req == "cuda":
        return "cuda" if has_cuda else "cpu"
    raise ValueError(f"Unsupported device '{device}'. Use 'auto', 'cpu', or 'cuda'.")


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 0
    device: str = "cpu"  # "cpu", "cuda", or "auto"
    benchmark_type: str = "ode"  # "ode", "burgers", "heat", "wave"

    # Domain + evaluation
    t0: float = 0.0
    t1: float = 5.0
    n_eval: int = 200

    # Model
    hidden_layers: int = 3
    hidden_width: int = 32
    activation: str = "tanh"

    # Optimizer
    optimizer: str = "adam"  # "adam", "adamw", "lbfgs"
    lbfgs_max_iter: int = 3  # reduced from 20: keeps L-BFGS candidates from dominating HPO wall-clock budget
    lbfgs_step_budget: bool = False  # if True, scale outer L-BFGS steps by 1/lbfgs_max_iter

    # Training
    lr: float = 1e-3
    n_steps: int = 2000
    n_collocation: int = 256
    loss_check_every: int = 50  # check loss finiteness / sync every N steps (avoids per-step CUDA sync)
    use_taylor: bool = True  # exact analytic forward-mode derivatives (no create_graph=True)
    loss_tol: float = 1e-9  # stop early once composite loss drops below this tolerance
    stall_patience: int = 2  # consecutive check windows with tiny drop before stopping L-BFGS
    stall_rel_tol: float = 1e-6  # relative drop threshold for L-BFGS stall early-stop

    # Loss weights
    w_phys: float = 1.0
    w_ic: float = 10.0


def train_pinn(cfg: TrainConfig) -> dict[str, Any]:
    """Train PINN on specified benchmark.

    Returns a dict with metrics suitable for HPO.
    """
    started = time.perf_counter()
    set_seed(cfg.seed)
    try_set_torch_seed(cfg.seed)

    bench = get_benchmark(cfg.benchmark_type)

    if cfg.benchmark_type == "ode":
        metrics = train_pinn_ode(cfg, bench)
    elif cfg.benchmark_type == "heat":
        metrics = train_pinn_heat(cfg, bench)
    elif cfg.benchmark_type == "burgers":
        metrics = train_pinn_burgers(cfg, bench)
    elif cfg.benchmark_type == "wave":
        metrics = train_pinn_wave(cfg, bench)
    else:
        raise ValueError(
            f"Unsupported benchmark '{cfg.benchmark_type}'. "
            "Supported benchmarks: ode, heat, burgers, wave."
        )

    for k in ["val_rel_l2", "val_mse", "val_linf", "train_last_loss"]:
        v = metrics.get(k)
        if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
            metrics[k] = 1e6  # Large penalty for divergence or missing metric

    metrics.setdefault("aborted", False)
    metrics.setdefault("steps_run", int(cfg.n_steps))
    metrics["train_time_sec"] = round(time.perf_counter() - started, 6)

    return {
        "config": asdict(cfg),
        **metrics,
    }