from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.hpo.pde_robust_optimizer import (
    _RBFSurrogate,
    _update_shade_memory,
    run_pde_robust_opt,
)
from src.hpo.search_space import (
    SearchSpace,
    choose_category_uniform,
    decode_solution,
    latin_hypercube_sample,
)
from src.training.pinn_trainer import TrainConfig


class TestPDERobustV2(unittest.TestCase):
    def test_log_scale_bounds_and_decode(self):
        space = SearchSpace()
        base = TrainConfig()
        lb, ub = space.get_bounds(log_scale=True)
        self.assertEqual(len(lb), 8)
        self.assertEqual(len(ub), 8)

        # Midpoint should be geometric mean for log-scaled params
        mid = 0.5 * (lb + ub)
        cfg = decode_solution(mid, space, base, log_scale=True)
        self.assertAlmostEqual(cfg.w_phys, np.sqrt(space.w_phys_min * space.w_phys_max), places=5)
        self.assertAlmostEqual(cfg.w_ic, np.sqrt(space.w_ic_min * space.w_ic_max), places=5)
        self.assertAlmostEqual(cfg.lr, np.sqrt(space.lr_min * space.lr_max), places=6)
        self.assertIn(cfg.activation, space.activations)
        self.assertIn(cfg.optimizer, space.optimizers)

    def test_uniform_categorical_mass(self):
        choices = ("tanh", "sine", "swish")
        samples = np.linspace(0.0, 3.0 - 1e-9, 3000)
        counts = {c: 0 for c in choices}
        for s in samples:
            counts[choose_category_uniform(float(s), choices)] += 1
        for c in choices:
            self.assertEqual(counts[c], 1000)

    def test_latin_hypercube_stratification(self):
        rng = np.random.default_rng(7)
        space = SearchSpace()
        lb, ub = space.get_bounds(log_scale=True)
        pts = latin_hypercube_sample(10, lb, ub, rng)
        self.assertEqual(pts.shape, (10, 8))
        unit = (pts - lb) / (ub - lb)
        for j in range(8):
            bins = np.floor(unit[:, j] * 10).astype(int)
            self.assertEqual(sorted(bins.tolist()), list(range(10)))

    def test_shade_memory_log_weighted(self):
        mem_F = np.full(3, 0.5)
        mem_CR = np.full(3, 0.5)
        # First improvement is huge log-ratio (1e-2 -> 1e-5), second is tiny (1e6 -> 5e5)
        next_idx = _update_shade_memory(
            mem_F,
            mem_CR,
            0,
            successful_F=[0.8, 0.2],
            successful_CR=[0.9, 0.1],
            old_fits=[1e-2, 1e6],
            new_fits=[1e-5, 5e5],
        )
        self.assertEqual(next_idx, 1)
        self.assertGreater(mem_F[0], 0.7)
        self.assertGreater(mem_CR[0], 0.8)

    def test_rbf_surrogate_ranks_better_point(self):
        lb = np.zeros(2)
        ub = np.ones(2)
        xs = [np.array([0.0, 0.0]), np.array([1.0, 1.0]), np.array([0.2, 0.2]), np.array([0.8, 0.8]), np.array([0.5, 0.5]), np.array([0.1, 0.9])]
        ys = [1e-4, 10.0, 5e-4, 5.0, 0.1, 1.0]
        sur = _RBFSurrogate(lb, ub, beta=0.0)
        self.assertTrue(sur.fit(xs, ys))
        scores = sur.score_lcb(np.array([[0.05, 0.05], [0.95, 0.95]]))
        self.assertLess(scores[0], scores[1])

    def test_lshade_lpsr_surrogate_and_monotonic_history(self):
        out_dir = Path(tempfile.mkdtemp())
        ckpt = out_dir / "ckpt.json"
        metrics = run_pde_robust_opt(
            str(out_dir),
            benchmark_type="ode",
            seed=3,
            sol_per_pop=8,
            total_evals=24,
            n_steps=10,
            device="cpu",
            algorithm="lshade",
            use_lpsr=True,
            use_surrogate=True,
            surrogate_warmup=8,
            checkpoint_path=str(ckpt),
            retrain_best=False,
        )
        self.assertEqual(metrics["n_evaluations"], 24)
        self.assertEqual(metrics["algorithm"], "lshade")
        self.assertTrue(metrics["use_lpsr"])
        self.assertTrue(metrics["use_surrogate"])
        hist = metrics["history"]
        self.assertEqual(len(hist), 24)
        self.assertTrue(all(hist[i] >= hist[i + 1] for i in range(len(hist) - 1)))
        self.assertEqual(hist[-1], metrics["val_rel_l2"])
        # LPSR should have shrunk pop below 8 by end
        self.assertLess(metrics["diversity_history"][-1]["pop_size"], 8)
        self.assertTrue(ckpt.is_file())

    def test_checkpoint_replay_matches_fresh_run(self):
        out_dir = Path(tempfile.mkdtemp())
        ckpt = out_dir / "ckpt.json"
        first = run_pde_robust_opt(
            str(out_dir),
            benchmark_type="ode",
            seed=5,
            sol_per_pop=6,
            total_evals=12,
            n_steps=5,
            device="cpu",
            algorithm="lshade",
            checkpoint_path=str(ckpt),
            retrain_best=False,
        )
        replayed = run_pde_robust_opt(
            str(out_dir),
            benchmark_type="ode",
            seed=5,
            sol_per_pop=6,
            total_evals=12,
            n_steps=5,
            device="cpu",
            algorithm="lshade",
            checkpoint_path=str(ckpt),
            retrain_best=False,
        )
        self.assertEqual(first["history"], replayed["history"])
        self.assertEqual(replayed["n_unique_trainings"], 0)


if __name__ == "__main__":
    unittest.main()
