"""
Recovery benchmark behind core/Fixes.md item 8 (OPH-2 / OPH-4, 2026-12-16).

True seeds are drawn from the seed domain (Dirichlet over six directions per
satellite), expanded, and observed with PhaseRateNoiseModel noise. Each is
recovered with EnhancedRecoverer and scored on net_rmse (the identifiable
part of the seed, core.seed_integrity.net_components).

Run from the repo root:
    python simulations/06_oph_recovery_benchmark.py [trials]
About 70 s per trial. The 2026-12-16 run used 6 trials; to compare with the
code before the fix, run this file against a checkout of 5f1b254 (it uses
only names that existed there, apart from the optional status fields).
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.enhanced_recovery import EnhancedRecoverer
from core.seed_expander import ThreeSatelliteExpander
from core.noise_model import PhaseRateNoiseModel


def net(seed):
    s = np.asarray(seed, float).reshape(3, 5)
    south = 1.0 - s.sum(axis=1)
    return np.stack([s[:, 0] - s[:, 1], s[:, 2] - s[:, 3], s[:, 4] - south],
                    axis=1).ravel()


def main(n_trials=6):
    kw = dict(steps=3, deltaV_scale=0.001, symbol_period=300.0)
    truth_rng = np.random.default_rng(2026)
    expander = ThreeSatelliteExpander(include_j2=True)
    noise_model = PhaseRateNoiseModel()
    rows = []
    for k in range(n_trials):
        true_seed = truth_rng.dirichlet(np.ones(6), size=3)[:, :5].ravel()
        _, clean, _ = expander.expand_seed(true_seed, **kw)
        noise_rng = np.random.default_rng(100 + k)
        noisy = clean.copy()
        for ch in range(3):
            noisy[:, ch] += noise_model.generate_noise(len(clean), rng=noise_rng)
        recoverer = EnhancedRecoverer(steps=3, delta_v_scale=0.001,
                                      symbol_period=300.0, include_j2=True)
        t0 = time.time()
        seed, diag = recoverer.recover(noisy, n_candidates=128, refine_top_k=3,
                                       rng=np.random.default_rng(7 + k))
        row = dict(
            trial=k,
            seed_rmse=float(np.sqrt(np.mean((np.asarray(seed) - true_seed) ** 2))),
            net_rmse=float(np.sqrt(np.mean((net(seed) - net(true_seed)) ** 2))),
            final_cost=float(diag['final_cost']),
            block_sums=[float(x) for x in np.asarray(seed).reshape(3, 5).sum(axis=1)],
            seconds=round(time.time() - t0, 1),
            status=diag.get('status'),
            delta_chi2=diag.get('margin_delta_chi2'),
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
