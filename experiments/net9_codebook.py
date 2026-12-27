"""
Experiment: a 9-value seed with a codebook (Pathfinder P1 + P2), 2026-12-16.

Question: how many bits per seed can actually be recovered, once the seed
is reduced to the 9 values the orbit carries (net along-track, radial and
cross-track delta-V per satellite) and messages are a codebook of
well-separated patterns instead of a continuous 15-value seed?

Method
  1. A 9-value net seed (a, b, c per satellite, |a|+|b|+|c| <= 1) is turned
     into the canonical 15-value seed with no thrust fired against itself
     (net_to_seed below) and expanded with the unchanged expander.
  2. Candidate pool: net seeds drawn evenly over the domain, plus the six
     vertices of each satellite's octahedron. Each is expanded once.
  3. Codebook of size M: greedy farthest-point selection on the expanded
     phase-rate waveforms (distance where the decoder works), starting
     from the pair furthest apart.
  4. Trials: pick a codeword at random, add PhaseRateNoiseModel noise per
     channel, decode by nearest waveform (minimum Euclidean distance; this
     is maximum likelihood for white Gaussian noise only; the model's noise
     also has a coloured ionospheric part).
  5. Bits per seed, lower bound by Fano's inequality:
        I >= log2 M - h(Pe) - Pe * log2(M - 1)
     with Pe the measured symbol error rate, h the binary entropy.

Run from the repo root:
    python experiments/net9_codebook.py [trials_per_M]

Note 2026-12-26: the 2026-12-16 results (net9_codebook_results.json and
_wide.json) were measured on the legacy inside orbits. To reproduce them:
    PHYCOM_ORBIT_LAYOUT=inside python experiments/net9_codebook.py
A run on the outside orbits writes to its own *_outside.json file.
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.orbit_layout import INSIDE, resolve_orbit_layout
from core.seed_expander import ThreeSatelliteExpander
from core.noise_model import PhaseRateNoiseModel
from core.seed_integrity import sample_domain, net_components, check_seed_domain


def net_to_seed(net9):
    """9 net values -> canonical 15-value seed with no opposing thrust."""
    net9 = np.asarray(net9, float).reshape(3, 3)
    seed = []
    for a, b, c in net9:
        p, r = max(a, 0.0), max(-a, 0.0)
        o, i = max(b, 0.0), max(-b, 0.0)
        w = 1.0 - abs(a) - abs(b)
        n = (w + c) / 2.0
        seed += [p, r, o, i, n]
    return np.array(seed)


def vertex_pool():
    """Each satellite at one of its 6 octahedron vertices (6**3 = 216)."""
    verts = [np.array(v) for v in
             ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1])]
    pool = []
    for va in verts:
        for vb in verts:
            for vc in verts:
                pool.append(np.concatenate([va, vb, vc]).astype(float))
    return pool


def build_pool(n_interior, rng):
    pool = vertex_pool()
    for s in sample_domain(n_interior, rng=rng):
        pool.append(net_components(s))
    return pool


def greedy_codebook(waves, M):
    """Farthest-point selection; returns indices and the minimum distance."""
    X = waves.reshape(len(waves), -1)
    sq = np.sum(X**2, axis=1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0.0))
    i, j = np.unravel_index(np.argmax(D), D.shape)
    chosen = [int(i), int(j)]
    mind = np.minimum(D[i], D[j])
    while len(chosen) < M:
        k = int(np.argmax(mind))
        chosen.append(k)
        mind = np.minimum(mind, D[k])
    sub = D[np.ix_(chosen, chosen)]
    dmin = float(np.min(sub[np.triu_indices(M, 1)]))
    return chosen, dmin


def fano_bits(M, pe):
    if pe <= 0:
        return float(np.log2(M))
    h = -pe * np.log2(pe) - (1 - pe) * np.log2(1 - pe) if pe < 1 else 0.0
    return float(max(0.0, np.log2(M) - h - pe * np.log2(max(M - 1, 1))))


def results_path(stem):
    """Results file for the layout in force; inside keeps the first name."""
    layout = resolve_orbit_layout()
    suffix = '' if layout == INSIDE else '_' + layout
    return os.path.join(os.path.dirname(__file__), stem + suffix + '.json')


def run(op, Ms, trials, seed=2026):
    rng = np.random.default_rng(seed)
    exp = ThreeSatelliteExpander(include_j2=True)
    nm = PhaseRateNoiseModel()
    kw = dict(steps=op['steps'], deltaV_scale=op['dv'], symbol_period=op['period'])
    t0 = time.time()
    pool = build_pool(op['n_interior'], rng)
    waves = []
    for net in pool:
        s = net_to_seed(net)
        assert check_seed_domain(s)[0]
        assert np.allclose(net_components(s), net)
        waves.append(exp.expand_seed(s, **kw)[1])
    waves = np.array(waves)
    n_samples = waves.shape[1]
    sigma = nm.total_noise_std(op['period'])
    rows = []
    for M in Ms:
        idx, dmin = greedy_codebook(waves, M)
        book = waves[idx].reshape(M, -1)
        errors = 0
        for _ in range(trials):
            k = int(rng.integers(M))
            obs = waves[idx[k]].copy()
            for ch in range(3):
                obs[:, ch] += nm.generate_noise(n_samples, integration_time=op['period'], rng=rng)
            d = np.sum((book - obs.reshape(1, -1))**2, axis=1)
            errors += int(np.argmin(d) != k)
        pe = errors / trials
        rows.append(dict(M=M, log2M=float(np.log2(M)), dmin_over_sigma=dmin / sigma,
                         symbol_error_rate=pe, errors=errors, trials=trials,
                         bits_lower_bound=fano_bits(M, pe)))
        print(json.dumps(dict(op=op['name'], **rows[-1])), flush=True)
    return dict(op=op, orbit_layout=exp.orbit_layout, pool=len(pool), n_samples=n_samples, sigma=sigma,
                seconds=round(time.time() - t0, 1), rows=rows)


OPS = [
    dict(name='default', dv=0.001, steps=3, period=300.0, n_interior=256),
    dict(name='2x_dv', dv=0.002, steps=3, period=300.0, n_interior=256),
    dict(name='2x_dv_6_steps', dv=0.002, steps=6, period=300.0, n_interior=256),
]

if __name__ == '__main__':
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    Ms = [2, 4, 8, 16, 32, 64, 128]
    out = [run(op, Ms, trials) for op in OPS]
    path = results_path('net9_codebook_results')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote', path)


# Second pass (same day): larger codebooks where the first pass saturated.
OPS_WIDE = [
    dict(name='default_wide', dv=0.001, steps=3, period=300.0, n_interior=1024),
    dict(name='2x_dv_wide', dv=0.002, steps=3, period=300.0, n_interior=1024),
    dict(name='2x_dv_6_steps_wide', dv=0.002, steps=6, period=300.0, n_interior=1024),
]


def wide(trials=400):
    Ms = [64, 128, 256, 512, 1024]
    out = [run(op, Ms, trials) for op in OPS_WIDE]
    path = results_path('net9_codebook_results_wide')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote', path)
