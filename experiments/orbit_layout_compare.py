"""
Experiment: the 9-value codebook on orbits outside and inside the Earth,
2026-12-26. Record: docs/ORBIT_LAYOUT.md.

Questions
  1. How many bits per seed does each layout carry, with the noise held at
     500 km altitude (as it was for every orbit before 2026-12-26) and with
     it at the height of the lowest satellite, range cost included?
  2. Why do the bits fall when the orbits move out? Test: hold the pushes,
     the noise and the number of samples fixed, and change only how much of
     an orbit the window covers.
  3. How far off is a receiver that leaves out sunlight pressure and drag?

NumPy only, so it runs where SciPy does not. The propagator here is a second,
independent implementation of ThreeSatelliteExpander.expand_seed() (fixed-step
RK4, all seeds at once); tests/test_orbit_layout.py checks it against the real
one in both layouts. Interior pool points come from a NumPy Dirichlet draw,
not the Sobol sampler of net9_codebook.py, so results match that experiment to
trial scatter, not digit for digit.

Run from the repo root (about a minute):
    python experiments/orbit_layout_compare.py [trials_per_M]
Only a run at the published 2,000 trials writes the published results file; any
other count writes orbit_layout_compare_results_<count>trials.json beside it.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.noise_model import PhaseRateNoiseModel
from core.orbit_layout import harmonic_orbits
from core.physics_constants import (
    MU_EARTH, J2_EARTH, R_EARTH, R_EARTH_EQUATORIAL, LAMBDA_RF, ALTITUDE_REF,
    P_SOLAR, SAT_CD_DEFAULT, SAT_AREA_DEFAULT, SAT_MASS_DEFAULT, SAT_CR_DEFAULT
)

HARMONICS = (2, 3, 5)
PAIRS = ((0, 1), (1, 2), (0, 2))
SIZES = (2, 4, 8, 16, 32, 64, 128, 256)
WINDOW_SHARES = (0.025, 0.05, 0.1, 0.2, 0.5, 1.0)
PUBLISHED_TRIALS = 2000

# Published 500 km densities, kg/m^3 (sources: PR 20, net9_codebook_forces.py).
# On the outside orbits they are an upper bound, not a value: the lowest
# satellite is 4,536 km up and no density table used here reaches it.
RHO_500KM_MEAN = 5.2148e-13     # U.S. Standard Atmosphere 1976
RHO_500KM_HIGH = 3.23e-12       # Jacchia 1971, exospheric 1400 K
BALLISTIC = SAT_CD_DEFAULT * SAT_AREA_DEFAULT / SAT_MASS_DEFAULT
A_SRP = P_SOLAR * SAT_CR_DEFAULT * SAT_AREA_DEFAULT / SAT_MASS_DEFAULT


def _acceleration(r):
    """Point mass + J2, same formula as core/seed_expander.py. r: (..., 3)."""
    rn2 = np.sum(r * r, axis=-1, keepdims=True)
    rn = np.sqrt(rn2)
    zr2 = r[..., 2:3]**2 / rn2
    k = 1.5 * J2_EARTH * MU_EARTH * R_EARTH_EQUATORIAL**2 / (rn2 * rn2 * rn)
    shape = np.concatenate([5 * zr2 - 1, 5 * zr2 - 1, 5 * zr2 - 3], axis=-1)
    return -MU_EARTH * r / (rn2 * rn) + k * r * shape


def expand_net(nets, layout, steps=3, deltaV_scale=0.001, symbol_period=300.0,
               sample_dt=10.0, max_substep=0.5, rho=None):
    """
    Phase rates for many 9-value net seeds at once.

    Args:
        nets: Array (n, 9): along-track, radial, cross-track per satellite,
            as fractions of deltaV_scale (core.seed_integrity.net_components).
        layout: 'outside' or 'inside'.
        steps, deltaV_scale, symbol_period: as in expand_seed().
        sample_dt: Seconds between samples.
        max_substep: Longest RK4 step in seconds.
        rho: None for gravity only, else add sunlight pressure (push fixed
            along +x, away from a Sun on the -x side) and drag at this
            constant density in kg/m^3.

    Returns:
        Array (n, samples, 3), channels AB, BC, AC, in rad/s.
    """
    nets = np.asarray(nets, float).reshape(-1, 3, 3)
    n = len(nets)
    _, radii = harmonic_orbits(HARMONICS, orbit_layout=layout)
    radii = np.array(radii)
    r = np.zeros((n, 3, 3))
    v = np.zeros((n, 3, 3))
    r[:, :, 0] = radii
    v[:, :, 1] = np.sqrt(MU_EARTH / radii)
    n_int = int(symbol_period / sample_dt)
    dt_s = symbol_period / n_int
    sub = int(np.ceil(dt_s / max_substep))
    dt = dt_s / sub
    out = []

    def acc(r, v):
        a = _acceleration(r)
        if rho is not None:
            a = a - 0.5 * rho * BALLISTIC * np.linalg.norm(v, axis=-1, keepdims=True) * v
            a[..., 0] += A_SRP
        return a

    def sample():
        ch = []
        for i, j in PAIRS:
            d = r[:, j] - r[:, i]
            rate = np.sum(d * (v[:, j] - v[:, i]), axis=1) / np.linalg.norm(d, axis=1)
            ch.append(2 * np.pi / LAMBDA_RF * rate)
        out.append(np.stack(ch, axis=1))

    for _ in range(steps):
        V = v / np.linalg.norm(v, axis=2, keepdims=True)
        h = np.cross(r, v)
        B = h / np.linalg.norm(h, axis=2, keepdims=True)
        N = np.cross(V, B)
        v = v + deltaV_scale * (nets[..., 0:1] * V + nets[..., 1:2] * N
                                + nets[..., 2:3] * B)
        sample()
        for _ in range(n_int):
            for _ in range(sub):
                a1 = acc(r, v)
                v2 = v + dt / 2 * a1
                a2 = acc(r + dt / 2 * v, v2)
                v3 = v + dt / 2 * a2
                a3 = acc(r + dt / 2 * v2, v3)
                v4 = v + dt * a3
                a4 = acc(r + dt * v3, v4)
                r = r + dt / 6 * (v + 2 * v2 + 2 * v3 + v4)
                v = v + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
            sample()
    return np.stack(out, axis=1)


def build_pool(n_interior, rng):
    """216 octahedron-vertex patterns plus evenly drawn interior points."""
    verts = np.concatenate([np.eye(3), -np.eye(3)])
    pool = [np.concatenate([a, b, c]) for a in verts for b in verts for c in verts]
    s = rng.dirichlet(np.ones(6), size=(n_interior, 3))
    inner = np.stack([s[..., 0] - s[..., 1], s[..., 2] - s[..., 3],
                      s[..., 4] - s[..., 5]], axis=-1)
    return np.concatenate([np.array(pool), inner.reshape(n_interior, 9)])


def fano_bits(M, pe):
    if pe <= 0:
        return float(np.log2(M))
    h = -pe * np.log2(pe) - (1 - pe) * np.log2(1 - pe) if pe < 1 else 0.0
    return float(max(0.0, np.log2(M) - h - pe * np.log2(max(M - 1, 1))))


def codebook_bits(waves, noise_altitude, trials, rng, link_range=None):
    """Best Fano lower bound over codebook sizes, as in net9_codebook.py."""
    nm = PhaseRateNoiseModel(altitude=noise_altitude, link_range=link_range)
    n, T, _ = waves.shape
    X = waves.reshape(n, -1)
    X = X - X.mean(axis=0)          # shared part drops out of every distance
    sq = np.sum(X**2, axis=1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * X @ X.T, 0.0))
    i, j = np.unravel_index(np.argmax(D), D.shape)
    chosen, mind = [int(i), int(j)], np.minimum(D[i], D[j])
    while len(chosen) < max(SIZES):
        k = int(np.argmax(mind))
        chosen.append(k)
        mind = np.minimum(mind, D[k])
    sigma = nm.total_noise_std(300.0)
    rows = []
    for M in SIZES:
        idx = chosen[:M]
        book = X[idx]
        ks = rng.integers(M, size=trials)
        noise = np.stack([np.stack([nm.generate_noise(T, rng=rng) for _ in range(3)],
                                   axis=1).ravel() for _ in range(trials)])
        obs = book[ks] + noise
        d = np.sum(book**2, axis=1)[None] - 2 * obs @ book.T
        errors = int(np.sum(np.argmin(d, axis=1) != ks))
        sub = D[np.ix_(idx, idx)]
        rows.append(dict(M=M, symbol_error_rate=errors / trials, trials=trials,
                         dmin_over_sigma=float(sub[np.triu_indices(M, 1)].min() / sigma),
                         bits_lower_bound=fano_bits(M, errors / trials)))
    best = max(rows, key=lambda q: q['bits_lower_bound'])
    return dict(sigma=float(sigma), best=best, rows=rows)


def lowest_altitude(layout):
    return min(harmonic_orbits(HARMONICS, orbit_layout=layout)[1]) - R_EARTH


def results_path(trials):
    """The published file at the published trial count, else a file of its own."""
    suffix = '' if trials == PUBLISHED_TRIALS else f'_{trials}trials'
    return os.path.join(os.path.dirname(__file__),
                        f'orbit_layout_compare_results{suffix}.json')


def main(trials=PUBLISHED_TRIALS, seed=2026):
    pool = build_pool(256, np.random.default_rng(seed))
    out = dict(trials=trials, pool=len(pool), layouts=[], window=[], range=[], forces=[])

    print("1. bits per seed by layout; noise held at 500 km and noise at the"
          " lowest satellite (with range cost)")
    for layout in ('inside', 'outside'):
        for dv, steps in ((0.001, 3), (0.002, 3), (0.002, 6)):
            w = expand_net(pool, layout, steps=steps, deltaV_scale=dv)
            row = dict(layout=layout, deltaV_scale=dv, steps=steps,
                       response_rms=float(np.sqrt(np.mean((w - w.mean(axis=0))**2))))
            for name, alt in (('noise_500km', ALTITUDE_REF),
                              ('noise_own_height', lowest_altitude(layout))):
                row[name] = codebook_bits(w, alt, trials, np.random.default_rng(seed + 1))
            out['layouts'].append(row)
            a, b = row['noise_500km'], row['noise_own_height']
            print(f"   {layout:8s} {dv*1e3:.0f} mm/s {steps} steps   "
                  f"{a['best']['bits_lower_bound']:5.2f} bits (M={a['best']['M']}, "
                  f"sigma {a['sigma']:.3f})   {b['best']['bits_lower_bound']:5.2f} bits "
                  f"(M={b['best']['M']}, sigma {b['sigma']:.3f})", flush=True)

    print("2. same pushes, noise (500 km) and sample count; only the window length moves"
          " (1 mm/s, 3 steps)")
    for layout in ('inside', 'outside'):
        periods, _ = harmonic_orbits(HARMONICS, orbit_layout=layout)
        ref = float(np.exp(np.mean(np.log(periods))))
        for share in WINDOW_SHARES:
            period = share * ref / 3
            w = expand_net(pool, layout, symbol_period=period, sample_dt=period / 30,
                           max_substep=min(2.0, period / 60))
            res = codebook_bits(w, ALTITUDE_REF, trials, np.random.default_rng(seed + 1))
            row = dict(layout=layout, window_share=share, window_s=3 * period,
                       response_rms=float(np.sqrt(np.mean((w - w.mean(axis=0))**2))),
                       **res)
            out['window'].append(row)
            print(f"   {layout:8s} window {share:5.3f} of an orbit ({3*period/60:6.1f} min)"
                  f"   {res['best']['bits_lower_bound']:5.2f} bits (M={res['best']['M']})"
                  f"   response {row['response_rms']:.4f} rad/s", flush=True)

    print("   range check, outside, 1 mm/s, 3 steps, noise at own height")
    w = expand_net(pool, 'outside')
    for name, rng_m in (('no range cost', R_EARTH + ALTITUDE_REF),
                        ('typical range (default)', None),
                        ('longest pair in 30 min', 12671e3),
                        ('longest possible pair', None)):
        if name == 'longest possible pair':
            radii = harmonic_orbits(HARMONICS, orbit_layout='outside')[1]
            rng_m = radii[1] + radii[2]
        res = codebook_bits(w, lowest_altitude('outside'), trials,
                            np.random.default_rng(seed + 1), link_range=rng_m)
        out['range'].append(dict(case=name, link_range_m=rng_m, **res))
        print(f"   {name:24s} sigma {res['sigma']:.4f}   "
              f"{res['best']['bits_lower_bound']:5.2f} bits", flush=True)

    print("3. largest phase-rate error over 900 s when the receiver leaves out"
          " sunlight and drag (500 km density)")
    still = np.zeros((1, 9))
    for layout in ('inside', 'outside'):
        plain = expand_net(still, layout)
        row = dict(layout=layout)
        for name, rho in (('sunlight_only', 0.0), ('mean_density', RHO_500KM_MEAN),
                          ('high_density', RHO_500KM_HIGH)):
            row[name] = float(np.abs(expand_net(still, layout, rho=rho) - plain).max())
        out['forces'].append(row)
        print(f"   {layout:8s} sunlight only {row['sunlight_only']:.4f}   mean "
              f"{row['mean_density']:.4f}   high {row['high_density']:.4f} rad/s")
    path = results_path(trials)
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote', path)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else PUBLISHED_TRIALS)
