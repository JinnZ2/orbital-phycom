"""
The Sun's and Moon's pull on the outside orbits, from a public ephemeris,
2026-12-29. Record: docs/ORBIT_TIDES_EPHEMERIS.md. Follows PR 24
(experiments/orbit_tides.py), which held both bodies still at mean distance
in the orbit plane; here their true positions come from JPL SPICE kernels
and move over the window, out of the orbit plane included.

Questions
  1. How big is each body's tide on the three new orbits over a 15-minute
     signal window, and how does that move with the epoch?
  2. Bits per seed on the codebook test when the receiver shares the
     sender's Sun and Moon, ignores them, or models them slightly
     differently (wrong epoch, or a different ephemeris).

Frame: the model's axes are ICRF (equatorial); the three satellites start
on the +x axis (vernal equinox) in Earth's equatorial plane, so where the
Sun and Moon sit relative to the constellation is set by the epoch alone.
A real constellation's orbit plane would be somewhere else; the epoch sweep
in `sizes` shows how much that geometry moves the answer.

Ephemeris: DE440s (Sun, Moon; JPL NAIF, public). Downloaded on first run to
experiments/data/ and checked against the SHA-256 below. DE421 is used only
for the "receiver on a different ephemeris" case. jplephem reads them; no
other SciPy dependence beyond what the repo already uses.

Run from the repo root (about 10 minutes for `bits` at 2,000 trials):
    python experiments/orbit_tides_ephemeris.py sizes
    python experiments/orbit_tides_ephemeris.py bits [trials_per_M]
Only a run at 2,000 trials writes the published results file; any other
count writes its own file beside it.
"""

import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)

import orbit_layout_compare as olc          # noqa: E402  (repo experiment machinery)
from core.orbit_layout import harmonic_orbits  # noqa: E402
from core.physics_constants import R_EARTH  # noqa: E402

PUBLISHED_TRIALS = 2000
EPOCH = '2026-06-01T00:00:00'          # TDB, the window's start for the bit runs
EPOCH_OFFSET_S = 3600.0                # receiver clock/epoch error in the mismatch case
DATA_DIR = os.path.join(HERE, 'data')
SOURCES = {
    'de440s.bsp': ('https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp',
                   'c1c7feeab882263fc493a9d5a5b2ddd71b54826cdf65d8d17a76126b260a49f2'),
    'de421.bsp': ('https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/a_old_versions/de421.bsp',
                  '08b20db2ae22488650641c5a9033e5bfda4b1c4b440cfeaf20f621cfa18ecdb3'),
}
# GM values from the DE440 header (NAIF, PCK/GM constants), m^3/s^2
GM_SUN = 1.32712440041279419e20
GM_MOON = 4.902800066163796e12
TABLE_DT = 0.25                        # s, body-position table resolution


# ---------------------------------------------------------------------------
# Ephemeris


def _download(name):
    import urllib.request
    url, sha = SOURCES[name]
    path = os.path.join(DATA_DIR, name)
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(path):
        print(f'downloading {name} from JPL NAIF ({url}) ...', flush=True)
        urllib.request.urlretrieve(url, path)
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    if h.hexdigest() != sha:
        raise RuntimeError(f'{name}: SHA-256 mismatch, expected {sha}')
    return path


def load_kernel(name='de440s.bsp'):
    from jplephem.spk import SPK
    return SPK.open(_download(name))


def julian_date(text):
    """ISO date-time (TDB assumed) to Julian date. Days only, no leap seconds."""
    import datetime as dt
    y, m = int(text[:4]), int(text[5:7])
    d = int(text[8:10]) + (int(text[11:13]) + int(text[14:16]) / 60) / 24
    a = (14 - m) // 12
    yy, mm = y + 4800 - a, m + 12 * a - 3
    return d + (153 * mm + 2) // 5 + 365 * yy + yy // 4 - yy // 100 + yy // 400 - 32045.5


def body_tables(kernel, jd0, window_s=900.0):
    """Geocentric Sun and Moon positions, metres, on a table over the window.

    Returns (times, R_sun, R_moon) with shapes (n,), (n, 3), (n, 3).
    """
    n = int(round(window_s / TABLE_DT)) + 1
    t = np.arange(n) * TABLE_DT
    jd = jd0 + t / 86400.0
    sun = (kernel[0, 10].compute(jd) - kernel[0, 3].compute(jd)).T * 1e3
    moon = kernel[3, 301].compute(jd).T * 1e3
    return t, sun, moon


def _interp(table, t):
    """Linear interpolation of a (n, 3) table at times t (seconds)."""
    x = np.atleast_1d(t) / TABLE_DT
    i = np.clip(np.floor(x).astype(int), 0, len(table) - 2)
    w = (x - i)[:, None]
    return (1 - w) * table[i] + w * table[i + 1]


# ---------------------------------------------------------------------------
# Tide and propagation


def tide(r, R_body, gm):
    """Third-body tide: pull on the satellite minus pull on the Earth.

    r: (..., 3) metres (satellite, geocentric). R_body: (3,) metres.
    """
    R2 = np.sum(R_body * R_body)
    s = R_body - r
    s2 = np.sum(s * s, axis=-1, keepdims=True)
    return gm * (s / (s2 * np.sqrt(s2)) - R_body / (R2 * np.sqrt(R2)))


def expand_tides(nets, kernel, jd0, bodies=('sun', 'moon'), layout='outside',
                 steps=3, deltaV_scale=0.001, symbol_period=300.0,
                 sample_dt=10.0, max_substep=0.5, want_velocity=False):
    """
    Phase rates (and optionally the final velocity) for many 9-value net
    seeds, with the Sun's and Moon's true moving positions in the dynamics.

    Same RK4 skeleton and channel definition as
    orbit_layout_compare.expand_net(), which it calls for the tide-free case.
    """
    nets = np.asarray(nets, float).reshape(-1, 3, 3)
    n = len(nets)
    _, radii = harmonic_orbits(olc.HARMONICS, orbit_layout=layout)
    radii = np.array(radii)
    r = np.zeros((n, 3, 3))
    v = np.zeros((n, 3, 3))
    r[:, :, 0] = radii
    v[:, :, 1] = np.sqrt(olc.MU_EARTH / radii)
    n_int = int(symbol_period / sample_dt)
    dt_s = symbol_period / n_int
    sub = int(np.ceil(dt_s / max_substep))
    dt = dt_s / sub
    window = steps * symbol_period
    if bodies:
        t_tab, sun, moon = body_tables(kernel, jd0, window)
    else:
        t_tab, sun, moon = None, None, None
    out = []

    def bodies_at(t):
        R = []
        for name in ('sun', 'moon'):
            if name in bodies:
                R.append(_interp(sun if name == 'sun' else moon, np.array([t]))[0])
            else:
                R.append(None)
        return R

    def acc(r, v, t):
        a = olc._acceleration(r)
        Rs, Rm = bodies_at(t)
        if Rs is not None:
            a = a + tide(r, Rs, GM_SUN)
        if Rm is not None:
            a = a + tide(r, Rm, GM_MOON)
        return a

    def sample():
        ch = []
        for i, j in olc.PAIRS:
            d = r[:, j] - r[:, i]
            rate = np.sum(d * (v[:, j] - v[:, i]), axis=1) / np.linalg.norm(d, axis=1)
            ch.append(2 * np.pi / olc.LAMBDA_RF * rate)
        out.append(np.stack(ch, axis=1))

    t = 0.0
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
                a1 = acc(r, v, t)
                v2 = v + dt / 2 * a1
                a2 = acc(r + dt / 2 * v, v2, t + dt / 2)
                v3 = v + dt / 2 * a2
                a3 = acc(r + dt / 2 * v2, v3, t + dt / 2)
                v4 = v + dt * a3
                a4 = acc(r + dt * v3, v4, t + dt)
                r = r + dt / 6 * (v + 2 * v2 + 2 * v3 + v4)
                v = v + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
                t += dt
            sample()
    waves = np.stack(out, axis=1)
    return (waves, v) if want_velocity else waves


# ---------------------------------------------------------------------------
# Codebook bits with the sender's truth and the receiver's table kept apart


def bits_pair(true_waves, recv_waves, trials, seed, noise_altitude=None):
    """Best Fano lower bound over codebook sizes.

    The receiver builds its codebook from recv_waves (what it expects each
    seed to look like); the observation is the sender's true wave plus the
    repo's noise model, and the receiver decodes nearest-neighbour in its
    own book. Same pool, chooser and noise as orbit_layout_compare.py.
    """
    nm = olc.PhaseRateNoiseModel(
        altitude=noise_altitude if noise_altitude is not None
        else olc.lowest_altitude('outside'))
    n, T, _ = true_waves.shape
    # The receiver's own mean comes off both sides, as in
    # orbit_tides.py bits() and olc.codebook_bits(): a component shared by
    # every pattern carries no bits, and the receiver may calibrate its own
    # table's mean away. What it cannot calibrate away is the difference
    # between its table and the truth, which stays in Y - X.
    m = recv_waves.reshape(n, -1).mean(axis=0)
    X = recv_waves.reshape(n, -1) - m
    Y = true_waves.reshape(n, -1) - m
    sq = np.sum(X ** 2, axis=1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * X @ X.T, 0.0))
    i, j = np.unravel_index(np.argmax(D), D.shape)
    chosen, mind = [int(i), int(j)], np.minimum(D[i], D[j])
    while len(chosen) < max(olc.SIZES):
        k = int(np.argmax(mind))
        chosen.append(k)
        mind = np.minimum(mind, D[k])
    sigma = nm.total_noise_std(300.0)
    rng = np.random.default_rng(seed)
    mismatch = float(np.abs(Y - X).max() / sigma)
    rows = []
    for M in olc.SIZES:
        idx = chosen[:M]
        book = X[idx]
        ks = rng.integers(M, size=trials)
        noise = np.stack([np.stack([nm.generate_noise(T, rng=rng) for _ in range(3)],
                                   axis=1).ravel() for _ in range(trials)])
        obs = Y[idx][ks] + noise
        d = np.sum(book ** 2, axis=1)[None] - 2 * obs @ book.T
        errors = int(np.sum(np.argmin(d, axis=1) != ks))
        rows.append(dict(M=M, symbol_error_rate=errors / trials, trials=trials,
                         bits_lower_bound=olc.fano_bits(M, errors / trials)))
    best = max(rows, key=lambda q: q['bits_lower_bound'])
    return dict(sigma=float(sigma), max_wave_mismatch_sigma=mismatch,
                best=best, rows=rows)


# ---------------------------------------------------------------------------
# Runs


def run_sizes(kernel):
    """Tide size per orbit across 2026 epochs; the propagated velocity change."""
    still = np.zeros((1, 9))
    jd0 = julian_date('2026-01-01T00:00:00')
    rows = []
    for k in range(16):
        jd = jd0 + 23 * k
        t, sun, moon = body_tables(kernel, jd)
        radii = np.array(harmonic_orbits(olc.HARMONICS, orbit_layout='outside')[1])
        r = np.zeros((3, 3))
        r[:, 0] = radii
        row = dict(epoch_jd=jd)
        # size as a bound: max tide norm over the window, times the window
        for name, tab, gm in (('sun', sun, GM_SUN), ('moon', moon, GM_MOON)):
            norms = np.array([np.linalg.norm(tide(r, tab[i], gm), axis=-1)
                              for i in range(len(t))])   # (n_t, 3)
            row[name + '_bound_mm_s'] = [
                float(norms[:, s].max() * 900.0 * 1e3) for s in range(3)]
        # propagated: velocity change over the window, still seed
        w_on, v_on = expand_tides(still, kernel, jd, want_velocity=True)
        w_off, v_off = expand_tides(still, kernel, jd, bodies=(),
                                    want_velocity=True)
        dv = np.linalg.norm(v_on[0] - v_off[0], axis=1)
        row['both_propagated_mm_s'] = [float(x * 1e3) for x in dv]
        rows.append(row)
        print(f'   JD {jd:.2f}  Sun bound '
              f'{[round(x, 2) for x in row["sun_bound_mm_s"]]} mm/s, Moon bound '
              f'{[round(x, 2) for x in row["moon_bound_mm_s"]]} mm/s, propagated '
              f'{[round(x, 2) for x in row["both_propagated_mm_s"]]} mm/s',
              flush=True)
    return rows


def run_bits(kernel, kernel_alt, trials, seed=2026):
    """The three receiver cases on the outside orbits, 1 mm/s, 3 pushes."""
    pool = olc.build_pool(256, np.random.default_rng(seed))
    jd0 = julian_date(EPOCH)
    out = dict(trials=trials, pool=len(pool), epoch=EPOCH, cases=[])

    def waves(bodies, kernel_, jd):
        return expand_tides(pool, kernel_, jd, bodies=bodies)

    # receiver waves for each case, sender waves fixed at the true ephemeris
    true = waves(('sun', 'moon'), kernel, jd0)
    none_w = waves((), kernel, jd0)
    recv = {
        'neither_end_models_them': none_w,
        'both_share_the_ephemeris': true,
        'receiver_ignores_them': none_w,
        'receiver_epoch_off_by_1h': waves(('sun', 'moon'), kernel,
                                          jd0 + EPOCH_OFFSET_S / 86400.0),
        'receiver_on_de421': waves(('sun', 'moon'), kernel_alt, jd0),
    }
    sender_for = {
        'neither_end_models_them': none_w,
        'both_share_the_ephemeris': true,
        'receiver_ignores_them': true,
        'receiver_epoch_off_by_1h': true,
        'receiver_on_de421': true,
    }
    for name, rw in recv.items():
        res = bits_pair(sender_for[name], rw, trials, seed + 1)
        out['cases'].append(dict(case=name, **res))
        b = res['best']
        print(f'   {name:32s} {b["bits_lower_bound"]:5.2f} bits (M={b["M"]}, '
              f'Pe {100 * b["symbol_error_rate"]:.1f}%, trials {trials}, '
              f'wave mismatch {res["max_wave_mismatch_sigma"]:.2f} sigma)',
              flush=True)

    # the ignore case across the epoch sweep from
    # orbit_tides_ephemeris_sizes.json, when it is there
    sizes_path = os.path.join(HERE, 'orbit_tides_ephemeris_sizes.json')
    if os.path.exists(sizes_path):
        with open(sizes_path) as f:
            sizes = json.load(f)
        out['ignore_by_epoch'] = []
        for row in sizes:
            jd = row['epoch_jd']
            t = waves(('sun', 'moon'), kernel, jd)
            q = waves((), kernel, jd)
            res = bits_pair(t, q, trials, seed + 1)
            out['ignore_by_epoch'].append(dict(epoch_jd=jd, **res))
            b = res['best']
            print(f'   ignore, JD {jd:.2f}              {b["bits_lower_bound"]:5.2f} bits '
                  f'(M={b["M"]}, Pe {100 * b["symbol_error_rate"]:.1f}%, '
                  f'mismatch {res["max_wave_mismatch_sigma"]:.2f} sigma)', flush=True)
        bb = [c['best']['bits_lower_bound'] for c in out['ignore_by_epoch']]
        out['ignore_by_epoch_summary'] = dict(
            epochs=len(bb), bits_min=min(bb), bits_max=max(bb))
        print(f'   ignore case across {len(bb)} epochs of 2026: '
              f'{min(bb):.2f} to {max(bb):.2f} bits', flush=True)
    return out


def results_path(trials):
    suffix = '' if trials == PUBLISHED_TRIALS else f'_{trials}trials'
    return os.path.join(HERE, f'orbit_tides_ephemeris_results{suffix}.json')


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'sizes'
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else PUBLISHED_TRIALS
    kernel = load_kernel('de440s.bsp')
    if mode == 'sizes':
        rows = run_sizes(kernel)
        with open(os.path.join(HERE, 'orbit_tides_ephemeris_sizes.json'), 'w') as f:
            json.dump(rows, f, indent=1)
        print('wrote orbit_tides_ephemeris_sizes.json')
    elif mode == 'bits':
        kernel_alt = load_kernel('de421.bsp')
        out = run_bits(kernel, kernel_alt, trials)
        with open(results_path(trials), 'w') as f:
            json.dump(out, f, indent=1)
        print('wrote', os.path.basename(results_path(trials)))
    elif mode == 'check':
        # one still seed, both bodies, against the tide-free expand_net
        still = np.zeros((1, 9))
        jd0 = julian_date(EPOCH)
        a = expand_tides(still, kernel, jd0, bodies=())
        b = olc.expand_net(still, 'outside')
        print('tide-free path identical to expand_net:',
              np.array_equal(a, b))
        w_on = expand_tides(still, kernel, jd0)
        print('largest phase-rate change from the tides (rad/s):',
              float(np.abs(w_on - b).max()))
    else:
        raise SystemExit('modes: sizes | bits | check')


if __name__ == '__main__':
    main()
