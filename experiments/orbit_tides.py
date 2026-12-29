"""
Do the Moon's and Sun's tides cost bits on the outside orbits when the receiver leaves them out? 2026-12-29.
Record: docs/ORBIT_LAYOUT.md. NumPy only, except "check", which uses the repo's own expander (SciPy).
Run from the repo root:
  python experiments/orbit_tides.py sweep | check | bits <case>
  cases: none  shared<angle>  omit<angle>_<Sun minus Moon>  scale<part missing>  turn<degrees>
         moononly  sunonly  light  removed
Tide on a satellite at r from a body at R:  GM * ((R - r)/|R - r|^3 - R/|R|^3)   (pull on it minus pull on the Earth)
Bodies held still for the 15 minutes. angle = degrees from +x, the line the three satellites start on, in the orbit plane.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, '..'), HERE]
import numpy as np
import orbit_layout_compare as olc
GM_MOON, D_MOON = 4.9048695e12, 3.844e8       # mean distance
GM_SUN, D_SUN = 1.32712440018e20, 1.495978707e11
base = olc._acceleration
def unit(deg, dec=0.):
    a, d = np.radians([deg, dec]); return np.array([np.cos(a)*np.cos(d), np.sin(a)*np.cos(d), np.sin(d)])
def tide(r, moon, sun, scale=1.):
    out = 0.
    for gm, dist, u in ((GM_MOON, D_MOON, moon), (GM_SUN, D_SUN, sun)):
        if u is None: continue
        R = dist * u; s = R - r
        out = out + gm * (s / np.sum(s*s, -1, keepdims=True)**1.5 - R / dist**3)
    return scale * out
def expand(nets, moon=None, sun=None, scale=1., **k):
    olc._acceleration = (lambda r: base(r) + tide(r, moon, sun, scale)) if (moon is not None or sun is not None) else base
    try: return olc.expand_net(nets, 'outside', **k)
    finally: olc._acceleration = base
SIG = olc.PhaseRateNoiseModel(altitude=olc.lowest_altitude('outside')).total_noise_std(300.)
def bits(true, dec, trials=2000, seed=2027, dv=None):
    """codebook_bits() with the sender's true waves and the receiver's own table kept apart."""
    nm = olc.PhaseRateNoiseModel(altitude=olc.lowest_altitude('outside')); n, T, _ = dec.shape
    m = dec.reshape(n, -1).mean(0); X = dec.reshape(n, -1) - m; Y = true.reshape(n, -1) - m
    sq = (X**2).sum(1); D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2*X@X.T, 0))
    i, j = np.unravel_index(np.argmax(D), D.shape); ch = [int(i), int(j)]; mi = np.minimum(D[i], D[j])
    while len(ch) < 256: k = int(np.argmax(mi)); ch.append(k); mi = np.minimum(mi, D[k])
    rng = np.random.default_rng(seed); best = (0, 0, 0); clean = 0
    for M in olc.SIZES:
        idx = ch[:M]; ks = rng.integers(M, size=trials)
        noise = np.stack([np.stack([nm.generate_noise(T, rng=rng) for _ in range(3)], 1).ravel() for _ in range(trials)])
        near = lambda o: np.argmin((X[idx]**2).sum(1)[None] - 2*o@X[idx].T, 1)
        pe = np.mean(near(Y[idx][ks] + noise) != ks); b = olc.fano_bits(M, pe)
        if M == 32: at32 = pe; clean = np.mean(near(Y[idx]) != np.arange(M))
        if b > best[0]: best = (b, M, pe)
    return 'bits %.2f (M=%d, Pe %.1f%%) | at 32 patterns %.1f%% wrong, %.0f%% wrong with no noise at all' % (best[0], best[1], 100*best[2], 100*at32, 100*clean)
still = np.zeros((1, 9)); mode = sys.argv[1]
if mode == 'sweep':
    r = np.array(olc.harmonic_orbits((2, 3, 5), orbit_layout='outside')[1])
    for name, m, s in (('Moon', unit(0), None), ('Sun', None, unit(0))):
        a = tide(np.stack([r, 0*r, 0*r], 1), m, s); print(name, 'tide on the line, mm/s over 900 s:', np.round(np.linalg.norm(a, axis=1)*900e3, 2))
    p = expand(still, max_substep=2.); f = lambda *a, **k: np.abs(expand(still, *a, max_substep=2., **k) - p)
    print('sigma per sample %.4f rad/s. Largest phase-rate error in 15 min (rad/s), channels AB BC AC' % SIG)
    for lab, off in (('Sun in line with Moon', 0), ('Sun at right angle', 90)):
        for ang in range(0, 180, 15):
            e = f(unit(ang), unit(ang+off)); print('  %-22s Moon at %3d: %s  max %.3f = %.1f sigma' % (lab, ang, np.round(e.max((0, 1)), 3), e.max(), e.max()/SIG))
    e = f(unit(0, 28), unit(0, 23)); print('  Moon 28, Sun 23 deg off the orbit plane, at 0: max %.3f' % e.max())
    for lab, a in (('Moon only at 0', (unit(0), None)), ('Sun only at 0', (None, unit(0)))): print('  %s: max %.3f' % (lab, f(*a).max()))
    print('  sunlight pressure only: max %.4f | drag at 500 km mean air + sunlight: %.4f' % tuple(np.abs(olc.expand_net(still, 'outside', max_substep=2., rho=x) - p).max() for x in (0., olc.RHO_500KM_MEAN)))
elif mode == 'check':
    from core.seed_expander import ThreeSatelliteExpander as E
    m, s = unit(0), unit(0); S = [1/6]*15; K = dict(steps=3, deltaV_scale=.001, symbol_period=300.)
    force = lambda r, v: tide(r, m, s)
    a = E(orbit_layout='outside', extra_acceleration=force).expand_seed(S, **K)[1] - E(orbit_layout='outside').expand_seed(S, **K)[1]
    b = (expand(still, m, s) - expand(still))[0]
    print('repo expander', np.abs(a).max(0), 'compare script', np.abs(b).max(0), 'shapes', a.shape, b.shape)
else:
    pool = olc.build_pool(256, np.random.default_rng(2026)); W = lambda *a, **k: expand(pool, *a, max_substep=2., **k)
    c = mode_case = sys.argv[2]; a0 = (unit(0), unit(0)); plain = lambda: W()
    if c == 'none': w = W(); r = bits(w, w)
    elif c.startswith('shared'): d = int(c[6:]); w = W(unit(d), unit(d)); r = bits(w, w)
    elif c.startswith('omit'):
        d, o = map(int, c[4:].split('_')); t = W(unit(d), unit(d+o)); q = W(); r = bits(t, q)
        g = (t - q).reshape(len(pool), -1); r += ' | error differs between patterns by %.1e sigma' % (np.abs(g - g.mean(0)).max()/SIG)
    elif c.startswith('scale'): r = bits(W(*a0), W(*a0, scale=1 - float(c[5:])))
    elif c.startswith('turn'): d = float(c[4:]); r = bits(W(*a0), W(unit(d), unit(d)))
    elif c == 'moononly': r = bits(W(*a0), W(unit(0), None))
    elif c == 'sunonly': r = bits(W(*a0), W(None, unit(0)))
    elif c == 'light': r = bits(olc.expand_net(pool, 'outside', max_substep=2., rho=0.), W())
    elif c == 'removed':     # receiver leaves tides out but takes off a shared offset it knows from a past seed, waves noise free
        t = W(*a0); q = W(); r = bits(t - (t[:1] - q[:1]), q)
    print('%-12s %s' % (c, r), flush=True)
