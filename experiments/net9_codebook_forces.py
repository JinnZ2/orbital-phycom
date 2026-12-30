"""
Experiment: the 9-value codebook test with the forces the shared model leaves
out (Pathfinder P5), 2026-12-26.

Question: experiments/net9_codebook.py (PR #19) measured 5.4 bits per seed at
the default operating point and 6.9 at 2 mm/s, with drag and solar radiation
pressure (SRP) absent from the expander. How do those numbers move when the
true dynamics include SRP and atmospheric drag at published 500 km densities,
and how much of the channel survives when the decoder's model of those forces
is wrong (omitted, or nominal when the truth is low/high solar activity)?

Published densities at 500 km (constant in time; see Scope in the results
file for what that means given the expander's orbit radii):

  mean, moderate solar activity   5.2148e-13 kg/m^3
      U.S. Standard Atmosphere, 1976, main table (geometric altitude 500 km,
      geopotential 463.5 km, T = 999.236 K). Reproduced by P. Bradt,
      "Tables of the U.S. Standard Atmosphere, 1976", https://www.pdas.com/bigtables.html
      The 1976 Standard is defined for mean annual, mid-latitude conditions
      during moderate solar activity (AFRL Handbook of Geophysics and the
      Space Environment, 1985, Chapter 14, section 14.1.1).
  low solar activity              6.99e-14 kg/m^3
      Jacchia 1971 reference atmosphere, exospheric temperature 700 K,
      AFRL Handbook of Geophysics and the Space Environment (1985),
      ed. Adolph S. Jursa, Chapter 14 "Standard and Reference Atmospheres"
      (Champion, Cole, Kantor), Table 14-14. Copy distributed by NOAA NCEI:
      https://www.ngdc.noaa.gov/stp/space-weather/online-publications/miscellaneous/afrl_publications/handbook_1985/Chptr14.pdf
  high solar activity             3.23e-12 kg/m^3
      same table, exospheric temperature 1400 K.

  The exospheric-temperature parameter maps to solar activity through the
  global night-time minimum Tc = 379 + 3.24 F10.7 plus diurnal and geomagnetic
  terms (same chapter, Eq. 14.20 region); the mapping is approximate, so the
  700 K / 1400 K cases are read as "near solar-minimum night" and "strong
  solar and geomagnetic activity, daytime".

SRP: constant magnitude P_SOLAR * CR * A / m from core.physics_constants
(P_SOLAR = 4.56e-6 N/m^2 at 1 AU, CR = 1.2, A = 1.0 m^2, m = 50 kg), fixed
sun-line direction [1, 0, 0] in the integration frame. SUN_DIR is the direction
sunlight travels, away from the Sun: +x is anti-sun, so the push is
+A_SRP * SUN_DIR. A frame that puts +x toward the Sun must flip SUN_DIR. No
Earth shadow, no attitude dependence.

Satellite drag parameters: Cd = 2.2, A = 1.0 m^2, m = 50 kg (the repo's
SAT_*_DEFAULT), so Cd*A/m = 0.044 m^2/kg. Drag acts opposite the velocity
vector with the case density held constant: 0.5 * rho * |v|**2 * (Cd*A/m).
The velocity is the inertial satellite velocity v; the drag leaves out the air
turning with the Earth (the co-rotating wind omega_E x r: about 0.5 km/s at
500 km altitude over the equator, and 0.17, 0.24 and 0.32 km/s at the three
inside radii this script runs; still a few percent of orbital speed).

Correction 2026-12-30: the co-rotating wind was first labelled "about 0.5 km/s
at the equator". That is the air's speed at 500 km altitude over the equator;
at the three inside radii this script runs it is 0.17, 0.24 and 0.32 km/s.

Correction 2026-12-26: the first run (commit 0b007c8) used |v| instead of
|v|**2 in make_forces(), so the drag tested was about 10,000 times too weak.

Scenarios (per operating point):
  S0 both models force-free                     (reproduces PR #19)
  S1 both models: SRP + drag at the mean density (forces shared, exact)
  S2 truth: SRP + mean drag; decoder: no forces  (forces omitted by decoder)
  S3 truth: SRP + low or high drag; decoder: SRP + mean drag
     (density mis-modeled between published solar-activity cases)

Run from the repo root:
    python experiments/net9_codebook_forces.py [trials_per_M]

The run uses the legacy inside orbits unless told otherwise. With PR #21 merged,
    PHYCOM_ORBIT_LAYOUT=outside python experiments/net9_codebook_forces.py
runs the outside orbits and writes net9_codebook_forces_results_outside.json.
A trial count other than 400 gets its own file name with the layout and trial
count.
"""

import inspect
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.physics_constants import (
    ALTITUDE_REF, P_SOLAR, SAT_CD_DEFAULT, SAT_AREA_DEFAULT, SAT_MASS_DEFAULT, SAT_CR_DEFAULT
)
from core.seed_expander import ThreeSatelliteExpander
from core.noise_model import PhaseRateNoiseModel
from core.seed_integrity import check_seed_domain
sys.path.insert(0, os.path.dirname(__file__))
from net9_codebook import (
    build_pool, net_to_seed, greedy_codebook, fano_bits
)

# Published 500 km densities, kg/m^3 (sources in the module docstring).
RHO_500KM = {
    'ussra76_mean': 5.2148e-13,
    'jacchia_700K_low': 6.99e-14,
    'jacchia_1400K_high': 3.23e-12,
}

# Ballistic coefficient Cd*A/m (m^2/kg) and SRP parameters, from the repo's
# own defaults, so the force magnitudes line up with core/noise_model.py.
BALLISTIC = SAT_CD_DEFAULT * SAT_AREA_DEFAULT / SAT_MASS_DEFAULT
A_SRP = P_SOLAR * SAT_CR_DEFAULT * SAT_AREA_DEFAULT / SAT_MASS_DEFAULT
# Direction sunlight travels, away from the Sun: +x is anti-sun.
SUN_DIR = np.array([1.0, 0.0, 0.0])

# Orbit radii (m) of the inside layout every result here was measured on.
INSIDE_RADII = (4328.4588e3, 3303.2323e3, 2349.8489e3)


def make_forces(rho):
    """extra_acceleration(r, v): SRP (fixed sun-line) + drag at density rho.

    SUN_DIR = [1, 0, 0] points away from the Sun along the sunlight, so SRP
    pushes +x. Drag uses inertial v and leaves out the co-rotating air
    (omega_E x r).
    """
    def extra(r, v):
        v_mag = np.linalg.norm(v)
        a = A_SRP * SUN_DIR
        # v is inertial; the co-rotating air (omega_E x r) is left out.
        if v_mag > 0:
            a = a - 0.5 * rho * v_mag**2 * BALLISTIC * (v / v_mag)
        return a
    extra.force_id = f'sunlight +x and drag(rho={rho!r})'
    return extra


def expand_pool(exp, pool, kw):
    waves = []
    for net in pool:
        s = net_to_seed(net)
        assert check_seed_domain(s)[0]
        waves.append(exp.expand_seed(s, **kw)[1])
    return np.array(waves)


def run_case(name, op, true_exp, dec_exp, pool, trials, Ms, rng):
    kw = dict(steps=op['steps'], deltaV_scale=op['dv'], symbol_period=op['period'])
    t0 = time.time()
    true_waves = expand_pool(true_exp, pool, kw)
    dec_waves = true_waves if dec_exp is true_exp else expand_pool(dec_exp, pool, kw)
    nm = PhaseRateNoiseModel()
    n_samples = true_waves.shape[1]
    sigma = nm.total_noise_std(op['period'])
    rows = []
    for M in Ms:
        idx, dmin = greedy_codebook(dec_waves, M)
        # observed waveforms come from the true dynamics
        book_true3 = true_waves[idx]
        book_true = book_true3.reshape(M, -1)
        book_dec = dec_waves[idx].reshape(M, -1)
        errors = 0
        for _ in range(trials):
            k = int(rng.integers(M))
            obs = book_true3[k].copy()
            for ch in range(3):
                obs[:, ch] += nm.generate_noise(n_samples, integration_time=op['period'], rng=rng)
            d = np.sum((book_dec - obs.reshape(1, -1))**2, axis=1)
            errors += int(np.argmin(d) != k)
        pe = errors / trials
        rows.append(dict(M=M, log2M=float(np.log2(M)),
                         dmin_over_sigma=dmin / sigma,
                         symbol_error_rate=pe, errors=errors, trials=trials,
                         bits_lower_bound=fano_bits(M, pe)))
        print(json.dumps(dict(op=op['name'], case=name, **rows[-1])), flush=True)
    return dict(case=name, op=op, rows=rows,
                seconds=round(time.time() - t0, 1))


def force_magnitudes():
    """Order-of-magnitude table for the results file (at |v| of each orbit).

    The radii are explicitly the legacy inside layout, so importing this
    function alone does not follow the outside default once PR #21 is in.
    """
    from core.physics_constants import MU_EARTH
    out = {}
    params = inspect.signature(ThreeSatelliteExpander).parameters
    expander = (ThreeSatelliteExpander(orbit_layout='inside')
                if 'orbit_layout' in params else ThreeSatelliteExpander())
    for h, r in zip((2, 3, 5), expander.semi_major):
        v = np.sqrt(MU_EARTH / r)
        out[f'sat_h{h}'] = dict(
            radius_km=round(r / 1e3, 1), speed_km_s=round(v / 1e3, 3),
            a_drag_ussra76=0.5 * RHO_500KM['ussra76_mean'] * v**2 * BALLISTIC,
            a_drag_low=0.5 * RHO_500KM['jacchia_700K_low'] * v**2 * BALLISTIC,
            a_drag_high=0.5 * RHO_500KM['jacchia_1400K_high'] * v**2 * BALLISTIC,
        )
    out['a_srp'] = A_SRP
    return out


OPS = [
    dict(name='default', dv=0.001, steps=3, period=300.0),
    dict(name='2x_dv', dv=0.002, steps=3, period=300.0),
]

SCENARIOS = ['S0_no_forces', 'S1_shared', 'S2_decoder_omits',
             'S3_low_vs_mean', 'S3_high_vs_mean']


def select_layout():
    """
    Pick the orbit layout for this run: inside unless outside is asked for.

    PR #21 adds core/orbit_layout.py with 'outside' as the default. The results
    here were measured on the inside orbits, so this script stays on inside
    unless PHYCOM_ORBIT_LAYOUT says otherwise. The setting drives the expander
    and the noise model together; both are checked before anything runs.
    Called only when run as a script, so importing this module changes nothing.
    """
    layout = os.environ.get('PHYCOM_ORBIT_LAYOUT') or 'inside'
    os.environ['PHYCOM_ORBIT_LAYOUT'] = layout
    radii = ThreeSatelliteExpander().semi_major
    altitude = PhaseRateNoiseModel().altitude
    inside_orbits = np.allclose(radii, INSIDE_RADII, rtol=1e-6)
    inside_noise = altitude == ALTITUDE_REF
    if (inside_orbits, inside_noise) != (layout == 'inside',) * 2:
        raise RuntimeError(f'layout {layout!r} asked for, but the orbits are at '
                           f'{radii} m and the noise model at {altitude} m')
    return layout


def results_path(layout, trials=400):
    """Results file for a layout and trial count.

    Inside at 400 trials keeps the original name. Any other layout or trial
    count gets the layout and/or trial count in the file name.
    """
    parts = []
    if layout != 'inside' or trials != 400:
        parts.append(layout)
    if trials != 400:
        parts.append(f'{trials}trials')
    suffix = '_' + '_'.join(parts) if parts else ''
    return os.path.join(os.path.dirname(__file__),
                        f'net9_codebook_forces_results{suffix}.json')


if __name__ == '__main__':
    layout = select_layout()
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    Ms = [2, 4, 8, 16, 32, 64, 128]
    seed = 2026
    rng = np.random.default_rng(seed)
    pool = build_pool(256, rng=rng)
    print(json.dumps(dict(pool=len(pool), ballistic_CdA_m=BALLISTIC,
                          a_srp=A_SRP, rho=RHO_500KM)), flush=True)
    out = []
    for op in OPS:
        exp_plain = ThreeSatelliteExpander(include_j2=True)
        exp_mean = ThreeSatelliteExpander(
            include_j2=True, extra_acceleration=make_forces(RHO_500KM['ussra76_mean']))
        exp_low = ThreeSatelliteExpander(
            include_j2=True, extra_acceleration=make_forces(RHO_500KM['jacchia_700K_low']))
        exp_high = ThreeSatelliteExpander(
            include_j2=True, extra_acceleration=make_forces(RHO_500KM['jacchia_1400K_high']))
        pairs = [
            ('S0_no_forces', exp_plain, exp_plain),
            ('S1_shared', exp_mean, exp_mean),
            ('S2_decoder_omits', exp_mean, exp_plain),
            ('S3_low_vs_mean', exp_low, exp_mean),
            ('S3_high_vs_mean', exp_high, exp_mean),
        ]
        for name, true_exp, dec_exp in pairs:
            out.append(run_case(name, op, true_exp, dec_exp, pool, trials, Ms,
                               np.random.default_rng(seed + 1)))
    path = results_path(layout, trials)
    with open(path, 'w') as f:
        json.dump(dict(orbit_layout=layout, ballistic=BALLISTIC, a_srp=A_SRP, rho=RHO_500KM,
                       force_magnitudes=force_magnitudes(), runs=out), f, indent=1)
    print('wrote', path)
