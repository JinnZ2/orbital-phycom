# 9-value codebook with SRP and drag (P5 forces): results (2026-12-26)

## Correction, 2026-12-26: the first run tested drag about 10,000 times too weak

`make_forces()` used `|v|` where drag needs `|v|**2` (commit 0b007c8; found by
Claude in review of PR #20). It now matches `core/drag_force.py` at the same
density (`tests/test_net9_codebook_forces.py`). The results table and the
"common-mode" section further down are kept as first written and are
SUPERSEDED for every scenario with forces (S1 to S3). The first JSON is in git
history at 0b007c8; `net9_codebook_forces_results.json` now holds the rerun.

## Note, 2026-12-30: force conventions stated

`SUN_DIR = [1, 0, 0]` is the direction sunlight travels, away from the Sun
(+x anti-sun), so the SRP acceleration is `+A_SRP * SUN_DIR`; the earlier
"fixed sun-line [1, 0, 0]" wording did not say which way. A sign test now
checks the +x push. Drag uses the inertial satellite velocity `v` and leaves
out the air turning with the Earth: the co-rotating wind `omega_E x r` is
about 0.5 km/s at the equator, a few percent of orbital speed. No rerun and no
change to the numbers; `make_forces()` is unchanged.

Label correction, 2026-12-30: `0.5 km/s` is the air's speed at 500 km altitude
over the equator. At the three radii this script runs, `omega_E x r` is 0.17,
0.24 and 0.32 km/s. "A few percent" of orbital speed still holds. No rerun.

Rerun, 400 trials, best row per scenario, bits per seed. "Claude" is the
reviewer's separately reported rerun.

```
operating point  scenario                  best row          this run   Claude
1 mm/s           S0 no forces              M=64,  Pe 3.75%   5.55       -
1 mm/s           S1 shared forces          M=64,  Pe 4.0%    5.52       5.49
1 mm/s           S2 decoder omits forces   M=16,  Pe 5.0%    3.52       3.52
1 mm/s           S3 low vs mean density    M=16,  Pe 2.25%   3.76       3.76
1 mm/s           S3 high vs mean density   M=2,   Pe 0%      1.00       1.00
2 mm/s           S0 no forces              M=128, Pe 1.0%    6.85       -
2 mm/s           S1 shared forces          M=128, Pe 1.0%    6.85       6.88
2 mm/s           S2 decoder omits forces   M=64,  Pe 0%      6.00       5.89
2 mm/s           S3 low vs mean density    M=128, Pe 9.0%    5.93       6.12
2 mm/s           S3 high vs mean density   M=4,   Pe 0%      2.00       2.00
```

Note 2026-12-27: the Claude column is corrected, on figures supplied by the
owner. Claude's first rerun skipped codebook sizes 4 and 16. The column first
read 5.41 / 3.18 / 3.45 / 1.00 at 1 mm/s and 6.88 / 5.77 / 6.28 / 1.15 at
2 mm/s (S1, S2, S3 low, S3 high). With all sizes (400 trials, pool 256) the two
reruns differ by at most 0.19 bit (S3 low at 2 mm/s). The new figures are as
reported; they were not rerun here from Claude's script.

Corrected reading: with shared, exact forces the bit count is within 0.1 bit
of the no-force baseline. When the decoder omits the forces or mis-models the
density, bits are lost. Drag does not cancel.

Why (default operating point, M=64 codebook, sigma = 0.515 rad/s, mean norm
over the 472-entry pool; first written as 512, corrected 2026-12-27):

```
waveform mismatch against the mean-density model    in sigma
high density                                        15.5
low density                                         2.6
forces omitted                                      3.1
codeword-varying part of the high mismatch          1.4e-5
codebook minimum distance                           3.7
```

The mismatch is still almost the same for every codeword, so the first
explanation failed on two counts: the size was wrong by the missing factor of
|v|, and a common offset does not cancel in this decoder, which compares the
observed waveform with absolute predicted waveforms. A decoder that first
estimates and removes a common offset might recover the loss. UNTESTED.

The 120-bit claim stays contradicted: no scenario exceeds 6.9 bits per seed.

Note 2026-12-27: these numbers are for the legacy inside orbits. The script now
holds both the orbits and the noise model to that layout by default. A bare
400-trial rerun on the inside orbits rewrites `net9_codebook_forces_results.json`;
runs that are not 400 trials get a file name that includes the layout and
trial count. PHYCOM_ORBIT_LAYOUT=outside runs the outside orbits and writes
`net9_codebook_forces_results_outside.json`. No outside bit counts with forces
are reported yet.

Correction 2026-12-30: this note first said "a rerun after PR #21 (which makes
outside orbits the default) does not overwrite them" and "No outside results
with forces are reported yet". The first is false: the default inside layout
still writes the base file, so a bare inside rerun overwrote it at its own
trial count before the trial-count naming fix. The second was broader than what
is reported here, which is bit counts.

---

Original text follows.


Branch-only experiment for README Pathfinder P5 (the forces the shared model
leaves out). Script: `experiments/net9_codebook_forces.py`; raw numbers:
`net9_codebook_forces_results.json`. Nothing in `core/` was changed; the script
reuses `experiments/net9_codebook.py` unchanged and passes the forces through
the expander's existing `extra_acceleration` hook.

## Setup

```
channel        as PR #19: 9-value net seed -> canonical 15-value seed ->
               ThreeSatelliteExpander (J2 on) -> phase-rate waveforms;
               codebook = greedy farthest-point over the pool (216 vertices +
               256 interior, same as PR #19); decode = nearest waveform;
               noise = PhaseRateNoiseModel; 400 trials per row;
               bits = Fano lower bound log2M - h(Pe) - Pe log2(M-1)

forces added   SRP: constant magnitude P_SOLAR * CR * A / m = 1.0944e-7 m/s^2
               (P_SOLAR = 4.56e-6 N/m^2 from core.physics_constants, CR = 1.2,
               A = 1.0 m^2, m = 50 kg), fixed sun-line [1, 0, 0], no Earth
               shadow, no attitude model.
               drag: -1/2 * rho * |v|**2 * (Cd*A/m) * v_hat with Cd = 2.2,
                     [corrected 2026-12-30: was |v|; code uses |v|**2]
               A = 1.0 m^2, m = 50 kg (Cd*A/m = 0.044 m^2/kg, the repo's own
               defaults), rho held constant per scenario:

density cases at 500 km (published, traced to the original tables)
  mean, moderate solar activity     5.2148e-13 kg/m^3
    U.S. Standard Atmosphere, 1976, main table, geometric altitude 500 km
    (geopotential 463.5 km, T = 999.236 K); table reproduction:
    https://www.pdas.com/bigtables.html ; the 1976 Standard is defined for
    mean annual mid-latitude conditions during moderate solar activity
    (AFRL Handbook of Geophysics and the Space Environment, 1985, ch. 14.1.1).
  low solar activity                 6.99e-14 kg/m^3
  high solar activity                3.23e-12 kg/m^3
    Jacchia 1971 reference atmosphere, exospheric temperature 700 K and
    1400 K respectively; AFRL Handbook of Geophysics and the Space
    Environment (1985), ed. Jursa, ch. 14 "Standard and Reference
    Atmospheres" (Champion, Cole, Kantor), Table 14-14; copy at
    https://www.ngdc.noaa.gov/stp/space-weather/online-publications/miscellaneous/afrl_publications/handbook_1985/Chptr14.pdf
    Exospheric temperature maps to solar activity through the global
    night-time minimum Tc = 379 + 3.24 F10.7 plus diurnal and geomagnetic
    terms (same chapter, Eq. 14.18 and 14.20); the mapping is approximate,
    so 700 K is read as near solar-minimum night and 1400 K as strong solar
    and geomagnetic activity, daytime. Neighbouring table rows: 500 km
    density runs 2.49e-14 (600 K) to 5.21e-12 (1600 K).

scenarios (per operating point)
  S0  truth: no forces; decoder: no forces            reproduces PR #19
  S1  truth: SRP + mean drag; decoder: same           forces shared, exact
  S2  truth: SRP + mean drag; decoder: no forces      forces omitted
  S3  truth: SRP + low/high drag; decoder: mean       density mis-modeled
```

Setup correction, 2026-12-30: the drag line first read
`drag: -1/2 * rho * |v| * (Cd*A/m) * v_hat`. The code uses `|v|**2`; the
2026-12-26 correction at the top records the same error.

## Results (best row per scenario, 400 trials each) [SUPERSEDED, see correction above]

```
operating point                    scenario                    best row        bits per seed
default (1 mm/s, 3 steps, 900 s)   S0 no forces               M=64, Pe 3.7%   5.55
                                   S1 shared forces           M=64, Pe 4.5%   5.47
                                   S2 decoder omits forces    M=64, Pe 3.5%   5.57
                                   S3 low vs mean density     M=64, Pe 4.5%   5.47
                                   S3 high vs mean density    M=64, Pe 4.5%   5.47
2 mm/s (3 steps, 900 s)            S0 no forces               M=128, Pe 1.0%  6.85
                                   S1 shared forces           M=128, Pe 0.75% 6.88
                                   S2 decoder omits forces    M=128, Pe 0.75% 6.88
                                   S3 low vs mean density     M=128, Pe 0.75% 6.88
                                   S3 high vs mean density    M=128, Pe 0.75% 6.88
```

PR #19 measured 5.4 bits (default) and 6.9 bits (2 mm/s) without these
forces; the S0 rows here land within Monte Carlo variation of those numbers
(different trial stream). Every forces scenario is within 0.1 bit of its
baseline. Full rows in the JSON.

## Why the forces barely move the number [SUPERSEDED, see correction above]

Drag and SRP displace every codeword's waveform almost identically. Measured
on the pool (default operating point, phase-rate units, sigma = 0.515 rad/s
from PhaseRateNoiseModel at 300 s integration):

```
quantity                                             value            in sigma
waveform mismatch, mean vs high density             6.77e-4 rad/s    0.0013
waveform mismatch, mean vs low density               1.13e-4 rad/s    0.0002
  codeword-varying part of the high mismatch         2.2e-8  rad/s    4e-8
codebook minimum distance at M=64 (dmin)             1.91 rad/s       3.7
```

The mismatch is over three orders of magnitude below the codebook minimum
distance, and its codeword-varying part is eight orders below it. Nearest-
codeword decoding is differential: a perturbation common to all codewords
cancels. So even the decoder that omits the forces entirely (S2), or models
the mean density when the truth is the high solar-activity case (S3), loses
at most ~0.1 bit per seed.

In delta-V-equivalent terms the forces are NOT small over one 900 s window
(per satellite, magnitude of the integrated acceleration):

```
force over 900 s                          sat h=2    h=3     h=5
SRP                                        0.098 mm/s (all)
drag, mean density (5.2148e-13 kg/m^3)     0.95      1.25    1.75 mm/s
drag, low  (6.99e-14)                     0.13      0.17    0.23 mm/s
drag, high (3.23e-12)                     5.9       7.7     10.8  mm/s
maneuver budget, default operating point   1 mm/s per satellite
```

Drag at the mean density removes about as much along-track velocity per
window as the whole default maneuver budget, and the high solar-activity
case removes 6-11x the budget. The channel survives because drag is common
to all codewords, not because it is small. This says nothing about longer
horizons: over many windows the drift accumulates and the shared model must
be re-synchronized (estimate_reseed_interval(), not tested here).

## What this means for the README's 120-bit claim [figures superseded, see correction above]

The 120-bit claim stays contradicted, now with the force side checked. With
SRP and drag present in the true dynamics at published 500 km densities,
the codebook channel still carries 5.5 bits per seed at the default point
and 6.9 at 2 mm/s, whether the decoder knows the forces, omits them, or
mis-models the density by a full low-to-high solar-activity swing. 120 bits
would need 2^120 distinguishable codewords; the measured count is 2^5.5 to
2^6.9. The authenticated packet's 296-bit framing (120 seed + 112 header +
64 tag) inherits the same gap.

## Scope and what it does not test

The expander's harmonic orbits are inside the Earth: semi-major axes
4328.5 km (h=2), 3303.2 km (h=3), 2349.8 km (h=5) against R_EARTH = 6371 km,
with orbital speeds 9.6-13.0 km/s and periods 19-47 min. No published
atmosphere exists at those radii, so the density was applied as a constant
per scenario, anchored to published 500 km table values, rather than as a
function of altitude. The test therefore measures the codebook channel's
sensitivity to a drag + SRP perturbation of published 500 km magnitude on
the expander's actual (unphysical) orbits, not to drag on a real 500 km
orbit; on a real 500 km orbit (7.6 km/s, 94 min period) drag per window
would be 1.5-3x smaller, which strengthens, not weakens, the common-mode
conclusion. The inside-Earth orbit issue itself is untested here and is
recorded as a dated note in README P5.

Scope note, 2026-12-30: "The expander's harmonic orbits are inside the Earth"
holds only for the legacy inside setting. Once PR #21 is in, outside orbits
are the default; inside orbits still apply only when the layout is named or
PHYCOM_ORBIT_LAYOUT=inside. The radius numbers above are the inside setting.

Not tested:
- estimate_reseed_interval() and long-horizon drift (P5's other half);
  multi-window accumulation, re-synchronization cost.
- An altitude-dependent density profile (Jacchia table as a function of
  altitude), diurnal bulge, latitudinal variation, geomagnetic storms,
  day-to-night swings.
- Differential drag between satellites (different Cd, A or m per
  satellite); attitude-dependent Cd/A; tumbling.
- SRP with Earth shadow (eclipse seasons), real sun-line geometry over the
  window, attitude and reflectivity variation.
- A decoder that estimates the forces from the data instead of knowing or
  omitting them; a decoder whitened for the coloured ionospheric noise.
- Angle-only or optical tracking noise (P6); longer observation windows;
  the 6-step operating point; the 9.0-bit pool-limited row.
- The 144 bits/day baseline and 6,944x compression claims (P8).
- Changes to core/ code: drag_force.py's exponential atmosphere and the
  unused P_SOLAR constant are untouched; the forces live in the experiment.

Written by Perplexity Computer (self-reported model: GLM 5.3), 2026-12-26.
Correction, rerun and superseded markers by Perplexity (self-reported model:
Claude Sonnet 5.6), 2026-12-26.
