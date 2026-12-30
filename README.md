> Read first: [READING_PROTOCOL.md](READING_PROTOCOL.md) (how to read this repo).
> Map, not prescription. Errors are data. Check it. Built for the need, revisable.

# Orbital PHYCOM: Physics-Based Communications via Orbital Deviation

Ultra-low-bandwidth, stealth orbital communications using geometric seed expansion and orbital mechanics as the decompression algorithm.

## Where this stands (checked 2026-12-16)

This is an idea under exploration, not a working system. The code runs and its tests pass; several claims further down this page are untested, and some are contradicted by the code itself. The [claim table](#claim-table) marks each one. Original wording is kept below; where it does not hold, it is marked, not deleted (errors are data).

What the code shows today (details in [core/Fixes.md](core/Fixes.md), items 7 to 9):

- ~~**A maneuver can be detected; the seed cannot yet be decoded.**~~ *Corrected later on 2026-12-16 by the codebook test:* **a seed can be decoded as a codebook pattern, not as 15 fine values.** The matched filter reaches about 12.5 dB SNR at the default settings. Continuous seed recovery at those settings does no better than a random guess (net RMSE 0.293 against 0.315 for a guess, 6 of 6 trials marked UNVERIFIED). A codebook of well-separated patterns over the 9 identifiable values decodes about 5.4 bits per seed at the same settings, 6.9 at 2 mm/s and 9.0 at 2 mm/s over 6 steps ([experiments/net9_codebook_RESULTS.md](experiments/net9_codebook_RESULTS.md)).
- **Only 9 of the 15 seed values reach the orbit.** The six thrust directions per satellite are summed into one impulse, so each satellite carries three numbers, not five. Different seeds can produce identical orbits.
- **Integrity and identity exist now.** Seeds have one checked domain, an HMAC-SHA256 tag and sequence number, an expander identity hash, a recovery margin with a VERIFIED/UNVERIFIED status, and a re-seed time from measured drift (`core/seed_integrity.py`, PR 16).

## Pathfinder

Open areas to explore and research. Each line says what is open, what is known, and a first experiment. Nothing here is settled; take any of it up.

```
P1  ENCODING OVER WHAT THE ORBIT CARRIES
    open:   how many bits one seed can really carry
    known:  9 identifiable values per seed (net along-track, radial, cross-track per satellite)
    measured (codebook over the 9, Fano lower bound): 5.4 bits per seed at default settings,
            6.9 at 2 mm/s, 9.0 at 2 mm/s over 6 steps (experiments/net9_codebook_RESULTS.md)
    try next: a decoder whitened for the coloured noise; codebook designs beyond greedy picking

P2  AN OPERATING POINT WHERE DECODING WORKS
    open:   which delta-V, symbol count and observation window let recovery beat a guess
    known:  default (1 mm/s scale, 3 symbols, 300 s) does not for continuous recovery; detection
            does; a codebook does (P1)
    try:    sweep with simulations/06_oph_recovery_benchmark.py; report net RMSE against the
            random-guess baseline and the VERIFIED rate, per point

P3  DETECT VERSUS DECODE
    open:   why 12.5 dB of detection SNR leaves the seed unrecoverable
    known:  the best and rival fits reach the same residual cost to three decimals
    answered in part: continuous fits reach lower cost than the true seed (they fit the noise);
            well-separated patterns stay decodable, so the loss is per-value precision, not the
            channel
    try:    information per symbol from the Fisher matrix of the 9 net values

P4  SAME SEED, SAME ORBIT, EVERYWHERE
    open:   agreement across hardware and libraries
    known:  pinned identity and expansion digest agree on Python 3.10 to 3.x in CI
    try:    run tests/test_seed_integrity.py on an ARM phone, another BLAS, a flight-like target

P5  FORCES THE MODEL LEAVES OUT
    open:   real drift and real re-seed intervals
    known:  the exponential atmosphere gives ~3e-26 kg/m^3 at 500 km (real air is ~1e-13 to
            1e-12); a solar radiation pressure constant is defined but no expander uses it
    try:    a measured atmosphere and SRP as extra_acceleration; estimate_reseed_interval()

    note 2026-12-26 (Perplexity Computer, GLM 5.3; draft PR, experiments branch only):
    the measured-atmosphere half is run. SRP and drag at published 500 km densities
    (U.S. Standard Atmosphere 1976 mean 5.2148e-13 kg/m^3; Jacchia 1971 exospheric
    700 K low 6.99e-14, 1400 K high 3.23e-12) were added as extra_acceleration and the
    PR #19 codebook test rerun: 5.5 bits per seed at the default point, 6.9 at 2 mm/s,
    whether the decoder knows the forces, omits them, or mis-models the density by the
    full low-to-high swing (experiments/net9_codebook_forces_RESULTS.md). Drag is not
    small in delta-V (about the whole 1 mm/s budget per 900 s window at the mean
    density, 6-11x at high solar activity) but acts common-mode across codewords, so
    nearest-codeword decoding cancels it. Not tested: re-seed intervals and
    multi-window drift; altitude-dependent density. New finding, untested: the
    harmonic orbits used by the expander lie inside the Earth (semi-major axes
    4328.5 / 3303.2 / 2349.8 km against R_EARTH 6371 km), so no published atmosphere
    applies at the integration radii; the test used constant published 500 km values.
    The "real air is ~1e-13 to 1e-12" line above is narrower than the published
    spread at 500 km (2.5e-14 at 600 K to 5.2e-12 at 1600 K exospheric temperature,
    same Jacchia table); kept as written, this note beside it.

    note 2026-12-30 (Perplexity, DeepSeek V4.1 Flash 1214 self-report):
    force conventions stated. SUN_DIR = [1,0,0] is the direction sunlight travels,
    away from the Sun (+x anti-sun), so the SRP push is +x; a sign test covers it.
    Drag uses the inertial velocity and leaves out the air turning with the Earth
    (co-rotating wind omega_E x r, about 0.5 km/s at the equator, a few percent of
    orbital speed). Numbers and code behavior are unchanged; no rerun.

    note 2026-12-30 (Perplexity, DeepSeek V4.1 Flash 1214 self-report), label correction:
    the 0.5 km/s in the note above is the air's speed at 500 km altitude over the
    equator. At the three radii this script runs, omega_E x r is 0.17, 0.24 and
    0.32 km/s. "A few percent" of orbital speed still holds.

    note 2026-12-30 (Perplexity, DeepSeek V4.1 Flash 1214 self-report), inside-Earth scope:
    the statement in the 2026-12-26 note that the expander's harmonic orbits lie
    inside the Earth holds only for the legacy inside setting. Once PR #21 is in,
    outside orbits are the default; inside orbits apply only when the layout is
    named or PHYCOM_ORBIT_LAYOUT=inside.

    correction 2026-12-26 (Perplexity, Claude Sonnet 5.6; error found by Claude):
    the note above is wrong for every case with forces. make_forces() used |v| instead
    of |v|^2, so drag was about 10,000x too weak. Rerun: 5.5 / 6.9 bits (default / 2 mm/s)
    only when the decoder knows the forces exactly; 3.5 / 6.0 when it omits them,
    3.8 / 5.9 at low-vs-mean density, 1.0 / 2.0 at high-vs-mean. Drag does not cancel:
    a shared offset stays in nearest-waveform decoding.

P6  WHAT IS ACTUALLY OBSERVED
    open:   the observable channel
    known:  phase rates assume RF links between satellites (CLAUDE.md known issue 3), while the
            stealth claims say no RF signature
    try:    repeat recovery with angle-only or optical tracking noise

P7  ONE-WAY LINKS
    open:   what a receiver with no uplink does with an UNVERIFIED seed
    known:  every failure path routes to UNVERIFIED plus a request back (Indus, break n)
    try:    a bounded, visibly flagged provisional state improved by more observation time

P8  THE COMPRESSION CLAIM
    open:   what a "full schedule" is and how many bits it takes
    known:  the 1,000,000 bits/day baseline and 6,944x have no source or code behind them;
            an authenticated packet is 296 bits (120 seed + 112 header + 64 tag)
    try:    define the schedule, count its bits, recompute the ratio

P9  ERROR CORRECTION FROM HARMONICS
    open:   whether 2:3:5 periods give any redundancy
    known:  no error-correction code exists in the repo
    try:    drop one channel and measure recovery with the other two
```

## Claim table

```
claim on this page                                   status            evidence (2026-12-16)
120-bit message into a 15-value seed                 CONTRADICTED      9 identifiable values; at 8 bits each, at most 72;
                                                                       measured 5.4 to 9.0 bits per seed by codebook
40-bit seed (elsewhere on this page)                 INCONSISTENT      the page gives both 120 and 40 bits
observations -> recovered seed ("reversible")        PARTLY            continuous recovery = guess at default settings
                                                     (corrected        (Fixes.md 8); a codebook pattern is recovered with
                                                     2026-12-16)       5% error at 64 patterns (Fixes.md 10)
144 bits/day, 6,944x compression                     UNTESTED          no source for the baseline; packet with MAC is 296 bits
physics (gravity, SRP, drag) as decompressor         PARTLY            gravity + J2 modeled; SRP unused; drag ~0 at orbit
                                                     (noted             SRP + drag run as extra_acceleration in an
                                                     2026-12-26)        experiments branch only: codebook bits unchanged
                                                                        to 0.1 bit (P5 note); core/ untouched
                                                     (correction        "unchanged" was a |v| for |v|^2 error; bits hold only if the
                                                     2026-12-26)        decoder knows the forces; see the P5 correction
min detectable dV 0.5 mm/s                           NOT REPRODUCED    code's own estimate: 1.18 mm/s for Pd > 0.9 at
                                                                       Pfa 1e-4 (core/detection.py quick test)
matched filter SNR 4x vs threshold detection         UNTESTED          no comparison in the code
survives solar storms (10x noise, 12% error)         UNTESTED          no storm test in the code
natural error correction / self-healing              NOT IMPLEMENTED   no error-correction code (P9)
three independent channels                           UNTESTED          channels AB, BC, AC share satellites
no RF signature / detectable only by partners        INCONSISTENT      the observable assumed is RF phase rate (P6)
raw 0.011 bps, effective 0.117 bps, 0.05 g/symbol    UNTESTED          not computed by any code found
theory validated / simulations complete              NOT SUPPORTED     see this table
simulations/07_complete_protocol_demo.py             FILE MISSING      simulations stop at 06
docs/PROTOCOL_SPEC.md                                FILE MISSING      docs/ holds QUICKSTART.md only
```

---

## Core Concept

**Problem**: Orbital communications need high bandwidth but have severe power/mass constraints.

**Solution**: Don't transmit the schedule — transmit the *seed* that generates the schedule.

### How It Works

1. **Encode** 120-bit message into 15-value seed *(claim table: at most 9 values are recoverable)*
2. **Transmit** seed via tiny orbital maneuvers (0.5-2.0 mm/s ΔV)
3. **Expand** seed using shared orbital physics (Kepler + perturbations)
4. **Extract** 24-hour schedule (communication windows, maneuvers, routing)

### Compression Ratio

- **Naive transmission**: ~1,000,000 bits/day for full schedule
- **PHYCOM**: 144 bits/day (seed + header + CRC)
- **Compression**: 6,944× via physics-based expansion *(claim table: untested)*

---

## Key Innovations

### 1. Geometric Seed Expansion

Based on fractal intelligence framework where:
- 40-bit seed → multi-scale orbital structure
- Physics (gravity, SRP, drag) acts as decompressor
- Reversible: observations → recovered seed

### 2. Prime Harmonic Network

Three satellites with periods in ratio 2:3:5 create:
- Three independent phase-rate channels
- Natural error correction via harmonic relationships
- Constellation-wide synchronization without messages

### 3. Matched Filter Detection

Detects ΔV impulses as small as 0.5 mm/s:
- Template from orbital physics
- SNR improvement: 4× vs. threshold detection
- Survives solar storms (10× noise)

---

## Performance

| Metric | Value |
|--------|-------|
| Raw channel capacity | 0.011 bps |
| Effective (post-expansion) | 0.117 bps |
| Minimum detectable ΔV | 0.5 mm/s |
| Propellant per symbol | 0.05 grams |
| Duty cycle | 0.17% (stealth) |
| Solar storm survival | Yes (12% error) |

---

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Run basic demo
python simulations/01_basic_orbital_sim.py

# Three-satellite network
python simulations/02_three_satellite_demo.py

# Complete protocol
python simulations/07_complete_protocol_demo.py


Use Cases
1. Constellation Control
Instead of commanding each satellite individually:
	•	Broadcast single seed to all satellites
	•	Each expands to personalized schedule
	•	Saves 99% of ground station bandwidth
2. Stealth Operations
	•	Ultra-low duty cycle (<0.2%)
	•	ΔV impulses look like station-keeping
	•	No conventional RF signature
	•	Detectable only by constellation partners
3. Deep Space Relays
	•	Low power budget
	•	Long signal delays make traditional protocols inefficient
	•	Physics expansion works anywhere
4. Resilient Networks
	•	Survives solar storms
	•	Self-healing (error correction in physics)
	•	No single point of failure
Technical Deep Dive
See <docs/PROTOCOL_SPEC.md> for complete specification.
Key sections:
	•	Orbital Mechanics
	•	Seed Expansion Theory
	•	Shannon Capacity Analysis
	•	Fractal Multi-Scale Encoding
Citation
If you use this work, please cite:


@software{orbital_phycom_2025,
  author = {JinnZ2},
  title = {Orbital PHYCOM: Physics-Based Communications via Orbital Deviation},
  year = {2025},
  url = {https://github.com/JinnZ2/orbital-phycom}
}


And reference the foundational geometric intelligence framework:
[github.com/JinnZ2/geometric-intelligence-core]
License
CC0 1.0 Universal - Use freely, modify freely, share freely.
License: CC0 1.0 Universal since 2026-12-16 (owner decision; this supersedes the held draft PR #8). Copies obtained earlier keep MIT; see LICENSE_HISTORY.md.
Contributing
Open issues for:
	•	Extended constellation sizes (5+)
	•	Non-Keplerian systems (Lagrange points, lunar orbits)
	•	Hardware implementations
	•	Protocol optimizations
Status
	•	~~✅ Theory validated~~ not supported as of 2026-12-16 (claim table)
	•	~~✅ Simulations complete~~ simulations run; continuous decoding does not work at default settings; codebook decoding does, about 5 bits per seed (Pathfinder P1, P2)
	•	✅ Protocol designed: seed packet with domain check, MAC and sequence number exists (core/seed_integrity.py)
	•	🚧 Hardware specs in progress
	•	🚧 Real-world testing pending


How it works depth:

Small ΔV impulse (0.5-2.0 mm/s)
↓
Changes orbital period slightly
↓
Alters phase rate between satellites
↓
Detectable by RF tracking
↓
Encodes information


Three satellites with prime harmonic periods (2:3:5) create three independent channels.

A 40-bit seed deterministically generates the orbital evolution → complete schedule.

---

## Performance

| Metric | Value |
|--------|-------|
| Raw capacity | 0.011 bps |
| Effective capacity | 0.117 bps (post-expansion) |
| Min detectable ΔV | 0.5 mm/s |
| Propellant/symbol | 0.05 grams |
| Duty cycle | 0.17% |
| Solar storm resilient | Yes (12% error @ 10× noise) |

---

## Quick Start

```bash
# Clone
git clone https://github.com/JinnZ2/orbital-phycom.git
cd orbital-phycom

# Install
pip install -r requirements.txt

# Run basic simulation (30 seconds)
python simulations/01_basic_orbital_sim.py

# Run three-satellite demo (2 minutes)
python simulations/02_three_satellite_demo.py


Output: Graphs showing orbital deviation encoding and decoding.
What Makes This Novel
1. Physics as Compression
	•	Don’t transmit data → transmit seed
	•	Orbital mechanics expands seed deterministically
	•	6,944× compression via shared physics
2. Fractal Multi-Scale Encoding
	•	Same seed encodes information at multiple timescales:
	•	Seconds: Phase rate jumps
	•	Hours: Orbital period changes
	•	Days: Constellation geometry evolution
	•	Based on geometric intelligence framework
3. Stealth by Design
	•	0.17% duty cycle
	•	ΔV impulses indistinguishable from station-keeping
	•	No conventional RF signature
	•	Detectable only by constellation partners with matching physics model
4. Extreme Sensitivity
	•	Matched filtering detects 0.5 mm/s ΔV impulses
	•	That’s 0.0000066% of orbital velocity
	•	Survives 10× noise increase (solar storms)

orbital-phycom/
├── core/              # Orbital mechanics + seed expansion engines
├── atmospheric/       # Atmospheric seed expansion & thermal dynamics
├── nutrient_cycling/  # Biogeochemical nutrient cycling & narrative detection
├── robotics/          # Hydrodynamic joint mechanics
├── simulations/       # Runnable demos
├── Thermopylae/       # Orbital thermal ecosystem architecture
├── fieldlink/         # Cross-repository connections
├── ai/                # AI agent entry point, navigation & training
├── tests/             # Pytest test suite
├── docs/              # Specifications + guides
└── .github/           # CI/CD workflows


Use Cases
Constellation Control
	•	Broadcast single seed to all satellites
	•	Each expands to personalized schedule
	•	Saves 99% ground station bandwidth
Stealth Operations
	•	Ultra-low observability
	•	Appears as natural orbital drift
	•	No RF emissions
Deep Space Relays
	•	Minimal power budget
	•	Tolerates long delays
	•	Self-synchronizing
Resilient Networks
	•	Survives solar storms
	•	Self-healing via physics constraints
	•	No single point of failure

Technical Details
See <docs/> for:
	•	Protocol specification
	•	Orbital mechanics primer
	•	Seed expansion theory
	•	Shannon capacity analysis
	•	Deployment guide

Related work:
	•	Geometric Intelligence Framework
	•	Resilience Hydrology

Warning: This is research code. Not flight-qualified. Use at your own risk.


<!-- independent-audit-project-v0.1 -->
## Independent audit project

Note 2026-12-01: This repository is linked to the [Independent Code Audit, Anchor Resilience and Historical Precedence Protocol v0.1](https://github.com/JinnZ2/JinnZ2/blob/main/AUDIT_PROTOCOL.md) — **PROPOSED**. See the [oldest-first progress list](https://github.com/JinnZ2/JinnZ2/blob/main/audit/REPOSITORY_STATUS.md) and [this repository’s current state](audit/PROJECT_STATUS.json). Publication is not audit completion or independent verification; original artifacts and registered baseline history remain intact.
<!-- /independent-audit-project-v0.1 -->
