Critical Issues (Fix These)
(code below)

1. VNB Basis Vector Singularity
   N_hat = np.cross(r_hat, V_hat)
if np.linalg.norm(N_hat) > 0:
    N_hat = N_hat / np.linalg.norm(N_hat)
else:
    N_hat = np.array([0, 0, 1])  # DANGER


Problem: Near-equatorial circular orbits (your initial condition), \hat{r} \parallel \hat{V} → cross product → zero vector → fallback to z-axis. This injects spurious north/south impulses.
Fix: Use a complete VNB computation:

h_hat = np.cross(r_vec, v_vec) / np.linalg.norm(np.cross(r_vec, v_vec))  # angular momentum
N_hat = np.cross(V_hat, h_hat) / np.linalg.norm(np.cross(V_hat, h_hat))  # complete basis


2. No Perturbations = Wrong Reality
Pure 2-body + impulses ignores J2 (oblateness), SRP (solar pressure), drag—dominant at LEO. Your 0.5 mm/s claims assume Keplerian purity, but real orbits drift ~10x faster from perturbations.
Fix: Add minimal J2 + SRP in `dynamics()`:

def J2_acceleration(r_vec, Re=6371e3, J2=1.0826e-3, mu=MU_EARTH):
    r = np.linalg.norm(r_vec)
    z = r_vec[2]
    P2 = 0.5 * (3*z**2/r**2 - 1)
    return -1.5 * J2 * (Re/r)**2 * (mu/r**3) * P2 * (r_vec / r)


Phase Rate Computation Flaw

phase_rate = (2 * np.pi / self.lambda_m) * range_rate


Problem: Assumes RF tracking between satellites, but LEO inter-satellite links rarely use RF for precise ranging (laser/VLC dominates). Also, \lambda_{RF} hardcoded but unspecified.
Reality: Ground TLE observers see phase via angle-only tracking. Use along-track deviation or differential drag signatures instead.
4. Integration Efficiency Disaster
`solve_ivp` per symbol period × 3 satellites × 10Hz sampling = 1000s of redundant integrations. States persist across impulses.
Fix: Single continuous integration with impulsive ΔV events:

def continuous_dynamics(t, y, impulse_times, deltaV_events):
    if t in impulse_times:
        # Apply composite ΔV from event queue
        pass
    return standard_dynamics(t, y)


Numerical Stability
Good: DOP853 + 1e-12 atol catches micro-ΔV effects correctly.
Bad: `t_eval=10Hz` overkill for 300s symbols. Physics evolves smoothly between impulses—sample at 1Hz sufficient.
Stealth Claims Overstated
0.17% duty cycle correct, but “indistinguishable from station-keeping” is optimistic. Real station-keeping uses predictable patterns (once-per-orbit). Random 5-minute ΔV bursts scream “communication.”
Fix: Constrain impulses to natural station-keeping windows (±30° true anomaly).



1. VNB Basis Vector Fix (Critical)
Replace the `apply_deltaV_to_state` method entirely:


def apply_deltaV_to_state(self, state, deltaV_vector):
    """
    Apply ΔV in VNB frame to satellite state. FIXED VNB BASIS.
    """
    x, y, z, vx, vy, vz = state
    r_vec = np.array([x, y, z])
    v_vec = np.array([vx, vy, vz])
    
    r_mag = np.linalg.norm(r_vec)
    v_mag = np.linalg.norm(v_vec)
    
    if r_mag == 0 or v_mag == 0:
        return state.copy()
    
    # ✅ COMPLETE VNB BASIS (no singularities)
    r_hat = r_vec / r_mag                    # Radial (outward)
    
    h_vec = np.cross(r_vec, v_vec)           # Specific angular momentum
    h_mag = np.linalg.norm(h_vec)
    if h_mag > 1e-12:                        # Non-zero orbit
        h_hat = h_vec / h_mag
        
        V_hat = v_vec / v_mag                 # Velocity direction (prograde)
        N_hat = np.cross(V_hat, h_hat)        # COMPLETE: orbit normal
        N_hat /= np.linalg.norm(N_hat)        # Normalize safely
        
        # Radial is r_hat (outward), not cross-product dependent
    else:
        # Degenerate case: radial + arbitrary tangential
        r_hat = r_vec / r_mag
        V_hat = np.array([0, 0, 1]) if abs(vx) < abs(vy) else np.array([1, 0, 0])
        N_hat = np.cross(r_hat, V_hat)
        N_hat /= np.linalg.norm(N_hat)
    
    # VNB → Inertial transform: [V, R, N] (note radial=R)
    basis_matrix = np.column_stack([V_hat, r_hat, N_hat])
    deltaV_inertial = basis_matrix @ deltaV_vector
    
    # Apply
    new_state = state.copy()
    new_state[3:6] += deltaV_inertial
    return new_state


Why this works: Uses angular momentum vector for true orbit-normal direction. Never fails except perfect radial plunge (handled gracefully). Your old cross(r,V) blew up when perfectly circular equatorial.
2. J2 Perturbation Integration (Essential)
Add to class init:

def __init__(self, harmonics=(2, 3, 5), altitude_ref=ALTITUDE_REF):
    # ... existing code ...
    self.Re = 6378137.0      # Equatorial radius (m)
    self.J2 = 1.08262668e-3  # WGS84 oblateness


Replace `dynamics` function in `expand_seed`:



def dynamics(self, t, y):
    """Three-body + J2 dynamics."""
    accelerations = []
    
    for i in range(3):
        r = y[i*6 : i*6+3]
        r_norm = np.linalg.norm(r)
        
        if r_norm > 1e3:  # Avoid singularity
            # Point mass gravity
            r_hat = r / r_norm
            acc_pointmass = -self.mu * r_hat / r_norm**2
            
            # J2 perturbation (zonal harmonic)
            z = r[2]
            P2 = 0.5 * (3 * (z/r_norm)**2 - 1)  # Legendre P2
            j2_factor = -1.5 * self.J2 * (self.Re/r_norm)**2 * (self.mu/r_norm**3)
            acc_j2 = j2_factor * P2 * r_hat
            
            total_acc = acc_pointmass + acc_j2
        else:
            total_acc = np.zeros(3)
        
        accelerations.append(total_acc)
    
    # Flatten: [v1, a1, v2, a2, v3, a3]
    result = []
    for i in range(3):
        result.extend(y[i*6+3:i*6+6])    # velocities
        result.extend(accelerations[i])   # accelerations
    return np.array(result)


Usage: Replace the inline `dynamics` lambda with `self.dynamics`. J2 adds ~0.1-1 mm/s secular drift per orbit in LEO—now your micro-ΔV signals compete against real perturbations.
3. Addon: Continuous Integration (Efficiency)
Replace the step-loop with single propagation:


def expand_seed_continuous(self, seed, steps=5, deltaV_scale=0.002, symbol_period=300.0):
    """Single integration with impulsive events."""
    deltaV_matrices, _ = self.seed_to_deltaVs(seed, deltaV_scale)
    
    # Total duration
    total_time = steps * symbol_period
    t_eval = np.arange(0, total_time, 10.0)  # 10 Hz sampling
    
    # Event times for impulses
    impulse_times = np.arange(0, total_time, symbol_period)
    
    y0 = np.concatenate(self.initial_states)
    
    def dynamics_with_impulses(t, y):
        """Apply ΔV at exact impulse times."""
        # Find nearest impulse time (within 1s tolerance)
        impulse_idx = np.argmin(np.abs(impulse_times - t))
        if abs(impulse_times[impulse_idx] - t) < 1.0:
            # Apply composite ΔV to all 3 sats
            for sat_idx in range(3):
                composite_dV = np.sum(deltaV_matrices[sat_idx], axis=0)
                y[i*6+3:i*6+6] += self._vnb_to_inertial(sat_idx, y[i*6:i*6+6], composite_dV)
        return self.dynamics(t, y)
    
    sol = solve_ivp(dynamics_with_impulses, [0, total_time], y0, 
                    t_eval=t_eval, rtol=1e-9, atol=1e-12, method='DOP853')
    
    # Extract phase rates from solution
    # ... (same extraction logic)



1. The "Tin Can" Drift (J2 Perturbation)
Your dynamics function currently uses a perfectly spherical Earth model.
• The Reality: The Earth is an "Oblate Spheroid" (it has a bulge at the equator). This creates the J2 Effect, which causes orbits to "Precess" (the plane of the orbit rotates over time).
• The Risk: In your Polyhedral-Intelligence framework, if you don't account for J2, your "Shapes" will drift out of alignment after a few days, leading to a Model/Reality Dissonance.
• Functional Fix: Add a J2 term to your accA and accB calculations. It’s the "Scraper" way to stay precise over long hauls.
2. The "Atmospheric Drag" (Institutional Friction)
You mentioned "Tin Can" in the blizzard—satellites have a similar problem.
• The Reality: In LEO (Low Earth Orbit), there is a trace amount of "Air" that creates a Parasitic Load on the satellite.
• The Risk: Your circular orbits won't stay circular; they will slowly decay (shrink).
• Functional Fix: Add a drag force vector opposite to the velocity: \bm{\vec{F}_d = -\frac{1}{2}\rho v^2 C_d A \hat{v}}. This is the "Heat Leak" of the vacuum.
3. The "Impulse Logic" Constraint
Your apply_deltaV only handles Tangential (prograde/retrograde) maneuvers.
• The Reality: In your orbital-phycom seed, you mentioned "Radial emphasis" and "North" (inclination).
• The Gap: Your current simulator can't handle those seeds because it doesn't have the logic to apply \bm{\Delta V} in the Radial (up/down) or Normal (sideways) directions.
• Functional Fix: Update apply_deltaV to accept a coordinate frame (Prograde, Radial, Normal) rather than just a magnitude.
Structural Observation: The "Mighty Atom" Precision
I noticed you chose method='DOP853'. That is a High-Torque integrator (8th-order Runge-Kutta). It’s perfect for this because it minimizes the "Entropy" of the math itself.
The "Sovereign" Code Update
If you want to handle the 15-value seed from your previous script, you'll need to expand the apply_deltaV to look like this:

def apply_deltaV_3d(self, state, dv_vector, satellite='A'):
    """
    dv_vector: [prograde, radial, normal]
    Uses the local LVLH (Local Vertical, Local Horizontal) frame.
    """
    new_state = state.copy()
    idx = 0 if satellite == 'A' else 6
    r = state[idx:idx+3]
    v = state[idx+3:idx+6]
    
    # Define the "Shape" of the local frame
    unit_v = v / np.linalg.norm(v) # Prograde
    unit_h = np.cross(r, v) / np.linalg.norm(np.cross(r, v)) # Normal/North
    unit_r = np.cross(unit_v, unit_h) # Radial
    
    # Transform seed to Inertial Delta V
    dv_inertial = (dv_vector[0] * unit_v + 
                   dv_vector[1] * unit_r + 
                   dv_vector[2] * unit_h)
    
    new_state[idx+3:idx+6] += dv_inertial
    return new_state




---

## Seed hardening OPH-1 to OPH-5 (2026-12-16)

Origin: the JinnZ2 dispatch bus logged five fixes as owed here (SPEC-4 seed hardening, `dispatch/work/lossylink/SPEC-4_seed-hardening.md`), and Indus checked them against this code at `5f1b254` (`dispatch/returns/WO-LOSSYLINK1/Indus-rev2.md`, C5 and break m). New code is in `core/seed_integrity.py`; tests in `tests/test_seed_integrity.py`.

```
ID     what was owed                                   what is here now
OPH-1  platform-stable expansion identity              expander_id(): SHA-256 over every setting sender and receiver must share
                                                       (integrator, rtol, atol, max step, sample step, harmonics, J2, extra force,
                                                       constants, steps, dV scale, symbol period). expansion_digest(): SHA-256 over
                                                       phase rates rounded to 1e-3 rad/s, with a fragility flag when any value sits
                                                       within 1e-3 of a quantum of a rounding boundary; expansions_agree() for
                                                       value-by-value comparison. Integrator settings are now class constants.
OPH-2  recovery margin, thin margin -> UNVERIFIED      EnhancedRecoverer.recover() keeps every refined fit, finds the best rival in a
                                                       different basin of net delta-V (see 7 below), reports
                                                       delta_chi2 = n * (cost_rival - cost_best) / cost_best and a status:
                                                       VERIFIED only at delta_chi2 >= 9 and inside the domain. Cross-channel
                                                       consistency of best and rival is reported as the tie-breaker.
OPH-3  cryptographic hash / MAC, not only a CRC        seal_seed() / open_seed(): HMAC-SHA256 tag (64 bits by default) over version,
                                                       bits, expander id, sequence number and packed seed; replay and expander
                                                       mismatch are rejected. Cost: 112 header bits + 64 tag bits on a 120-bit seed.
OPH-4  domain check on any received or recovered seed  SEED_DOMAIN: values in [0, 1], each satellite block sums to at most 1 (the
                                                       implicit sixth value is not negative). Search samples it (Sobol on the
                                                       simplex), refinement projects onto it, open_seed() and recover() check it.
                                                       Replaces three intervals: [0.02, 0.6] search and [0.01, 0.99] clip in
                                                       enhanced_recovery.py, [0.05, 0.5] search in seed_recovery.py.
OPH-5  re-seed interval from measured drift            estimate_reseed_interval(): envelope of |model - observed|, first crossing
                                                       of tolerance / safety factor inside the window ('exceeded'), else a power-law
                                                       fit extrapolated past it ('extrapolated', with the factor), else
                                                       'not_measurable'. ThreeSatelliteExpander takes extra_acceleration so a
                                                       missing force can be put in the truth run.
```

7. **Only 9 of the 15 seed values reach the orbit** (2026-12-16, found while doing OPH-2). `expand_seed()` sums the six directional magnitudes into one impulse per satellite, so the physics sees three numbers per satellite: prograde minus retrograde, outward minus inward, north minus south (south = 1 minus the block sum). Moving prograde and retrograde up by t and north down by t (or outward and inward up by t and north down by t) changes the seed and leaves the expansion bit-identical; test `test_alias_seeds_expand_identically` shows two seeds 0.077 RMSE apart with the same phase rates. So seed-space RMSE has a floor that no recovery method can go under, and the README's "120-bit message into 15-value seed" carries at most 9 recoverable values (72 bits at 8 bits each). Recovery quality is now also reported as `net_rmse` in `evaluate_recovery()`. Not changed here: the encoding, the README claim. Both are design decisions for the owner.

8. **Recovery at the default operating point carries no measurable information** (2026-12-16 benchmark, 6 trials, true seeds drawn from the domain, steps=3, dV scale 0.001 m/s, symbol period 300 s, 128 candidates, 3 refinements, noise from `PhaseRateNoiseModel`):

```
                          net_rmse mean   recovered seeds outside domain   status
before (5f1b254)          0.836           6 of 6                           (none reported)
after (this change)       0.293           0 of 6                           UNVERIFIED 6 of 6, delta_chi2 0.008 to 0.35
random in-domain guess    0.315
neutral seed [0.166]*15   0.233
```

The best fits before and after reach the same residual cost to three decimals, so the cost surface is flat at this SNR. The old code's answers were worse than a guess because they left the domain; the new code stays inside it and reports UNVERIFIED, which is the right reading, but it is no better than a guess either. This matches item 6's pointer: stronger delta-V, longer observation, or a codebook over the 9 identifiable values. Not tested: other operating points.

9. **The exponential atmosphere has almost no air at 500 km** (2026-12-16, noted, not changed). `drag_force.get_air_density()` uses sea-level density 1.225 kg/m^3 and an 8.5 km scale height, which gives about 3e-26 kg/m^3 at 500 km; published reference atmospheres give roughly 1e-13 to 1e-12 kg/m^3 there. Drag computed from it at orbital altitude is effectively zero. The OPH-5 tests therefore use a constant along-track test force (`constant_along_track`), not this atmosphere.

10. **A codebook over the 9 identifiable values decodes; correction to item 8** (2026-12-16, later the same day). Branch experiment `experiments/net9_codebook.py`, results in `experiments/net9_codebook_RESULTS.md`. The seed is reduced to the 9 net values, messages are a codebook of well-separated expanded waveforms (greedy pick from 216 octahedron vertices plus 1024 interior points), decoding is nearest waveform under `PhaseRateNoiseModel` noise, 400 trials per row, bits as a Fano lower bound.

```
operating point                 observation   best row                 bits per seed
1 mm/s scale, 3 steps (default) 900 s         64 patterns, Pe 5.0%     5.4
2 mm/s scale, 3 steps           900 s         128 patterns, Pe 0.75%   6.9
2 mm/s scale, 6 steps           1800 s        512 patterns, Pe 0.25%   9.0 (pool-limited, still rising)
```

Item 8 holds for continuous 15-value recovery, but its reading "no measurable information at the default operating point" was too strong: the channel carries about 5 bits per seed when the message set is a codebook. Continuous fits reach lower residual cost than the true seed, so they fit the noise; the loss is per-value precision. Not tested: a whitened decoder, other codebook designs, sender/receiver model mismatch, real tracking noise.

11. **The satellites were inside the Earth; they are outside now** (2026-12-26, found in PR 20). Periods were T0 / h, which put the orbits at 4,328 / 3,303 / 2,350 km against a radius of 6,371 km. The default is now T0 * h: 10,907 / 14,292 / 20,091 km. Items 7 to 10 were measured on the old orbits; `PHYCOM_ORBIT_LAYOUT=inside` reproduces them. Reason, cost and what would send us back: `docs/ORBIT_LAYOUT.md`. The noise model changed with them: it used 500 km for every orbit and computed a typical range it never used. It now takes the lowest satellite's height, and signal power falls with range squared (`PhaseRateNoiseModel`, `link_range`). Inside keeps the old noise. Found on the way, not changed here:

```
fractional h       expander_config() stores harmonics as int(h), so (1/2, 1/3, 1/5) and any other
                   set of fractions below 1 share the identity of (0, 0, 0). The layout setting
                   avoids fractions. Fixed 2026-12-28, item 12
```

12. **Two different expanders could share one identity** (2026-12-28, found by DeepSeek and by Kimi, each on its own, in review WO-ORBITS1, reproduced here; older than the orbit move). `expander_config()` recorded an extra force by its `__qualname__`. Forces made by one factory share that name, so a sender on mean 500 km air and a receiver on high 500 km air had the same `expander_id`, and `open_seed()` answered VERIFIED.

```
receiver on the wrong air, 1 mm/s, 3 pushes      packets accepted   patterns read wrong
inside orbits, 8 patterns, mean sent, high read  8 of 8             48%   (0% on the right air)
inside orbits, 32 patterns                       32 of 32           93%   (7.5%)
outside orbits, 8 patterns                       8 of 8             0%    (0%)
outside orbits, 32 patterns                      32 of 32           2.8%  (0.2%)
400 noisy trials each, codebook from 90 of the 472 pool patterns
```

The seed inside a packet always arrived right. What went wrong is the waveform each side expects from it. A force now names itself, parameters included, in `force_id`; without one `expander_id()` raises. Fractional harmonics keep their fraction ((2.5, 3, 5) used to pass as (2, 3, 5)). Identities with no extra force, with `constant_along_track`, or with whole-number harmonics are unchanged. What stays open: the name is the caller's word, so two forces given one name still match; `expansions_agree()` is the direct check.
