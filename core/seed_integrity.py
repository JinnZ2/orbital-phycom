"""
Seed integrity for PHYCOM: domain, identity, authentication, drift.

These are the five fixes logged as owed in orbital-phycom by the JinnZ2
dispatch bus (SPEC-4 seed hardening, items OPH-1 to OPH-5). Each function
names the item it answers.

    OPH-1  expander_id() + expansion_digest(): a platform-stable identity for
           the expander and a quantized fingerprint of an expansion, with a
           fragility flag when a value sits near a rounding boundary.
    OPH-2  recovery margin: see EnhancedRecoverer.recover(); this module gives
           it net_components(), the part of a seed the physics can see.
    OPH-3  seal_seed() / open_seed(): HMAC-SHA256 over the seed and header,
           with a sequence number against replay. Not a CRC.
    OPH-4  SEED_DOMAIN, check_seed_domain(), project_to_domain(),
           sample_domain(): one domain, used by search, refinement and the
           receive path alike.
    OPH-5  estimate_reseed_interval(): re-seed time from measured drift
           between the shared model and an observation.

Standard library plus NumPy (and SciPy for the Sobol sampler). Key
management is out of scope: the caller holds the key.
"""

import hashlib
import hmac
import json
import struct

import numpy as np
from scipy.stats import qmc

from .physics_constants import (
    MU_EARTH, J2_EARTH, R_EARTH, R_EARTH_EQUATORIAL, LAMBDA_RF
)
from .orbit_layout import INSIDE


# ---------------------------------------------------------------------------
# OPH-4  Seed domain
# ---------------------------------------------------------------------------

SEED_LENGTH = 15
BLOCK_SIZE = 5          # values per satellite; the 6th (south) is implicit
N_SATELLITES = 3

# The one domain. Each value is a fraction of the per-satellite delta-V
# budget, so it lies in [0, 1]; the implicit sixth value is 1 - block sum,
# so each block sums to at most 1. A block summing above 1 gives the sixth
# direction a negative magnitude, which is the opposite direction under
# another name.
SEED_DOMAIN = {
    "value_min": 0.0,
    "value_max": 1.0,
    "block_sum_max": 1.0,
}

DOMAIN_TOLERANCE = 1e-9


def check_seed_domain(seed, tol=DOMAIN_TOLERANCE):
    """
    Check a seed against SEED_DOMAIN (OPH-4).

    Args:
        seed: Sequence of SEED_LENGTH floats.
        tol: Slack for floating-point round-off.

    Returns:
        ok: True when the seed is inside the domain.
        reasons: List of strings, empty when ok.
    """
    reasons = []
    x = np.asarray(seed, dtype=float).ravel()
    if x.size != SEED_LENGTH:
        return False, [f"length {x.size}, expected {SEED_LENGTH}"]
    if not np.all(np.isfinite(x)):
        return False, ["non-finite value"]
    lo, hi = SEED_DOMAIN["value_min"], SEED_DOMAIN["value_max"]
    bad = np.where((x < lo - tol) | (x > hi + tol))[0]
    if bad.size:
        reasons.append(f"value outside [{lo}, {hi}] at index {bad.tolist()}")
    sums = x.reshape(N_SATELLITES, BLOCK_SIZE).sum(axis=1)
    over = np.where(sums > SEED_DOMAIN["block_sum_max"] + tol)[0]
    if over.size:
        reasons.append(
            f"block sum above {SEED_DOMAIN['block_sum_max']} for satellite "
            f"{over.tolist()} (sums {np.round(sums[over], 6).tolist()})"
        )
    return not reasons, reasons


def project_to_domain(seed):
    """
    Map any 15-vector onto SEED_DOMAIN (OPH-4).

    Clips each value to [value_min, value_max], then scales down any block
    whose sum exceeds block_sum_max. Used inside the optimizer so that every
    seed the forward model sees is one the domain allows.

    Args:
        seed: Sequence of SEED_LENGTH floats.

    Returns:
        NumPy array of SEED_LENGTH floats inside the domain.
    """
    x = np.clip(np.asarray(seed, dtype=float).ravel(),
                SEED_DOMAIN["value_min"], SEED_DOMAIN["value_max"])
    blocks = x.reshape(N_SATELLITES, BLOCK_SIZE).copy()
    sums = blocks.sum(axis=1)
    cap = SEED_DOMAIN["block_sum_max"]
    for i in range(N_SATELLITES):
        if sums[i] > cap:
            blocks[i] *= cap / sums[i]
    return blocks.ravel()


def sample_domain(n, rng=None):
    """
    Quasi-random seeds spread evenly over SEED_DOMAIN (OPH-4).

    Each satellite block is drawn uniformly from the 6-direction simplex
    (Dirichlet(1,...,1)) using a scrambled Sobol sequence, so candidates
    cover exactly the domain that check_seed_domain() accepts.

    Args:
        n: Number of seeds.
        rng: NumPy Generator used to scramble the sequence.

    Returns:
        Array (n, SEED_LENGTH).
    """
    seed_int = int(rng.integers(0, 2**31)) if rng is not None else 0
    dims = N_SATELLITES * (BLOCK_SIZE + 1)
    sampler = qmc.Sobol(d=dims, scramble=True, seed=seed_int)
    m = int(np.ceil(np.log2(max(n, 2))))
    u = sampler.random_base2(m)[:n]
    u = np.clip(u, 1e-12, 1.0 - 1e-12)
    e = -np.log1p(-u).reshape(n, N_SATELLITES, BLOCK_SIZE + 1)
    simplex = e / e.sum(axis=2, keepdims=True)
    return simplex[:, :, :BLOCK_SIZE].reshape(n, SEED_LENGTH)


# ---------------------------------------------------------------------------
# What the physics can see (used by OPH-2)
# ---------------------------------------------------------------------------

def net_components(seed):
    """
    Net delta-V fractions per satellite: the part of a seed the orbit sees.

    The expander sums the six directional magnitudes into one impulse per
    satellite, so only three numbers per satellite reach the physics:
        along-track  = prograde - retrograde
        radial       = outward - inward
        cross-track  = north - south,  south = 1 - block sum
    Two seeds with the same net components expand to the same phase rates.
    Each block of five values therefore has a two-dimensional set of seeds
    that cannot be told apart by observation (9 recoverable numbers, not 15).

    Args:
        seed: Sequence of SEED_LENGTH floats.

    Returns:
        Array of 9 floats (3 per satellite), in units of deltaV_scale.
    """
    s = np.asarray(seed, dtype=float).reshape(N_SATELLITES, BLOCK_SIZE)
    south = 1.0 - s.sum(axis=1)
    return np.stack(
        [s[:, 0] - s[:, 1], s[:, 2] - s[:, 3], s[:, 4] - south], axis=1
    ).ravel()


# ---------------------------------------------------------------------------
# OPH-1  Expander identity and expansion fingerprint
# ---------------------------------------------------------------------------

def force_name(extra):
    """
    The name an extra force goes by in the expander identity (OPH-1).

    The identity cannot see inside a force. Two functions made by one factory
    share a __qualname__ whatever numbers they were made with, and a repr can
    carry a memory address, so neither tells forces apart. A force therefore
    names itself in an attribute, parameters included:

        force.force_id = f"drag(rho={rho!r})"

    The name is the caller's word. Two different forces given one name still
    share an identity; expansions_agree() on both ends is the direct check.

    Returns:
        None for no force, else the force_id string.

    Raises:
        ValueError when a force carries no force_id.
    """
    if extra is None:
        return None
    name = getattr(extra, "force_id", None)
    if not isinstance(name, str) or not name.strip():
        raise ValueError(
            "extra_acceleration has no force_id, so this expander has no safe "
            "identity: set force.force_id to a string naming the force and "
            "every parameter in it, e.g. 'drag(rho=5.2e-13)'"
        )
    return name


DEFAULT_QUANTUM = 1e-3      # rad/s; see expansion_digest()
FRAGILE_FRACTION = 1e-3     # of a quantum; see expansion_digest()


def expander_config(expander, steps, deltaV_scale, symbol_period):
    """
    Everything sender and receiver must share besides the seed (OPH-1).

    Args:
        expander: ThreeSatelliteExpander instance.
        steps, deltaV_scale, symbol_period: expand_seed() arguments.

    Returns:
        Dict of plain values, stable under JSON with sorted keys.

    An extra force without a force_id raises ValueError; see force_name().

    The orbit layout is listed only when it is not 'inside'. Every identity
    made before core/orbit_layout.py existed was made on the inside orbits
    without naming them, so leaving the key out there keeps those identities
    valid and still gives the outside orbits a different one.
    """
    extra = getattr(expander, "extra_acceleration", None)
    layout = getattr(expander, "orbit_layout", INSIDE)
    config = {
        "expander": getattr(expander, "EXPANDER_NAME", type(expander).__name__),
        "expander_version": getattr(expander, "EXPANDER_VERSION", 0),
        "integrator": getattr(expander, "INTEGRATOR", "unknown"),
        "rtol": repr(float(getattr(expander, "RTOL", float("nan")))),
        "atol": repr(float(getattr(expander, "ATOL", float("nan")))),
        "max_step_s": repr(float(getattr(expander, "MAX_STEP", float("nan")))),
        "sample_dt_s": repr(float(getattr(expander, "SAMPLE_DT", float("nan")))),
        "harmonics": [int(h) if float(h).is_integer() else repr(float(h))
                      for h in expander.harmonics],
        "altitude_ref_m": repr(float(getattr(expander, "altitude_ref", float("nan")))),
        "include_j2": bool(expander.include_j2),
        "extra_acceleration": force_name(extra),
        "mu": repr(float(MU_EARTH)),
        "j2": repr(float(J2_EARTH)),
        "r_earth": repr(float(R_EARTH)),
        "r_earth_equatorial": repr(float(R_EARTH_EQUATORIAL)),
        "lambda_rf": repr(float(LAMBDA_RF)),
        "steps": int(steps),
        "deltaV_scale": repr(float(deltaV_scale)),
        "symbol_period_s": repr(float(symbol_period)),
    }
    if layout != INSIDE:
        config["orbit_layout"] = layout
    return config


def expander_id(expander, steps, deltaV_scale, symbol_period, length=16):
    """
    Short hex identity of the expander configuration (OPH-1).

    A mismatch between sender and receiver ids is a hard error: the same
    seed would expand differently.

    Returns:
        Hex string, `length` characters of SHA-256 over the sorted JSON of
        expander_config().
    """
    cfg = expander_config(expander, steps, deltaV_scale, symbol_period)
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:length]


def expansion_digest(phase_rates, quantum=DEFAULT_QUANTUM,
                     fragile_fraction=FRAGILE_FRACTION):
    """
    Quantized fingerprint of an expansion (OPH-1).

    Raw floats differ across platforms and library versions in the last
    digits, so the digest is taken over round(value / quantum). Rounding
    cannot remove every difference: a value lying almost exactly between
    two levels can round differently on another machine. The digest
    therefore reports its own fragility: the smallest distance of any value
    from a rounding boundary, in quanta. Below `fragile_fraction` the
    digest is marked fragile and the two ends should compare the arrays
    with expansions_agree() instead of trusting digest equality.

    The default quantum, 1e-3 rad/s, was chosen against measurements on
    this code: same-integrator differences under tolerance changes were
    ~3e-9 rad/s; switching DOP853 to RK45 changed values by ~1.2e-3 rad/s
    (a different expander, caught by expander_id); the delta-V deviation
    signal peaks near 0.37 rad/s and per-sample noise sigma is ~0.51 rad/s.

    Args:
        phase_rates: Array (N, 3) from expand_seed().
        quantum: Rounding step in rad/s.
        fragile_fraction: Boundary distance, in quanta, below which the
            digest is marked fragile.

    Returns:
        Dict with 'digest' (hex SHA-256), 'quantum', 'n_values',
        'boundary_margin' (quanta) and 'fragile' (bool).
    """
    x = np.asarray(phase_rates, dtype=float).ravel()
    scaled = x / quantum
    levels = np.round(scaled).astype(np.int64)
    frac = np.abs(scaled - np.floor(scaled) - 0.5)   # 0 = on a boundary
    margin = float(frac.min()) if frac.size else 0.5
    payload = struct.pack("<d", quantum) + levels.astype("<i8").tobytes()
    return {
        "digest": hashlib.sha256(payload).hexdigest(),
        "quantum": quantum,
        "n_values": int(x.size),
        "boundary_margin": margin,
        "fragile": margin < fragile_fraction,
    }


def expansions_agree(a, b, tol=DEFAULT_QUANTUM / 2):
    """
    Compare two expansions value by value (OPH-1).

    Use when a digest is fragile, or when both arrays are at hand.

    Returns:
        agree: True when shapes match and every |a - b| <= tol.
        max_abs_diff: Largest difference found (inf on shape mismatch).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return False, float("inf")
    d = float(np.max(np.abs(a - b))) if a.size else 0.0
    return d <= tol, d


# ---------------------------------------------------------------------------
# OPH-3  Authenticated seed packet
# ---------------------------------------------------------------------------

PACKET_VERSION = 1
DEFAULT_BITS_PER_VALUE = 8      # README: 120-bit message in a 15-value seed
DEFAULT_TAG_BYTES = 8           # 64-bit tag; see seal_seed()
MIN_TAG_BYTES = 4


def quantize_seed(seed, bits=DEFAULT_BITS_PER_VALUE):
    """
    Seed values in [0, 1] to integers 0 .. 2**bits - 1, inside the domain.

    Plain rounding can push a block over the domain: 0.1 * 255 = 25.5
    rounds to 26 three times in [0.1, 0.1, 0.5, 0.1, 0.2], giving a code
    sum of 257 > 255. Where a block's codes sum above the level count, the
    codes rounded up the most are stepped down one at a time until the
    block fits. The dequantized seed always passes check_seed_domain().
    """
    levels = (1 << bits) - 1
    x = np.clip(np.asarray(seed, dtype=float).ravel(), 0.0, 1.0) * levels
    codes = np.round(x).astype(np.int64)
    blocks = codes.reshape(N_SATELLITES, BLOCK_SIZE)
    excess = x.reshape(N_SATELLITES, BLOCK_SIZE)
    for i in range(N_SATELLITES):
        while blocks[i].sum() > levels:
            j = int(np.argmax(blocks[i] - excess[i]))
            blocks[i, j] -= 1
    return [int(v) for v in blocks.ravel()]


def dequantize_seed(codes, bits=DEFAULT_BITS_PER_VALUE):
    """
    Integers back to seed values.

    Sender and receiver must both expand the dequantized seed; expanding
    the unquantized original on one end only is a mismatch.
    """
    levels = (1 << bits) - 1
    return [c / levels for c in codes]


def _pack_codes(codes, bits):
    acc, nbits, out = 0, 0, bytearray()
    for c in codes:
        acc = (acc << bits) | (c & ((1 << bits) - 1))
        nbits += bits
        while nbits >= 8:
            nbits -= 8
            out.append((acc >> nbits) & 0xFF)
    if nbits:
        out.append((acc << (8 - nbits)) & 0xFF)
    return bytes(out)


def _unpack_codes(data, bits, count):
    acc, nbits, codes = 0, 0, []
    for byte in data:
        acc = (acc << 8) | byte
        nbits += 8
        while nbits >= bits and len(codes) < count:
            nbits -= bits
            codes.append((acc >> nbits) & ((1 << bits) - 1))
    return codes


def seal_seed(seed, key, expander_id_hex, seq,
              bits=DEFAULT_BITS_PER_VALUE, tag_bytes=DEFAULT_TAG_BYTES):
    """
    Build an authenticated seed packet (OPH-3).

    Layout: version (1 byte) | bits (1) | expander id (8) | seq (4, big
    endian) | packed seed codes | HMAC-SHA256 tag truncated to tag_bytes.
    The tag covers every byte before it.

    A CRC finds accidental bit errors only; anyone can recompute it for a
    forged seed. The HMAC needs the shared key. Cost against the README's
    144-bit daily budget: 8 + 8 + 64 + 32 bits of header plus a 64-bit tag
    is 176 bits on top of the 120-bit seed. A shorter tag is allowed down to
    MIN_TAG_BYTES, with forgery chance 2**-(8 * tag_bytes) per attempt; the
    caller chooses the trade.

    Args:
        seed: 15 values in the seed domain.
        key: Shared secret (bytes).
        expander_id_hex: expander_id() of the configuration used.
        seq: Packet counter (0 .. 2**32 - 1), increasing per seed.
        bits: Bits per seed value.
        tag_bytes: Tag length in bytes.

    Returns:
        Packet bytes.
    """
    ok, reasons = check_seed_domain(seed)
    if not ok:
        raise ValueError("seed outside domain: " + "; ".join(reasons))
    if not MIN_TAG_BYTES <= tag_bytes <= 32:
        raise ValueError(f"tag_bytes must be {MIN_TAG_BYTES}..32")
    eid = bytes.fromhex(expander_id_hex)[:8].ljust(8, b"\0")
    header = struct.pack(">BB8sI", PACKET_VERSION, bits, eid, seq & 0xFFFFFFFF)
    body = header + _pack_codes(quantize_seed(seed, bits), bits)
    tag = hmac.new(key, body, hashlib.sha256).digest()[:tag_bytes]
    return body + tag


def open_seed(packet, key, expected_expander_id_hex, last_seq=None,
              tag_bytes=DEFAULT_TAG_BYTES):
    """
    Verify and decode a seed packet (OPH-3, with the OPH-4 domain check).

    Checks, in order: length, tag (constant-time), version, expander id,
    replay (seq must exceed last_seq), seed domain.

    Returns:
        Dict with 'state' ('VERIFIED' or 'REJECTED'), 'reason' (None or one
        of 'length', 'mac', 'version', 'expander_mismatch', 'replay',
        'domain'), and on success 'seed', 'codes', 'seq', 'bits'.
    """
    def reject(reason, **extra):
        out = {"state": "REJECTED", "reason": reason}
        out.update(extra)
        return out

    hdr_len = struct.calcsize(">BB8sI")
    if len(packet) < hdr_len + tag_bytes + 1:
        return reject("length")
    body, tag = packet[:-tag_bytes], packet[-tag_bytes:]
    want = hmac.new(key, body, hashlib.sha256).digest()[:tag_bytes]
    if not hmac.compare_digest(tag, want):
        return reject("mac")
    version, bits, eid, seq = struct.unpack(">BB8sI", body[:hdr_len])
    if version != PACKET_VERSION or not 1 <= bits <= 32:
        return reject("version")
    expected = bytes.fromhex(expected_expander_id_hex)[:8].ljust(8, b"\0")
    if not hmac.compare_digest(eid, expected):
        return reject("expander_mismatch")
    if last_seq is not None and seq <= last_seq:
        return reject("replay", seq=seq)
    codes = _unpack_codes(body[hdr_len:], bits, SEED_LENGTH)
    if len(codes) != SEED_LENGTH:
        return reject("length")
    seed = dequantize_seed(codes, bits)
    ok, reasons = check_seed_domain(seed)
    if not ok:
        return reject("domain", detail=reasons, seq=seq)
    return {"state": "VERIFIED", "reason": None, "seed": seed,
            "codes": codes, "seq": seq, "bits": bits}


# ---------------------------------------------------------------------------
# OPH-5  Re-seed interval from measured drift
# ---------------------------------------------------------------------------

def estimate_reseed_interval(times, predicted, observed, tolerance,
                             safety_factor=2.0, noise_floor=1e-6):
    """
    When to send a fresh seed, from measured drift (OPH-5).

    Drift is the growing gap between what the shared model predicts and
    what is observed (or what a fuller model gives). Its envelope, the
    running maximum of |predicted - observed| over channels, is compared
    with the target tolerance / safety_factor.

    - If the envelope reaches the target inside the window, the interval is
      the first time it does ('exceeded').
    - Otherwise the envelope is fitted as e(t) = c * t**p by least squares
      in log-log space over the points above `noise_floor`, and the
      interval is where the fit reaches the target ('extrapolated'; the
      ratio interval / window says how far beyond the data it reaches).
    - Fewer than three points above the floor, or a fit that does not grow:
      'not_measurable', interval None. No interval is invented.

    The default floor, 1e-6 in the data's units, sits well above the
    ~3e-9 rad/s differences that integrator tolerance changes produce in
    this code, so round-off is not fitted as drift.

    Args:
        times: Sample times (s), increasing.
        predicted: Model output, shape (N,) or (N, k).
        observed: Observation, same shape.
        tolerance: Largest acceptable gap, in the units of the data.
        safety_factor: Divisor applied to the tolerance (>= 1).
        noise_floor: Gap below which a point is not used in the fit.

    Returns:
        Dict: 'interval_s' (float or None), 'status' ('exceeded',
        'extrapolated', 'not_measurable'), 'exponent', 'coefficient',
        'max_gap', 'window_s', 'extrapolation_factor', 'n_fit'.
    """
    t = np.asarray(times, dtype=float).ravel()
    p = np.asarray(predicted, dtype=float)
    o = np.asarray(observed, dtype=float)
    gap = np.abs(p - o)
    if gap.ndim > 1:
        gap = gap.max(axis=1)
    env = np.maximum.accumulate(gap)
    t0 = t - t[0]
    target = tolerance / max(safety_factor, 1.0)
    window = float(t0[-1]) if t0.size else 0.0
    result = {"interval_s": None, "status": "not_measurable",
              "exponent": None, "coefficient": None,
              "max_gap": float(env[-1]) if env.size else 0.0,
              "window_s": window, "extrapolation_factor": None, "n_fit": 0}

    crossed = np.where(env >= target)[0]
    if crossed.size:
        result["interval_s"] = float(t0[crossed[0]])
        result["status"] = "exceeded"
        return result

    use = (env > noise_floor) & (t0 > 0)
    if use.sum() < 3:
        return result
    lt, le = np.log(t0[use]), np.log(env[use])
    A = np.vstack([lt, np.ones_like(lt)]).T
    (exponent, log_c), *_ = np.linalg.lstsq(A, le, rcond=None)
    result["exponent"] = float(exponent)
    result["coefficient"] = float(np.exp(log_c))
    result["n_fit"] = int(use.sum())
    if exponent <= 0:
        return result
    interval = float((target / np.exp(log_c)) ** (1.0 / exponent))
    result["interval_s"] = interval
    result["status"] = "extrapolated"
    result["extrapolation_factor"] = interval / window if window > 0 else None
    return result


def constant_along_track(acceleration):
    """
    A drag-like test force for drift measurement: constant magnitude,
    opposite the velocity. For use as ThreeSatelliteExpander's
    extra_acceleration. Not an atmosphere model.
    """
    def along_track(r_vec, v_vec):
        v = np.linalg.norm(v_vec)
        return np.zeros(3) if v == 0 else -acceleration * v_vec / v
    along_track.force_id = f"constant_along_track({acceleration!r})"
    return along_track
