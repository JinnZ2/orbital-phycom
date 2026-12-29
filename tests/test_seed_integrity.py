"""Tests for core.seed_integrity and the OPH-1..OPH-5 fixes.

Each test names the item it checks. Origin: the JinnZ2 dispatch bus,
SPEC-4 seed hardening, owed items OPH-1 to OPH-5, and Indus's check of
this code at 5f1b254 (break m: two domain intervals).
"""

import numpy as np
import pytest

from core.seed_expander import ThreeSatelliteExpander
from core.enhanced_recovery import EnhancedRecoverer
from core import seed_integrity as si

KNOWN = [0.6, 0.0, 0.2, 0.0, 0.2,
         0.2, 0.2, 0.2, 0.2, 0.2,
         0.1, 0.1, 0.5, 0.1, 0.2]
KW = dict(steps=2, deltaV_scale=0.001, symbol_period=100.0)
KEY = b"test-key-not-a-secret"


# --- OPH-4 domain -----------------------------------------------------------

class TestDomain:

    def test_known_seeds_inside(self):
        for seed in (KNOWN, [0.2] * 15, [0.166] * 15, [0.0] * 15):
            ok, reasons = si.check_seed_domain(seed)
            assert ok, reasons

    @pytest.mark.parametrize("seed,word", [
        ([0.2] * 14, "length"),
        ([0.2] * 14 + [float("nan")], "non-finite"),
        ([-0.1] + [0.2] * 14, "outside"),
        ([1.2] + [0.0] * 14, "outside"),
        ([0.3] * 5 + [0.2] * 10, "block sum"),
    ])
    def test_rejects(self, seed, word):
        ok, reasons = si.check_seed_domain(seed)
        assert not ok
        assert any(word in r for r in reasons)

    def test_projection_lands_inside(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            x = rng.uniform(-0.5, 1.5, 15)
            ok, reasons = si.check_seed_domain(si.project_to_domain(x))
            assert ok, reasons

    def test_projection_keeps_inside_seed(self):
        assert np.allclose(si.project_to_domain(KNOWN), KNOWN)

    def test_sampler_inside_and_spread(self):
        seeds = si.sample_domain(256, rng=np.random.default_rng(1))
        assert seeds.shape == (256, 15)
        for s in seeds:
            ok, reasons = si.check_seed_domain(s)
            assert ok, reasons
        sums = seeds.reshape(256, 3, 5).sum(axis=2)
        assert sums.min() < 0.6 and sums.max() > 0.95

    def test_search_candidates_use_the_one_domain(self):
        """Indus break m: search drew [0.02, 0.6], refine clipped [0.01, 0.99]."""
        rec = EnhancedRecoverer(**{k: v for k, v in
                                   dict(steps=2, delta_v_scale=0.001,
                                        symbol_period=100.0).items()})
        cands = rec._sobol_seeds(64, rng=np.random.default_rng(2))
        for c in cands:
            assert si.check_seed_domain(c)[0]


# --- what the physics can see (finding behind OPH-2) ------------------------

class TestIdentifiability:

    def test_alias_seeds_expand_identically(self):
        """Seeds with equal net components give the same phase rates."""
        a = [0.5, 0.0, 0.1, 0.0, 0.2] * 3
        t = 0.1
        b = [0.5 + t, 0.0 + t, 0.1, 0.0, 0.2 - t] * 3
        assert si.check_seed_domain(a)[0] and si.check_seed_domain(b)[0]
        assert np.allclose(si.net_components(a), si.net_components(b))
        exp = ThreeSatelliteExpander()
        _, pa, _ = exp.expand_seed(a, **KW)
        _, pb, _ = exp.expand_seed(b, **KW)
        assert np.max(np.abs(pa - pb)) < 1e-6
        assert np.sqrt(np.mean((np.array(a) - np.array(b)) ** 2)) > 0.05

    def test_net_components_count(self):
        assert si.net_components(KNOWN).shape == (9,)


# --- OPH-1 identity and fingerprint ------------------------------------------

class TestIdentity:

    def test_expander_id_stable(self):
        a = si.expander_id(ThreeSatelliteExpander(), **KW)
        b = si.expander_id(ThreeSatelliteExpander(), **KW)
        assert a == b and len(a) == 16

    def test_expander_id_golden(self):
        """Pinned value: CI runs this on several Python versions.

        Pinned on the inside orbits, where it was first recorded; the outside
        pin is in test_orbit_layout.py.
        """
        e = ThreeSatelliteExpander(orbit_layout="inside")
        assert si.expander_id(e, **KW) == GOLDEN_EXPANDER_ID

    @pytest.mark.parametrize("change", [
        lambda e: setattr(e, "RTOL", 1e-10),
        lambda e: setattr(e, "INTEGRATOR", "RK45"),
        lambda e: setattr(e, "include_j2", False),
        lambda e: setattr(e, "extra_acceleration", si.constant_along_track(1e-8)),
    ])
    def test_expander_id_changes(self, change):
        base = si.expander_id(ThreeSatelliteExpander(), **KW)
        e = ThreeSatelliteExpander()
        change(e)
        assert si.expander_id(e, **KW) != base

    def test_expander_id_changes_with_schedule(self):
        e = ThreeSatelliteExpander()
        assert si.expander_id(e, **KW) != si.expander_id(
            e, steps=3, deltaV_scale=0.001, symbol_period=100.0)

    @staticmethod
    def _drag(rho, named=True):
        """A force from a factory: one __qualname__, any density."""
        def extra(r_vec, v_vec):
            return -0.022 * rho * np.linalg.norm(v_vec) * v_vec
        if named:
            extra.force_id = f"drag(rho={rho!r})"
        return extra

    def test_same_factory_different_force_different_id(self):
        """Published 500 km densities, mean and high (DeepSeek, WO-ORBITS1 R6)."""
        mean, high = (ThreeSatelliteExpander(extra_acceleration=self._drag(rho))
                      for rho in (5.2148e-13, 3.23e-12))
        assert (mean.extra_acceleration.__qualname__
                == high.extra_acceleration.__qualname__)
        assert not np.array_equal(mean.expand_seed(KNOWN, **KW)[1],
                                  high.expand_seed(KNOWN, **KW)[1])
        id_mean, id_high = (si.expander_id(e, **KW) for e in (mean, high))
        assert id_mean != id_high
        out = si.open_seed(si.seal_seed(KNOWN, KEY, id_mean, 1), KEY, id_high)
        assert (out["state"], out["reason"]) == ("REJECTED", "expander_mismatch")

    def test_same_force_same_id(self):
        """Two ends that build the force separately still match."""
        a, b = (si.expander_id(ThreeSatelliteExpander(
            extra_acceleration=self._drag(5.2148e-13)), **KW) for _ in range(2))
        assert a == b

    def test_zero_force_is_refused_though_it_changes_nothing(self):
        """The check errs toward refusing (Kimi, WO-ORBITS1 R6)."""
        none = ThreeSatelliteExpander()
        zero = ThreeSatelliteExpander(extra_acceleration=self._drag(0.0))
        assert np.array_equal(none.expand_seed(KNOWN, **KW)[1],
                              zero.expand_seed(KNOWN, **KW)[1])
        assert si.expander_id(none, **KW) != si.expander_id(zero, **KW)

    @pytest.mark.parametrize("name", [None, "", "  ", 7])
    def test_force_without_a_name_has_no_identity(self, name):
        force = self._drag(5.2148e-13, named=False)
        if name is not None:
            force.force_id = name
        with pytest.raises(ValueError, match="force_id"):
            si.expander_id(ThreeSatelliteExpander(extra_acceleration=force), **KW)

    def test_named_test_force_keeps_its_old_identity(self):
        """Pinned from main 113288c, where the name sat in __qualname__."""
        e = ThreeSatelliteExpander(
            orbit_layout="inside", extra_acceleration=si.constant_along_track(1e-8))
        assert si.expander_id(e, **KW) == CONSTANT_FORCE_ID

    def test_fractional_harmonics_are_not_rounded(self):
        ids = [si.expander_id(ThreeSatelliteExpander(harmonics=h), **KW)
               for h in ((2, 3, 5), (2.0, 3.0, 5.0), (2.5, 3, 5))]
        assert ids[0] == ids[1] != ids[2]

    def test_digest_survives_tolerance_noise(self):
        """Same integrator, tighter tolerance: values move ~1e-9 rad/s."""
        e1 = ThreeSatelliteExpander()
        e2 = ThreeSatelliteExpander()
        e2.RTOL, e2.ATOL = 1e-11, 1e-14
        _, p1, _ = e1.expand_seed(KNOWN, **KW)
        _, p2, _ = e2.expand_seed(KNOWN, **KW)
        d1, d2 = si.expansion_digest(p1), si.expansion_digest(p2)
        assert d1["digest"] == d2["digest"] or d1["fragile"] or d2["fragile"]
        assert si.expansions_agree(p1, p2)[0]

    def test_digest_golden(self):
        """Pinned value: a mismatch on another Python/NumPy/SciPy is data."""
        _, p, _ = ThreeSatelliteExpander(orbit_layout="inside").expand_seed(KNOWN, **KW)
        d = si.expansion_digest(p)
        assert not d["fragile"], d["boundary_margin"]
        assert d["digest"] == GOLDEN_DIGEST

    def test_digest_flags_boundary(self):
        q = si.DEFAULT_QUANTUM
        d = si.expansion_digest(np.array([[0.5 * q, 0.0, 0.0]]))
        assert d["fragile"]

    def test_agree_shape_mismatch(self):
        assert si.expansions_agree(np.zeros((3, 3)), np.zeros((2, 3)))[0] is False


# --- OPH-3 authenticated packet ----------------------------------------------

class TestPacket:

    def _eid(self):
        return si.expander_id(ThreeSatelliteExpander(), **KW)

    def test_roundtrip(self):
        pkt = si.seal_seed(KNOWN, KEY, self._eid(), seq=7)
        out = si.open_seed(pkt, KEY, self._eid(), last_seq=6)
        assert out["state"] == "VERIFIED"
        assert out["seq"] == 7
        assert np.max(np.abs(np.array(out["seed"]) - KNOWN)) <= 0.5 / 255 + 1e-12

    @pytest.mark.parametrize("bits", [5, 8, 12, 16])
    def test_bit_packing(self, bits):
        codes = si.quantize_seed(KNOWN, bits)
        packed = si._pack_codes(codes, bits)
        assert si._unpack_codes(packed, bits, 15) == codes
        assert len(packed) == (15 * bits + 7) // 8

    def test_flipped_bit_rejected(self):
        pkt = bytearray(si.seal_seed(KNOWN, KEY, self._eid(), seq=1))
        pkt[15] ^= 0x01
        assert si.open_seed(bytes(pkt), KEY, self._eid())["reason"] == "mac"

    def test_wrong_key_rejected(self):
        pkt = si.seal_seed(KNOWN, KEY, self._eid(), seq=1)
        assert si.open_seed(pkt, b"other", self._eid())["reason"] == "mac"

    def test_replay_rejected(self):
        pkt = si.seal_seed(KNOWN, KEY, self._eid(), seq=5)
        assert si.open_seed(pkt, KEY, self._eid(), last_seq=5)["reason"] == "replay"

    def test_expander_mismatch_rejected(self):
        pkt = si.seal_seed(KNOWN, KEY, self._eid(), seq=1)
        other = si.expander_id(ThreeSatelliteExpander(include_j2=False), **KW)
        assert si.open_seed(pkt, KEY, other)["reason"] == "expander_mismatch"

    def test_short_packet_rejected(self):
        assert si.open_seed(b"\x01" * 10, KEY, self._eid())["reason"] == "length"

    def test_domain_rejected_even_with_valid_mac(self):
        """A key holder can still send a seed outside the domain."""
        import hashlib, hmac, struct
        bad_codes = [77] * 5 + [51] * 10      # block 0 sums to 385/255
        eid = bytes.fromhex(self._eid())[:8]
        body = struct.pack(">BB8sI", si.PACKET_VERSION, 8, eid, 1)
        body += si._pack_codes(bad_codes, 8)
        pkt = body + hmac.new(KEY, body, hashlib.sha256).digest()[:si.DEFAULT_TAG_BYTES]
        out = si.open_seed(pkt, KEY, self._eid())
        assert out["state"] == "REJECTED" and out["reason"] == "domain"

    def test_quantization_never_leaves_domain(self):
        """0.1 * 255 = 25.5 rounds up three times in one block."""
        rng = np.random.default_rng(4)
        seeds = [[0.1, 0.1, 0.5, 0.1, 0.2] * 3] + list(
            si.sample_domain(128, rng=rng))
        for bits in (4, 8, 12):
            for s in seeds:
                q = si.dequantize_seed(si.quantize_seed(s, bits), bits)
                assert si.check_seed_domain(q)[0]

    def test_seal_refuses_out_of_domain(self):
        with pytest.raises(ValueError):
            si.seal_seed([0.3] * 5 + [0.2] * 10, KEY, self._eid(), seq=1)


# --- OPH-5 drift -------------------------------------------------------------

class TestDrift:

    def _series(self, accel):
        kw = dict(steps=3, deltaV_scale=0.001, symbol_period=300.0)
        t, model, _ = ThreeSatelliteExpander().expand_seed(KNOWN, **kw)
        _, truth, _ = ThreeSatelliteExpander(
            extra_acceleration=si.constant_along_track(accel)
        ).expand_seed(KNOWN, **kw)
        return t, model, truth

    def test_no_drift_not_measurable(self):
        t, model, _ = self._series(1e-7)
        out = si.estimate_reseed_interval(t, model, model, tolerance=0.1)
        assert out["status"] == "not_measurable" and out["interval_s"] is None

    def test_exceeded_inside_window(self):
        # 1e-5 since 2026-12-26 (was 1e-6): on the outside orbits the same force
        # opens a smaller gap in 900 s, and this case needs one that crosses.
        t, model, truth = self._series(1e-5)
        out = si.estimate_reseed_interval(t, model, truth, tolerance=0.1)
        assert out["status"] == "exceeded"
        assert 0 < out["interval_s"] <= out["window_s"]

    def test_extrapolated_beyond_window(self):
        t, model, truth = self._series(1e-8)
        out = si.estimate_reseed_interval(t, model, truth, tolerance=0.1)
        assert out["status"] == "extrapolated"
        assert out["interval_s"] > out["window_s"]
        assert out["exponent"] > 1

    def test_tighter_tolerance_shorter_interval(self):
        t, model, truth = self._series(1e-8)
        loose = si.estimate_reseed_interval(t, model, truth, tolerance=0.5)
        tight = si.estimate_reseed_interval(t, model, truth, tolerance=0.05)
        assert tight["interval_s"] < loose["interval_s"]

    def test_more_drift_shorter_interval(self):
        t, model, small = self._series(1e-8)
        _, _, large = self._series(1e-7)
        a = si.estimate_reseed_interval(t, model, small, tolerance=0.1)
        b = si.estimate_reseed_interval(t, model, large, tolerance=0.1)
        assert b["interval_s"] < a["interval_s"]


# --- OPH-2 margin and status in recovery ------------------------------------

@pytest.fixture(scope="module")
def rec():
    return EnhancedRecoverer(steps=2, delta_v_scale=0.001,
                             symbol_period=100.0, include_j2=True)


class TestRecoveryStatus:

    def test_clean_observation(self, rec):
        _, clean, _ = rec.expander.expand_seed(KNOWN, steps=2, deltaV_scale=0.001,
                                               symbol_period=100.0)
        seed, diag = rec.recover(clean, n_candidates=32, refine_top_k=2,
                                 rng=np.random.default_rng(3))
        for key in ("status", "reasons", "margin_delta_chi2", "rival_cost",
                    "net_components", "in_domain", "rival_consistency"):
            assert key in diag
        assert diag["in_domain"] and si.check_seed_domain(seed)[0]
        assert diag["status"] in ("VERIFIED", "UNVERIFIED")
        if diag["status"] == "VERIFIED":
            assert diag["margin_delta_chi2"] >= diag["min_delta_chi2"]
        else:
            assert diag["reasons"]

    def test_noisy_recoveries_stay_in_domain(self, rec):
        """Indus T18: no recovered seed outside the domain, over a noise sweep."""
        from core.noise_model import PhaseRateNoiseModel
        _, clean, _ = rec.expander.expand_seed(KNOWN, steps=2, deltaV_scale=0.001,
                                               symbol_period=100.0)
        nm = PhaseRateNoiseModel()
        for k, scale in enumerate((0.5, 1.0, 2.0)):
            rng = np.random.default_rng(10 + k)
            noisy = clean + scale * np.stack(
                [nm.generate_noise(len(clean), rng=rng) for _ in range(3)], axis=1)
            seed, diag = rec.recover(noisy, n_candidates=16, refine_top_k=2, rng=rng)
            assert si.check_seed_domain(seed)[0]
            assert diag["status"] in ("VERIFIED", "UNVERIFIED")


GOLDEN_EXPANDER_ID = "393144351bdb1709"
CONSTANT_FORCE_ID = "a370158490da3ff3"
GOLDEN_DIGEST = "44ded2d91c6ee9abe1aa6b606ec7ce41a7e7f5f551689b335baf6d77e36bc96d"
