"""Tests for core.orbit_layout: satellites outside the Earth, the way back,
and nothing saved under the old orbits changing meaning. See
docs/ORBIT_LAYOUT.md.
"""

import json
import os
import sys

import numpy as np
import pytest

from core import seed_integrity as si
from core.detection import DetectionAnalyzer
from core.enhanced_recovery import EnhancedRecoverer
from core.noise_model import PhaseRateNoiseModel
from core.orbit_layout import ORBIT_LAYOUT_ENV, harmonic_orbits, noise_altitude
from core.orbital_dynamics import OrbitalSimulator
from core.physics_constants import R_EARTH
from core.seed_expander import ThreeSatelliteExpander
from core.seed_recovery import SeedRecoverer

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(ROOT, 'experiments'))
import orbit_layout_compare as compare  # noqa: E402

KNOWN = [0.6, 0.0, 0.2, 0.0, 0.2,
         0.2, 0.2, 0.2, 0.2, 0.2,
         0.1, 0.1, 0.5, 0.1, 0.2]
KW = dict(steps=2, deltaV_scale=0.001, symbol_period=100.0)
KEY = b"test-key-not-a-secret"

# Recorded on the inside orbits on 2026-12-16 (tests/test_seed_integrity.py).
INSIDE_ID = "393144351bdb1709"
# Recorded on the outside orbits on 2026-12-26.
OUTSIDE_ID = "326b919b91567342"
OUTSIDE_DIGEST = "a73f95e511f230329a62b265aec4b3873cd0e367c08dd906a36795e278c21740"


@pytest.fixture
def no_env(monkeypatch):
    monkeypatch.delenv(ORBIT_LAYOUT_ENV, raising=False)


class TestLayout:

    def test_default_is_above_ground(self, no_env):
        exp = ThreeSatelliteExpander()
        sim = OrbitalSimulator()
        assert exp.orbit_layout == sim.orbit_layout == "outside"
        assert min(exp.semi_major) > R_EARTH
        assert min(sim.aA, sim.aB) > R_EARTH
        assert np.allclose(np.array(exp.semi_major) / 1e3,
                           [10907.0, 14292.3, 20090.9], atol=0.1)

    def test_default_periods_are_2_3_5(self, no_env):
        p = ThreeSatelliteExpander().periods
        assert np.allclose(np.array(p) / p[0], [1.0, 1.5, 2.5])

    def test_inside_is_the_old_rule(self):
        """Same expressions as before the change, so equality is exact."""
        a0 = R_EARTH + 500e3
        exp = ThreeSatelliteExpander(orbit_layout="inside")
        sim = OrbitalSimulator(orbit_layout="inside")
        old = [a0 * h**(-2/3) for h in (2, 3, 5)]
        assert exp.semi_major == old
        assert [sim.aA, sim.aB] == old[:2]
        assert max(old) < R_EARTH

    def test_environment_variable_switches(self, monkeypatch):
        monkeypatch.setenv(ORBIT_LAYOUT_ENV, "inside")
        assert ThreeSatelliteExpander().orbit_layout == "inside"
        assert OrbitalSimulator().orbit_layout == "inside"

    def test_argument_beats_environment(self, monkeypatch):
        monkeypatch.setenv(ORBIT_LAYOUT_ENV, "inside")
        assert ThreeSatelliteExpander(orbit_layout="outside").orbit_layout == "outside"

    def test_unknown_name_raises(self, monkeypatch):
        with pytest.raises(ValueError, match="orbit_layout"):
            ThreeSatelliteExpander(orbit_layout="outsde")
        monkeypatch.setenv(ORBIT_LAYOUT_ENV, "insde")
        with pytest.raises(ValueError, match="orbit_layout"):
            ThreeSatelliteExpander()

    def test_outside_refuses_an_orbit_below_ground(self):
        with pytest.raises(ValueError, match="surface"):
            harmonic_orbits((1/2, 1/3, 1/5), orbit_layout="outside")

    @pytest.mark.parametrize("layout", ["outside", "inside"])
    def test_every_model_passes_it_on(self, layout):
        for cls in (DetectionAnalyzer, SeedRecoverer, EnhancedRecoverer):
            assert cls(orbit_layout=layout).expander.orbit_layout == layout


class TestSavedThingsKeepTheirMeaning:

    def test_inside_identity_unchanged(self):
        e = ThreeSatelliteExpander(orbit_layout="inside")
        assert si.expander_id(e, **KW) == INSIDE_ID

    def test_outside_identity_golden(self):
        e = ThreeSatelliteExpander(orbit_layout="outside")
        assert si.expander_id(e, **KW) == OUTSIDE_ID

    def test_outside_digest_golden(self):
        _, p, _ = ThreeSatelliteExpander(orbit_layout="outside").expand_seed(KNOWN, **KW)
        d = si.expansion_digest(p)
        assert not d["fragile"], d["boundary_margin"]
        assert d["digest"] == OUTSIDE_DIGEST

    def test_old_packet_refused_on_new_orbits(self):
        pkt = si.seal_seed(KNOWN, KEY, INSIDE_ID, seq=1)
        new = si.expander_id(ThreeSatelliteExpander(orbit_layout="outside"), **KW)
        assert si.open_seed(pkt, KEY, new)["reason"] == "expander_mismatch"
        assert si.open_seed(pkt, KEY, INSIDE_ID)["state"] == "VERIFIED"

    def test_training_data_names_its_layout_and_reproduces(self):
        path = os.path.join(ROOT, 'ai', 'training', 'data', 'seed_output_pairs.json')
        with open(path) as f:
            data = json.load(f)
        g = data["generation_params"]
        assert g["orbit_layout"] == "inside"
        saved = data["pairs"]["test_message_alpha"]
        exp = ThreeSatelliteExpander(orbit_layout=g["orbit_layout"])
        _, p, _ = exp.expand_seed(saved["seed"], steps=g["steps"],
                                  deltaV_scale=g["delta_v_scale"],
                                  symbol_period=g["symbol_period"])
        stride = max(1, len(p) // 20)
        assert np.allclose(p[::stride, 0], saved["downsampled_phase_rates_AB"],
                           rtol=0, atol=1e-3)


class TestNoiseFollowsTheOrbits:

    # total_noise_std(300) before 2026-12-26, saved in exercise_solutions.json
    OLD_SIGMA = 0.5146124312708547

    def test_inside_noise_is_the_old_noise(self):
        nm = PhaseRateNoiseModel(orbit_layout="inside")
        assert nm.altitude == 500e3 and nm.range_factor == 1.0
        assert np.isclose(nm.total_noise_std(300.0), self.OLD_SIGMA, rtol=1e-12)

    def test_outside_noise_sits_at_the_lowest_satellite(self):
        nm = PhaseRateNoiseModel(orbit_layout="outside")
        low = min(ThreeSatelliteExpander(orbit_layout="outside").semi_major) - R_EARTH
        assert nm.altitude == low == noise_altitude(orbit_layout="outside")
        assert nm.perturbation_residual_std() < 0.2 * self.OLD_SIGMA

    def test_thermal_noise_grows_in_step_with_range(self):
        near = PhaseRateNoiseModel(link_range=5e6)
        far = PhaseRateNoiseModel(link_range=1e7)
        assert np.isclose(far.thermal_noise_std(), 2 * near.thermal_noise_std())
        assert far.perturbation_residual_std() == near.perturbation_residual_std()

    def test_height_brings_its_range_cost(self):
        low = PhaseRateNoiseModel(altitude=500e3)
        high = PhaseRateNoiseModel(orbit_layout="outside")
        ratio = high.thermal_noise_std() / low.thermal_noise_std()
        assert np.isclose(ratio, 10907.0 / 6871.0, rtol=1e-4)

    @pytest.mark.parametrize("layout", ["outside", "inside"])
    def test_detection_uses_the_matching_noise(self, layout):
        d = DetectionAnalyzer(orbit_layout=layout)
        assert d.noise_model.altitude == noise_altitude(orbit_layout=layout)


class TestSecondPropagator:

    @pytest.mark.parametrize("layout", ["outside", "inside"])
    def test_agrees_with_the_expander(self, layout):
        """experiments/orbit_layout_compare.py has its own integrator."""
        exp = ThreeSatelliteExpander(orbit_layout=layout)
        _, p, _ = exp.expand_seed(KNOWN, **KW)
        q = compare.expand_net([si.net_components(KNOWN)], layout, **KW)[0]
        assert si.expansions_agree(p, q, tol=1e-4)[0]

    def test_a_short_rerun_leaves_the_published_file(self):
        published = compare.results_path(compare.PUBLISHED_TRIALS)
        assert os.path.basename(published) == "orbit_layout_compare_results.json"
        assert compare.results_path(20) != published
