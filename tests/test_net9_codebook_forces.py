"""Drag matches core/drag_force.py at the same density, and SRP pushes away from the Sun."""

import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'experiments'))

import net9_codebook_forces as forces
from core import drag_force


class TestMakeForcesMatchesCoreDrag(unittest.TestCase):

    def test_drag_part_matches_core_at_same_density(self):
        r = np.array([4328.4588e3, 0.0, 0.0])
        for rho in forces.RHO_500KM.values():
            for v in ([0.0, 9600.0, 0.0], [-3000.0, 4000.0, 12000.0],
                      [0.0, 0.0, 7600.0], [0.0, 0.0, 0.0]):
                v = np.array(v)
                drag = forces.make_forces(rho)(r, v) - forces.A_SRP * forces.SUN_DIR
                with mock.patch.object(drag_force, 'get_air_density',
                                       return_value=rho):
                    expected = drag_force.compute_drag_acceleration(r, v)
                np.testing.assert_allclose(drag, expected, rtol=1e-9, atol=1e-20)


class TestSunlightPushSign(unittest.TestCase):

    def test_sunlight_push_points_away_from_sun_along_plus_x(self):
        """SUN_DIR = [1,0,0] is anti-sun, so the SRP push is +x."""
        for v in ([0.0, 0.0, 0.0], [0.0, 9600.0, 0.0], [-3000.0, 0.0, 12000.0]):
            a = forces.make_forces(0.0)(np.zeros(3), np.array(v))
            np.testing.assert_allclose(a, [forces.A_SRP, 0.0, 0.0],
                                       rtol=0.0, atol=1e-18)

    def test_srp_sign_survives_opposing_drag(self):
        rho = forces.RHO_500KM['ussra76_mean']
        a = forces.make_forces(rho)(np.zeros(3), np.array([0.0, 9600.0, 0.0]))
        self.assertAlmostEqual(a[0], forces.A_SRP, places=20)
        self.assertLess(a[1], 0.0)


class TestForceIdentity(unittest.TestCase):

    def test_force_id_names_sunlight_direction_and_density(self):
        ids = set()
        for rho in forces.RHO_500KM.values():
            force_id = forces.make_forces(rho).force_id
            self.assertEqual(force_id, f'sunlight +x and drag(rho={rho!r})')
            ids.add(force_id)
        self.assertEqual(len(ids), 3)


class TestLayoutSelection(unittest.TestCase):

    def test_unset_means_inside_for_orbits_and_noise(self):
        with mock.patch.dict(os.environ):
            os.environ.pop('PHYCOM_ORBIT_LAYOUT', None)
            self.assertEqual(forces.select_layout(), 'inside')
            np.testing.assert_allclose(
                forces.ThreeSatelliteExpander().semi_major,
                forces.INSIDE_RADII, rtol=1e-6)
            self.assertEqual(forces.PhaseRateNoiseModel().altitude,
                             forces.ALTITUDE_REF)

    def test_outside_is_honoured_or_refused(self):
        """Never inside orbits under an outside label."""
        with mock.patch.dict(os.environ, {'PHYCOM_ORBIT_LAYOUT': 'outside'}):
            if hasattr(forces.ThreeSatelliteExpander(), 'orbit_layout'):
                self.assertEqual(forces.select_layout(), 'outside')
            else:
                with self.assertRaises(RuntimeError):
                    forces.select_layout()

    def test_outside_has_its_own_results_file(self):
        self.assertEqual(os.path.basename(forces.results_path('inside')),
                         'net9_codebook_forces_results.json')
        self.assertEqual(os.path.basename(forces.results_path('outside')),
                         'net9_codebook_forces_results_outside.json')

    def test_other_trial_counts_have_their_own_file_name(self):
        self.assertEqual(os.path.basename(forces.results_path('inside', 100)),
                         'net9_codebook_forces_results_inside_100trials.json')
        self.assertEqual(os.path.basename(forces.results_path('outside', 100)),
                         'net9_codebook_forces_results_outside_100trials.json')
        self.assertEqual(os.path.basename(forces.results_path('inside', 400)),
                         'net9_codebook_forces_results.json')

    def test_force_magnitudes_names_the_inside_layout(self):
        with mock.patch.dict(os.environ, {'PHYCOM_ORBIT_LAYOUT': 'outside'}):
            magnitudes = forces.force_magnitudes()
        for h, radius in zip((2, 3, 5), forces.INSIDE_RADII):
            self.assertAlmostEqual(
                magnitudes[f'sat_h{h}']['radius_km'], radius / 1e3, places=1)

    def test_force_magnitudes_passes_inside_when_the_argument_exists(self):
        seen = {}

        class FakeExpander:
            def __init__(self, orbit_layout=None):
                seen['layout'] = orbit_layout
                self.semi_major = forces.INSIDE_RADII

        with mock.patch.object(forces, 'ThreeSatelliteExpander', FakeExpander):
            forces.force_magnitudes()
        self.assertEqual(seen['layout'], 'inside')


if __name__ == '__main__':
    unittest.main()
