"""The experiment's drag must match core/drag_force.py at the same density."""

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


if __name__ == '__main__':
    unittest.main()
