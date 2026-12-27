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


if __name__ == '__main__':
    unittest.main()
