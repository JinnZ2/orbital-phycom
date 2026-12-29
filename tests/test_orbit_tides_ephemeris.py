"""Tests for experiments/orbit_tides_ephemeris.py: the tide formula, the
tide-free path against orbit_layout_compare.expand_net(), and, when the
SPICE kernel has been downloaded, the ephemeris-driven waves. See
docs/ORBIT_TIDES_EPHEMERIS.md.

The kernel tests are skipped when experiments/data/de440s.bsp is absent;
nothing here downloads anything.
"""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(ROOT, 'experiments'))
import orbit_layout_compare as olc            # noqa: E402
import orbit_tides_ephemeris as ote           # noqa: E402

KERNEL = os.path.join(ROOT, 'experiments', 'data', 'de440s.bsp')
have_kernel = pytest.mark.skipif(not os.path.exists(KERNEL),
                                 reason='de440s.bsp not downloaded')


def test_julian_date_j2000():
    assert ote.julian_date('2000-01-01T12:00:00') == 2451545.0
    assert ote.julian_date('2026-06-01T00:00:00') == 2461192.5


def test_tide_formula_matches_hand_computation():
    gm = 2.5
    R = np.array([1000.0, 0.0, 0.0])
    r = np.array([1.0, 0.0, 0.0])
    expect = gm * ((R - r) / np.linalg.norm(R - r) ** 3
                   - R / np.linalg.norm(R) ** 3)
    assert np.allclose(ote.tide(r, R, gm), expect, rtol=0, atol=1e-15)


def test_tide_is_zero_at_the_earth_center():
    r = np.zeros((4, 3))
    R = np.array([1.5e11, 2.0e10, 3.0e9])
    out = ote.tide(r, R, ote.GM_SUN)
    assert np.allclose(out, 0.0, atol=1e-30)


def test_tide_scales_with_gm_and_grows_with_radius():
    R = np.array([1.0e9, 0.0, 0.0])
    inner = ote.tide(np.array([7.0e6, 0.0, 0.0]), R, 1.0)
    outer = ote.tide(np.array([2.0e7, 0.0, 0.0]), R, 1.0)
    assert np.linalg.norm(outer) > np.linalg.norm(inner)


def test_tide_free_path_is_bit_identical_to_expand_net():
    pool = olc.build_pool(8, np.random.default_rng(7))
    a = ote.expand_tides(pool, None, 0.0, bodies=())
    b = olc.expand_net(pool, 'outside')
    assert np.array_equal(a, b)


@have_kernel
def test_body_distances_are_physical():
    kernel = ote.load_kernel('de440s.bsp')
    t, sun, moon = ote.body_tables(kernel, ote.julian_date(ote.EPOCH))
    assert 1.45e11 < np.linalg.norm(sun, axis=1).max() < 1.55e11
    assert 3.4e8 < np.linalg.norm(moon, axis=1).min() < 4.2e8
    assert abs(t[-1] - 900.0) < 1e-9


@have_kernel
def test_bodies_on_changes_the_waves():
    kernel = ote.load_kernel('de440s.bsp')
    still = np.zeros((1, 9))
    jd = ote.julian_date(ote.EPOCH)
    on = ote.expand_tides(still, kernel, jd)
    off = ote.expand_tides(still, kernel, jd, bodies=())
    assert np.abs(on - off).max() > 0.01
