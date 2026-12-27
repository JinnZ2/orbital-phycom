"""
Where the model's satellites sit: outside or inside the Earth.

Every model in core/ builds its orbits from one reference orbit (500 km up,
period T0, radius a0) and a tuple of harmonic numbers. Two rules exist:

    outside (default)  period = T0 * h, radius = a0 * h**(2/3)
                       h = 2, 3, 5  ->  10,907 / 14,292 / 20,091 km
    inside  (legacy)   period = T0 / h, radius = a0 * h**(-2/3)
                       h = 2, 3, 5  ->   4,328 /  3,303 /  2,350 km

Earth's radius is 6,371 km, so the legacy orbits run below ground. They are
kept because every number published before 2026-12-26 was measured on them.

One setting picks the rule, in this order:
    1. the orbit_layout argument of the class being built
    2. the environment variable PHYCOM_ORBIT_LAYOUT
    3. DEFAULT_ORBIT_LAYOUT below

Why it changed, what it costs and what would send us back:
docs/ORBIT_LAYOUT.md.
"""

import os

import numpy as np

from .physics_constants import MU_EARTH, R_EARTH, ALTITUDE_REF

OUTSIDE = "outside"
INSIDE = "inside"
ORBIT_LAYOUTS = (OUTSIDE, INSIDE)
DEFAULT_ORBIT_LAYOUT = OUTSIDE
ORBIT_LAYOUT_ENV = "PHYCOM_ORBIT_LAYOUT"


def resolve_orbit_layout(orbit_layout=None):
    """
    Pick the layout: argument, then environment variable, then default.

    Args:
        orbit_layout: 'outside', 'inside' or None.

    Returns:
        One of ORBIT_LAYOUTS. Any other name raises ValueError, so a typo
        cannot fall back to a different set of orbits unnoticed.
    """
    if orbit_layout is None:
        orbit_layout = os.environ.get(ORBIT_LAYOUT_ENV) or DEFAULT_ORBIT_LAYOUT
    if orbit_layout not in ORBIT_LAYOUTS:
        raise ValueError(
            f"orbit_layout must be one of {ORBIT_LAYOUTS}, got {orbit_layout!r}"
        )
    return orbit_layout


def harmonic_orbits(harmonics, altitude_ref=ALTITUDE_REF, orbit_layout=None):
    """
    Periods and radii of circular orbits for a set of harmonic numbers.

    Args:
        harmonics: Harmonic numbers, e.g. (2, 3, 5).
        altitude_ref: Reference altitude in meters.
        orbit_layout: 'outside', 'inside' or None (see resolve_orbit_layout).

    Returns:
        periods: List of orbital periods in seconds.
        semi_major: List of orbit radii in meters.
    """
    layout = resolve_orbit_layout(orbit_layout)
    a0 = R_EARTH + altitude_ref
    T0 = 2 * np.pi * np.sqrt(a0**3 / MU_EARTH)
    if layout == INSIDE:
        return [T0 / h for h in harmonics], [a0 * h**(-2/3) for h in harmonics]

    semi_major = [a0 * h**(2/3) for h in harmonics]
    if min(semi_major) <= R_EARTH:
        raise ValueError(
            f"harmonics {tuple(harmonics)} put an orbit at or below the Earth's "
            f"surface ({min(semi_major) / 1e3:.0f} km) in the 'outside' layout"
        )
    return [T0 * h for h in harmonics], semi_major


def noise_altitude(harmonics=(2, 3, 5), altitude_ref=ALTITUDE_REF,
                   orbit_layout=None):
    """
    Altitude the noise model should use for a set of orbits.

    Outside: the lowest satellite, where leftover gravity error is largest.
    Inside: 500 km, the value every published inside number was made with
    (its formula has no meaning below ground).

    Args:
        harmonics, altitude_ref, orbit_layout: as in harmonic_orbits().

    Returns:
        Altitude in meters.
    """
    layout = resolve_orbit_layout(orbit_layout)
    if layout == INSIDE:
        return ALTITUDE_REF
    return min(harmonic_orbits(harmonics, altitude_ref, layout)[1]) - R_EARTH
