# Orbit layout: why the satellites moved outside the Earth

Decision record, 2026-12-26. Short on purpose, so it can be circled back to.

```
WAS WRONG   periods T0 / h for h = 2, 3, 5 put all three satellites below ground
            4,328 / 3,303 / 2,350 km from the center; Earth's radius is 6,371 km
            down there: no orbit, no atmosphere, and mu/r^2 gravity does not hold
            the periods were not 2:3:5 either, they were 15:10:6

CHOSEN      periods T0 * h
            radius    10,907 / 14,292 / 20,091 km
            altitude   4,536 /  7,921 / 13,720 km
            period       189 /    283 /    472 min     ratio 2:3:5, as the README says

WHOSE YES   the owner's, 2026-12-26: "Yes, with reason why so we can circle back"
            to "Should the model's satellites move to those orbits outside the Earth?"
FOUND BY    Perplexity (GLM 5.3), PR 20
```

## The switch

One setting, `orbit_layout`, defined in `core/orbit_layout.py`.

```
default                    outside
one object                 ThreeSatelliteExpander(orbit_layout="inside")
a whole run                PHYCOM_ORBIT_LAYOUT=inside python <any script here>
a misspelled name          raises an error, never falls back
```

Every number published here before 2026-12-26 came from the inside orbits. The second or third line gets it back.

## What it costs

Bits per seed, lower bound, same 15-minute window, 2,000 trials per row (`experiments/orbit_layout_compare.py`):

```
                       noise as shipped           noise at the lowest
                       (set for 500 km up)        satellite's own height
                       inside     outside         inside     outside
1 mm/s, 3 pushes        5.3        3.1             0.0        6.4
2 mm/s, 3 pushes        6.9        4.4             0.1        7.0
2 mm/s, 6 pushes        8.0*       6.2             0.9        8.0*

* top of the 256-pattern list, so the true figure can be higher
```

- **As shipped, the move costs 2 to 2.5 bits per seed.** The code runs this way today.
- **That cost depends on a noise setting that did not move with the satellites.** The noise model's largest term is leftover gravity error, computed at 500 km altitude. It shrinks with the fourth power of distance. Put at the satellites' own height, the outside orbits carry more than the inside ones did.
- The right-hand columns are a sensitivity check, not a new claim. The gravity term is treated as fresh random noise in every sample, while a real leftover would drift smoothly. For the inside orbits the formula has no meaning below ground.

## Why the bits fall

A push shows up between satellites only as they swing around, so what counts is the share of an orbit the window covers. Fifteen minutes is 32 to 79 percent of an inside orbit and 3 to 8 percent of an outside one.

Test: same pushes, same noise, same number of samples, only the window length changes.

```
window, share of      response, rad/s         bits per seed
an orbit*             inside    outside       inside   outside
0.025                 0.0816    0.0816         3.0      3.0
0.05                  0.0830    0.0830         3.0      3.1
0.1                   0.0859    0.0858         3.2      3.1
0.2                   0.1016    0.1018         3.6      3.7
0.5                   0.1641    0.1688         5.3      5.3
1.0                   0.4017    0.2142         6.0      5.4

* geometric mean of the three periods
```

Up to half an orbit the two layouts give the same answer at the same share. The loss comes from the short window, not from the distance or the slower speed. Watching the outside orbits for about 2.4 hours instead of 15 minutes brings the 5.3 bits back, with no extra propellant and fewer seeds per day.

The same thing works in our favor for forces the receiver leaves out:

```
largest phase-rate error after 15 min, rad/s     inside    outside
sunlight pressure only                           0.017     0.0003
plus drag at mean 500 km density                 0.45      0.006
plus drag at high 500 km density                 2.7       0.03
```

## Air at the new height

```
COVERED       500 km densities, used above as an upper bound: air thins with height
NOT COVERED   the density at 4,536 to 13,720 km. No table used in this repo reaches it, and
              no value is claimed
NOT COVERED   charged particles. These heights cross the radiation belts; effects on
              electronics, noise and drag are not modeled
STILL TRUE    core/drag_force.py returns almost exactly zero up there; it already did at 500 km
```

## What keeps its meaning

```
expander identity   inside keeps the identity it had, so old packets still open under it;
                    outside has a different one, so a mixed pair is refused, not misread
saved digests       the pinned inside digest is unchanged; an outside digest is pinned beside it
training data       seed_output_pairs.json and exercise_solutions.json are inside data. They now
                    say so, and their generator is pinned to inside so a rerun reproduces them
codebook results    a run on the outside orbits writes its own *_outside.json file
```

## Not tried

- One satellite on the 500 km reference orbit with the others above it, such as 1:2:3.
- Other ratios, or satellites that do not start in one line.
- Windows longer than one orbit.
- Continuous seed recovery on the outside orbits (`simulations/06_oph_recovery_benchmark.py`).
- The training data regenerated on the outside orbits.

## What would send us back

- A use for the inside orbits as a pure test bench: they see a push sooner. That is a reason to run `inside` for that test, not to change the default.
- A layout from the list above that carries more bits at the same window and push, with every satellite above ground. That replaces `outside`.
- A noise model for the real height that leaves these orbits unable to carry a seed in any window a user can wait for.
- An error in the window test above. If the loss is not the short window, the reasoning here is wrong and should be redone.
