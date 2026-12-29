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

These take the default, so run bare they now run outside: `simulations/02`, `03`, `05` and `06`, `experiments/net9_codebook.py`, and the demos in `core/detection.py`, `core/seed_recovery.py` and `core/enhanced_recovery.py`. Only the training-data generator is pinned to inside.

Every number published here before 2026-12-26 came from the inside orbits. The second or third line gets it back, noise included.

## What it costs

Bits per seed, lower bound, same 15-minute window, 2,000 trials per row (`experiments/orbit_layout_compare.py`):

```
                       before      orbits moved,      orbits and noise
                       (inside)    noise at 500 km    both moved (default now)
1 mm/s, 3 pushes        5.3         3.1                6.3
2 mm/s, 3 pushes        6.9         4.4                7.0
2 mm/s, 6 pushes        8.0*        6.2                8.0*

* top of the 256-pattern list, so the true figure can be higher
```

- **The move itself costs 2.3 and 2.5 bits per seed at 3 pushes.** The middle column shows it: same noise, only the orbits change. At 6 pushes it shows 1.8, which is a floor: the inside figure is at the top of its list.
- **The noise moved too, and that more than pays it back.** The owner's yes, 2026-12-26: "Add both", to noise height and signal loss with distance.

## The noise, both halves

The noise model used one height, 500 km, for every orbit, and one signal strength at every distance. Moving only the height would have counted the gain and skipped the cost.

```
                          at 500 km    outside orbits   why it moves
leftover gravity error    0.514        0.081 rad/s      falls with the fourth power of distance
receiver noise            0.016        0.025 rad/s      grows as the signal weakens with range
clock                     0.011        0.011 rad/s      does not
total                     0.515        0.085 rad/s

range used                         1 mm/s, 3 pushes
none                               6.4 bits
typical, 10,907 km (default)       6.3
longest pair in 30 min, 12,671     6.3
longest these orbits allow, 34,383 5.8
```

- The stated signal strength, 30 dB, is taken to hold at 6,871 km, the model's own typical range at 500 km. That is an assumption, not a measured link.
- One range is used for all three pairs. Real pairs run from 3,385 to 10,190 km in the first 15 minutes.
- The gravity term is treated as fresh random noise in every sample. A real leftover would drift smoothly, so 6.3 bits is a model figure, not a claim about hardware.
- Three gaps in the noise model, older than this change and left as they are. Ionosphere noise is one fixed value at every height, 1e-9 rad/s, too small to move any figure here. Drag is named among the leftovers but has no term: at 500 km it would be about 0.01 rad/s at mean density and 0.08 at high density, against 0.51 for gravity. Quantization noise is named and never computed.
- The `inside` setting keeps the old noise, so old numbers come back exactly. Below ground the gravity formula has no meaning.

## Why the bits fall

A push shows up between satellites only as they swing around, so what counts is the share of an orbit the window covers. Fifteen minutes is 32 to 79 percent of an inside orbit and 3 to 8 percent of an outside one.

Test: same pushes, same noise (500 km), same number of samples, only the window length changes.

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

Up to half an orbit the two layouts give the same answer at the same share. The loss comes from the short window, not from the distance or the slower speed. With the noise held at 500 km, watching the outside orbits for about 2.4 hours instead of 15 minutes brings the 5.3 bits back, with no extra propellant and fewer seeds per day.

The same thing works in our favor for forces the receiver leaves out:

```
largest phase-rate error after 15 min, rad/s     inside    outside
sunlight pressure only                           0.017     0.0003
plus drag at mean 500 km density                 0.45      0.0055
plus drag at high 500 km density                 2.7       0.03
```

Sunlight here pushes along +x, so the Sun sits on the -x side. The air is held still. Air that turns with the Earth would lower the two drag rows by about 3 percent inside and 6 percent outside.

## Not in the model: the Moon and the Sun

Tested 2026-12-29 (`experiments/orbit_tides.py`), outside orbits, 1 mm/s, 3 pushes, 2,000 trials. Over 15 minutes their tides add 2.5 to 4.8 mm/s, more than the push itself.

```
receiver                                        bits per seed
includes the tides, like the sender             6.3
leaves them out, both bodies on the start line  3.0
leaves them out, both at 90 degrees             4.4
leaves them out, Moon at 60, Sun at 150         6.3
has their strength 1 percent off                6.3
has their strength 10 percent off               5.9
```

The error is nearly the same for every pattern, but it does not cancel, because the decoder compares whole waveforms. So the 6.3 above holds only if both ends include the tides or neither end meets them. Not tested: bodies off the orbit plane in the bit runs, the Moon at its nearest, windows over 15 minutes. The bodies are held still at mean distance.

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
extra forces        a force names itself in force_id, parameters included, or no identity is given.
                    A named force of zero strength expands the same as no force but is still refused:
                    the check errs toward refusing
saved digests       the pinned inside digest is unchanged; an outside digest is pinned beside it
training data       seed_output_pairs.json and exercise_solutions.json are inside data. They now
                    say so, and their generator is pinned to inside so a rerun reproduces them
codebook results    a run on the outside orbits writes its own *_outside.json file. A rerun at another
                    trial count still replaces the file of its layout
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
- A better noise model, with smooth drift or a measured link, that takes the outside figure back down toward 3 bits.
- An error in the window test above. If the loss is not the short window, the reasoning here is wrong and should be redone.
