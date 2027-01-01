# threebodykit

[![CI](https://github.com/Alisama20/threebodykit/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/threebodykit/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/threebodykit)](https://pypi.org/project/threebodykit/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A small Python library for how a spacecraft, an asteroid or a stone moves between two large bodies, such as the Earth and the Moon.

- **The real Earth, Moon and Sun:** trajectories with dates in UTC, from 1995 to 2049. Nothing else to download.
- **Orbits that stay there:** the orbit of the Gateway station for a year with the real Moon, and the fuel that it needs.
- **Burns of real spacecraft:** when they used their engines, and how much, from their public trajectories.
- **Periodic orbits** around the Lagrange points and around the Moon: nine families, or any orbit from a guess, with their stability.
- **Invariant manifolds:** the tubes of trajectories that leave an orbit, or arrive at it, without fuel.

It only needs NumPy and SciPy. The tests compare it with real flights and with the [catalogue of periodic orbits](https://ssd.jpl.nasa.gov/tools/periodic_orbits.html) of the Jet Propulsion Laboratory.

<img width="900" alt="Artemis II around the Moon, the real path and the calculated one. Burns of Artemis I, published and found in its trajectory" src="docs/images/artemis.png">

*Left: Artemis II in April 2026, from one state after it left the Earth. A week later the calculated ship is still within 300 km of the real path, and it does not have the small burns of the real one. With a Moon that goes around in a circle, it never arrives. Right: the engines of Artemis I, found in its public trajectory, against the burns that the European Space Agency published.*

## Installation

```bash
pip install threebodykit
```

## Quick start

An orbit around L2, similar to the one planned for the Gateway station:

```python
from threebodykit import EARTH_MOON

EARTH_MOON.points["L2"][0]  # 1.1557, from the centre of mass

orbit = EARTH_MOON.halo("L2", north=False).find(period=1.5)
orbit.period * EARTH_MOON.time / 86400  # 6.51 days
orbit.jacobi  # 3.0473
orbit.stability  # 1.30, and 1 is stable

path = orbit.trajectory()
path.states  # 500 rows of x, y, z, vx, vy, vz
```

The distance between the bodies is 1, and they go around in a time of $`2\pi`$. `length`, `time` and `speed` change to km, s and km/s. The axes rotate with the bodies: the Earth is always at $`x = -\mu`$ and the Moon at $`x = 1 - \mu`$, where $`\mu`$ is `ratio`, the mass of the Moon over the total.

A hundred rockets that leave the Earth with different speeds:

```python
import numpy as np

rockets = np.zeros((100, 6))
rockets[:, 1] = EARTH_MOON.radii[0] / EARTH_MOON.length  # on the ground
rockets[:, 4] = np.linspace(11.0, 11.3, 100) / EARTH_MOON.speed  # upwards
rockets = EARTH_MOON.to_rotating(rockets, 0.0, centre="primary")

run = EARTH_MOON.propagate(rockets, time=30 * 86400 / EARTH_MOON.time)
run.hit  # 1 if it fell on the Earth, 2 on the Moon, 0 if it is still in space
fixed = run.inertial(centre="primary")  # the paths in axes that do not rotate
```

The trajectories that leave a small orbit around L1 towards the Earth:

```python
gate = EARTH_MOON.lyapunov("L1").find(jacobi=3.165)
tube = gate.manifold(time=4.0, count=50, side=-1)
tube.states  # 500 times, 50 trajectories, 6 components
```

`SUN_EARTH` and `SUN_JUPITER` are also there, and `System(0.3)` is any other pair of masses. `System.periodic` finds the periodic orbit closest to a guess:

```python
from threebodykit import System

pair = System(0.012277471)
orbit = pair.periodic([0.994, 0, 0, 0, -2.0, 0], period=17.0)
orbit.period  # 17.06
```

## With the real Moon and Sun

`Sky` has their real positions. States are in km and km/s from the centre of the Earth, and dates in UTC. This is Artemis II on its way to the Moon:

```python
from threebodykit import Sky

sky = Sky()
ship = [-94843.5, -161874.6, -89234.2, -0.3379, -1.2392, -0.6753]
flight = sky.propagate(ship, "2026-04-04T00:18:51", days=6.5)
date, distance = flight.closest("moon")  # 2026-04-06 23:02, at 8312 km from its centre
```

The real ship passed at 8283 km, four minutes earlier, after a few small burns. A thousand ships take one second.

**From an ideal orbit to a real one.** `follow` finds a trajectory that repeats it without fuel:

```python
orbit = EARTH_MOON.halo("L2", north=False).find(period=1.5)
route = sky.follow(orbit, "2027-03-01", turns=56)
route.dates[-1]  # 2028-02-29, a year later
path = route.flight()
```

**How much fuel it needs.** Nobody knows exactly where a spacecraft is, so it has to correct its way. `keep` simulates it a thousand times:

```python
burns = range(0, len(route.dates), 11)  # one in each turn, far from the Moon
fuel = route.keep(burns, position_error=3, speed_error=0.03)  # km and m/s
fuel.per_year.mean()  # 2.4 m/s
```

**What a real ship did.** `burns` only needs its states every some minutes or hours, as the ones that [Horizons](https://ssd.jpl.nasa.gov/horizons/) has for many missions:

```python
found = sky.burns(path.dates, path.states)
found.dates, found.sizes  # none here, because this route has no burns
```

<img width="900" alt="The orbit of the Gateway station for a year, from the side and from the Earth, and the fuel to stay there, simulated and of the ship CAPSTONE" src="docs/images/gateway.png">

*Left: a year in the orbit of the Gateway station, in axes that follow the Moon. Right: the fuel to stay there. The black lines are the burns that `burns` finds in the trajectory of CAPSTONE, a real ship of 25 kg in that orbit, and the colours are simulated. The bands have 90 % of the missions.*

## Families of periodic orbits

These are ideal: the Moon goes around in a circle. Each family is a sequence of orbits. Use it in a loop, or ask for an orbit with `find(period=...)` or `find(jacobi=...)`.

| Family | Orbits |
|---|---|
| `lyapunov("L1")` | in the plane, around L1, L2 or L3 |
| `halo("L1")` | out of the plane, around L1, L2 or L3 |
| `vertical("L1")` | up and down, around any of the five points |
| `axial("L1")` | between the ones of Lyapunov and the vertical ones |
| `butterfly()` | with two wings, one on each side of the Moon |
| `short_period("L4")`, `long_period("L4")` | in the plane, around L4 or L5 |
| `prograde()`, `retrograde()` | around the Moon, in its direction or against it |

<img width="860" alt="Eight families of periodic orbits in space: Lyapunov, halo, vertical, axial, butterfly, distant retrograde, and the ones of L4" src="docs/images/families.png">

## Examples

The picture above is [`families.py`](examples/families.py).

**Halo orbits** ([`halo.py`](examples/halo.py)). They start close to a Lagrange point and approach the Moon. The ones close to the point are unstable: an error grows a thousand times in each turn. The red one, of the Gateway station, is almost stable:

<img width="860" alt="Halo orbits around L1 and L2 in space, and their stability index with their period" src="docs/images/halo.png">

**A free return** ([`free_return.py`](examples/free_return.py)). The ship goes around the Moon and comes back to the Earth without its engine, as in Apollo 13. In the axes that rotate with the Moon, the way back is the mirror image of the way out:

<img width="640" alt="A ship that goes around the Moon and comes back, in axes that rotate with the Moon and in fixed axes" src="docs/images/free_return.gif">

**Where a stone ends up** ([`fates.py`](examples/fates.py)). Each point is the start of a stone close to the Moon. The picture has 100 000 trajectories and takes less than a minute:

<img width="560" alt="Map around the Moon with the end of each stone: it hits the Moon, goes towards the Earth or goes away. The regions are spirals" src="docs/images/fates.png">

**The tubes** ([`tubes.py`](examples/tubes.py)). One leaves a small orbit around L1 and the other arrives at it. A body inside a tube goes through the gate between the Earth and the Moon, and one outside turns back:

<img width="820" alt="Two tubes of trajectories in the plane of the Earth and the Moon. One leaves a small orbit around L1 and the other arrives at it" src="docs/images/tubes.png">

## Accuracy

Against real flights. The programs are in [`benchmarks`](benchmarks):

| | This package | Published |
|---|---|---|
| Artemis I: burn that left the distant orbit [1] | 138.51 m/s | 138.48 m/s |
| Artemis I: second pass by the Moon [1] | 292.8 m/s | 293.0 m/s |
| Artemis I: the 18 burns of the list, from 0.02 to 293 m/s [1] | all found, the median difference is 0.1 % | |
| Artemis I: the time of each burn, from states every 10 minutes [1] | 17 of 18 within 3 seconds | |
| Artemis II: height over the Moon, from a state four days before [2] | 6599 km | 6546 km |
| Artemis II: farthest distance from the Earth [2] | 413 197 km | 413 143 km |
| Gateway orbit: fuel for a year, with errors of 10 km and 10 cm/s [3] | 2.7 m/s | 1.9 m/s |
| Halo orbits of L2 that do not exist with the real Moon [4] | most from 8.75 to 11 days | 8.6 to 11 days |

In the fuel, the study controls one number of the state and this package all of it. It is 1.3 to 1.4 times more, and the ship usually stays within 100 km of its route. CAPSTONE needed 5.8 m/s in a year, and the study has no data of a real ship.

<img width="720" alt="Number of dates with a real trajectory for each period of the ideal halo orbit. From 8.6 to 11 days there are almost none" src="docs/images/lost_halos.png">

*Each bar is an ideal halo orbit, tried from three dates. Around a third of a month, most of them cannot be repeated even 12 times with the real Moon.*

Against the catalogue. Six orbits of the catalogue. The first state, the period and the Jacobi constant differ by less than 1e-12. The tests have eight more, from the other families:

| Orbit | Period | Stability index | JPL |
|---|---|---|---|
| Earth and Moon, halo L1, north | 2.7493 | 28.7010662 | 28.7010662 |
| Earth and Moon, halo L2, south | 1.5178 | 1.3367898 | 1.3367898 |
| Earth and Moon, Lyapunov L1 | 3.0499 | 630.6598361 | 630.6598361 |
| Earth and Moon, Lyapunov L2 | 3.5494 | 393.3831306 | 393.3831305 |
| Earth and Moon, distant retrograde | 3.0191 | 1.0000000 | 1.0000000 |
| Sun and Earth, halo L1, south | 3.0201 | 309.7350869 | 309.7350869 |

A thousand bodies for a month take 0.3 s. One by one, with the same method in SciPy, they take 12 s.

1. European Space Agency, [Artemis I short mission overview](https://blogs.esa.int/orion/?p=12529) (2022), with the values after the flight.
2. Jet Propulsion Laboratory, [Horizons](https://ssd.jpl.nasa.gov/horizons/), trajectories of Artemis I, Artemis II and CAPSTONE.
3. D. C. Davis et al., [Orbit maintenance and navigation of human spacecraft at cislunar near rectilinear halo orbits](https://engineering.purdue.edu/people/kathleen.howell.1/Publications/Conferences/2017_AAS_DavBhaHowJanWhiClaGuzZimBar.pdf), AAS 17-269 (2017).
4. B. Park and K. C. Howell, [Characterizing transition-challenging regions leveraging the elliptic restricted three-body problem: L2 halo orbits](https://doi.org/10.2514/6.2024-1455), AIAA SciTech (2024).

## Limits

- The families of periodic orbits, `propagate` of a `System` and the manifolds are for bodies that move in circles. `Sky.follow` takes an orbit from there to the real Moon.
- `Sky` has the Earth, the Moon and the Sun, the main shape of the Earth and of the Moon, and the light of the Sun. There is no air, and low orbits around the Moon need more details of its shape.
- `burns` does not see a small burn close to the Moon, or in the same step where two trajectories were joined. It also finds other changes, such as the ones of small thrusters.
- `keep` is for small errors. It does not include a burn that fails.
- The butterfly orbits are not found if the second body is ten thousand times lighter than the first, as the Earth and the Sun.
- Low prograde, dragonfly and resonant orbits have no family yet. `periodic` finds them from a guess.
- A body with radius zero is a point. A trajectory that falls straight to it raises an error.

[How it works](docs/method.md) explains the equations and how the orbits are found.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md). The original coursework is in the tag [`coursework`](https://github.com/Alisama20/threebodykit/tree/coursework).

## Author

**A. S. Amari Rabah**

Project began as part of the coursework for *Computational Physics* — Bachelor's Degree in Physics, University of Granada, Spain.

## License

[MIT](LICENSE)
