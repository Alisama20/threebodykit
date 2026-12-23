# threebodykit

[![CI](https://github.com/Alisama20/threebodykit/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/threebodykit/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/threebodykit)](https://pypi.org/project/threebodykit/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A small Python library for the circular restricted three-body problem: how a spacecraft, an asteroid or a stone moves between two large bodies, such as the Earth and the Moon.

- **Trajectories:** many at the same time, with a step that adapts to each one. They stop when they hit a body.
- **Lagrange points** and the Jacobi constant.
- **Periodic orbits** around the five points and around the Moon: nine families, or any orbit from a guess, with their stability.
- **Invariant manifolds:** the tubes of trajectories that leave an orbit, or arrive at it, without fuel.

It only needs NumPy and SciPy. The tests compare it with the [catalogue of periodic orbits](https://ssd.jpl.nasa.gov/tools/periodic_orbits.html) of the Jet Propulsion Laboratory.

<img width="820" alt="Two tubes of trajectories in the plane of the Earth and the Moon. One leaves a small orbit around L1 and the other arrives at it" src="docs/images/tubes.png">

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

## Families of periodic orbits

Each one is a sequence of orbits. Use it in a loop, or ask for an orbit with `find(period=...)` or `find(jacobi=...)`.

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

**The tubes** ([`tubes.py`](examples/tubes.py)) are the image at the top. A body inside a tube goes through the gate between the Earth and the Moon, and one outside turns back.

## Accuracy

Six orbits of the catalogue. The first state, the period and the Jacobi constant differ by less than 1e-12. The tests have eight more, from the other families:

| Orbit | Period | Stability index | JPL |
|---|---|---|---|
| Earth and Moon, halo L1, north | 2.7493 | 28.7010662 | 28.7010662 |
| Earth and Moon, halo L2, south | 1.5178 | 1.3367898 | 1.3367898 |
| Earth and Moon, Lyapunov L1 | 3.0499 | 630.6598361 | 630.6598361 |
| Earth and Moon, Lyapunov L2 | 3.5494 | 393.3831306 | 393.3831305 |
| Earth and Moon, distant retrograde | 3.0191 | 1.0000000 | 1.0000000 |
| Sun and Earth, halo L1, south | 3.0201 | 309.7350869 | 309.7350869 |

A thousand bodies for a month take 0.3 s. One by one, with the same method in SciPy, they take 12 s.

## Limits

- The two bodies move in circles. The real distance to the Moon changes by some 5 % each way, and the Sun also pulls. Real missions start from these orbits and then correct them.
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
