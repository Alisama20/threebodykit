# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [0.3.0] - 2027-01-01

### Added

- The real Earth, Moon and Sun from 1995 to 2049 (#10): `Sky`, with the ephemeris DE440 in a file of 320 kB inside the package, the shape of the Earth and of the Moon, and the light of the Sun.
- `Sky.propagate`: many trajectories at the same time, with dates in UTC.
- `Sky.follow`: a real trajectory without fuel that repeats an ideal periodic orbit, and `Sky.route`, the same from any states.
- `Route.keep`: the fuel to stay in that trajectory when the position and the velocity have errors.
- `Sky.burns`: the burns of a real spacecraft from its public trajectory.
- Benchmarks with the real flights of Artemis I, Artemis II and CAPSTONE, and two published studies.

## [0.2.0] - 2026-12-23

### Added

- More families of periodic orbits (#5): `System.vertical`, `System.axial`, `System.butterfly`, `System.short_period`, `System.long_period` and `System.prograde`.
- `System.periodic` finds orbits without a symmetry, such as the ones around L4 and L5, and it can start from any state of an orbit.
- An example with a gallery of the families.

### Changed

- The families are calculated in two thirds of the time.

### Fixed

- `System.periodic` ignored y, vx and vz of the guess (#7). A state away from the plane y = 0 gave another orbit, or none.

## [0.1.0] - 2026-12-23

### Added

- A package for the circular restricted three-body problem (#4): `System`, with `EARTH_MOON`, `SUN_EARTH` and `SUN_JUPITER`, or any other mass ratio.
- `System.propagate`: many trajectories at the same time, with a step that adapts to each one.
- The Lagrange points and the Jacobi constant.
- `System.lyapunov`, `System.halo` and `System.retrograde`: families of periodic orbits. `Family.find` gives the one with some period or Jacobi constant.
- `System.periodic`: the periodic orbit closest to a guess.
- `PeriodicOrbit`: the stability of an orbit and its invariant manifolds.
- Examples: the tubes around L1, halo orbits, a free return around the Moon, and where a stone close to the Moon ends up.

### Fixed

- The Moon also moves the Earth (#1). A rocket ended up to 65 000 km from the right place after 12 days.
- The masses, the distance and the period of the Moon agree with each other (#2). The Earth was 0.8 % too heavy.
- The trajectories stop at the surface of the bodies (#3).

### Changed

- The license is MIT. It was GPL-2.0.
- NumPy and SciPy are the only dependencies. Numba is not needed.

### Removed

- The programs of the coursework. They are in the tag [`coursework`](https://github.com/Alisama20/threebodykit/tree/coursework).

[0.3.0]: https://github.com/Alisama20/threebodykit/releases/tag/v0.3.0
[0.2.0]: https://github.com/Alisama20/threebodykit/releases/tag/v0.2.0
[0.1.0]: https://github.com/Alisama20/threebodykit/releases/tag/v0.1.0
