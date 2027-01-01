"""The real Earth, Moon and Sun, and the motion of a spacecraft between them."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from itertools import pairwise
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import solveh_banded

from threebodykit._integrate import Array, integrate

if TYPE_CHECKING:
    from threebodykit.orbits import PeriodicOrbit
    from threebodykit.system import System

__all__ = ["Burns", "Flight", "Fuel", "Route", "Sky"]

Body = Literal["earth", "moon", "sun"]
Dates = NDArray[np.datetime64]

# Units of the calculation: the mean distance to the Moon, in km, and the day.
_LENGTH, _DAY = 384400.0, 86400.0
_SPEED = _LENGTH / _DAY
_SCALE = np.r_[np.full(3, _LENGTH), np.full(3, _SPEED)]
# Mass times the constant of gravity, in km^3/s^2, from the ephemeris DE440.
_EARTH, _MOON, _SUN = (
    mass * _DAY**2 / _LENGTH**3 for mass in (398600.435507, 4902.800118, 132712440041.279)
)
_SHARE = _MOON / (_EARTH + _MOON)
_ENDS = np.array([0.0, 1.0])
_RADII = (6378.1366 / _LENGTH, 1737.4 / _LENGTH)
# The Earth and the Moon are flat at the poles, and the Moon is also longer towards the Earth.
_FLAT_EARTH, _FLAT_MOON, _LONG_MOON = 1.08263e-3, 2.0321e-4, 2.2382e-5
_POLE_EARTH = np.array([0.0, 0.0, 1.0])
_POLE_MOON = np.array([0.0, -np.sin(np.radians(23.4393)), np.cos(np.radians(23.4393))])
# Push of the light of the Sun at the distance of the Earth: 4.5395e-6 N/m^2.
_LIGHT = 4.5395e-6 * 1e-3 * _DAY**2 / _LENGTH * (149597870.7 / _LENGTH) ** 2

# The polynomials of each body, from tools/make_ephemeris.py: days of each one and last digit.
_FIRST, _LAST = -1827.5, 18263.5
_SERIES = {"moon": (8, 2e-4), "sun": (32, 0.1)}
_EPOCH = np.datetime64("2000-01-01T12:00:00.000000")
# Seconds between the clocks of the Earth and the time of the ephemeris, from each date.
_LEAPS = (
    np.array(
        [
            "1990-01",
            "1996-01",
            "1997-07",
            "1999-01",
            "2006-01",
            "2009-01",
            "2012-07",
            "2015-07",
            "2017-01",
        ],
        dtype="datetime64[us]",
    ),
    np.array([29, 30, 31, 32, 33, 34, 35, 36, 37]) + 32.184,
)


@dataclass(frozen=True)
class Flight:
    """Motion of one or several spacecraft with the real Earth, Moon and Sun.

    Attributes
    ----------
    sky
        Where they move.
    dates
        Date of each frame, in UTC.
    states
        Positions in km and velocities in km/s along the last axis, from the centre of the Earth,
        in the axes of the ICRF: z to the north pole, and x to the point of the equinox. The first
        axis is the time and, if there are several spacecraft, the second one is the spacecraft.
        They are NaN after one stops.
    last
        Last state of each one.
    hit
        What stopped each one: 1 if it hit the Earth, 2 if it hit the Moon, and 0 if it got to the
        end.
    """

    sky: Sky
    dates: Dates
    states: Array
    last: Array
    hit: NDArray[np.intp]

    def about(self, body: Body) -> Array:
        """States from the centre of the Earth, of the Moon or of the Sun."""
        centre = self.sky.states(body, self.dates)
        return self.states - centre.reshape(-1, *[1] * (self.states.ndim - 2), 6)

    def closest(self, body: Body) -> tuple[Dates, Array]:
        """Date when each spacecraft is closest to a body, and distance to its centre in km."""
        states = self.about(body)
        several = states.reshape(len(states), -1, 6)
        seconds = (self.dates - self.dates[0]) / np.timedelta64(1, "s")
        when, distance = np.empty(several.shape[1]), np.empty(several.shape[1])
        for k in range(several.shape[1]):
            row = int(np.nanargmin(np.linalg.norm(several[:, k, :3], axis=1)))
            around = slice(max(row - 1, 0), row + 2)
            when[k], distance[k] = _lowest(seconds[around], several[around, k])
        dates = self.dates[0] + np.rint(when * 1e6).astype("timedelta64[us]")
        shape = self.states.shape[1:-1]
        return dates.reshape(shape), distance.reshape(shape)

    def rotating(self, system: System | None = None) -> Array:
        """States in the axes and the units of a :class:`System`, which turn with the bodies.

        Parameters
        ----------
        system
            ``EARTH_MOON`` (default) or ``SUN_EARTH``. The distance between the bodies is always
            one, although the real one changes.
        """
        axes = _axes(self.sky, _days(self.dates), system)
        states = np.moveaxis(self.states / _SCALE, -1, 0)
        return np.moveaxis(axes.turn(states), 0, -1)


class Burns(NamedTuple):
    """Burns of the engine of a real spacecraft, found in its trajectory.

    Attributes
    ----------
    dates
        Date of each one, in UTC.
    changes
        Change of the velocity, in m/s, with the components along the last axis.
    area
        Area over mass that explains the push of the light, in m^2/kg.
    noise
        Change of the speed, in m/s, that is normal between two points without a burn.
    joins
        Dates where the trajectory jumps without a burn, because its authors joined two of them.
    """

    dates: Dates
    changes: Array
    area: float
    noise: float
    joins: Dates

    @property
    def sizes(self) -> Array:
        """Size of each burn, in m/s."""
        return np.asarray(np.linalg.norm(self.changes, axis=-1))


class Fuel(NamedTuple):
    """Simulated fuel to stay on a route.

    Attributes
    ----------
    dates
        Date of each burn, in UTC.
    burns
        Size of each one in m/s, as (mission, burn).
    per_year
        Fuel of each mission, in m/s per year.
    distances
        Distance to the route at each burn in km, as (mission, burn).
    """

    dates: Dates
    burns: Array
    per_year: Array
    distances: Array


@dataclass(frozen=True)
class Route:
    """Trajectory without fuel that goes close to some states.

    Attributes
    ----------
    sky
        Where it is.
    dates
        Dates of its points, in UTC.
    states
        State of each point, in km and km/s from the centre of the Earth.
    jumps
        Jumps of the speed at the points between the first and the last, in m/s. They are the
        error of the solution.
    """

    sky: Sky
    dates: Dates
    states: Array
    jumps: Array
    _matrices: Array

    def flight(self, frames: int = 20) -> Flight:
        """Trajectory with some frames between each two points."""
        days = _days(self.dates)
        found = _arcs(self.sky, self.states / _SCALE, days, np.linspace(0, 1, frames + 1))[0]
        states = np.concatenate([found[:-1].transpose(1, 0, 2).reshape(-1, 6), found[-1, -1:]])
        parts = days[:-1, None] + np.diff(days)[:, None] * np.linspace(0, 1, frames + 1)[:-1]
        dates = _dates(np.r_[parts.ravel(), days[-1]])
        return Flight(self.sky, dates, states * _SCALE, states[-1] * _SCALE, np.zeros((), np.intp))

    def keep(
        self,
        burns: ArrayLike,
        position_error: float,
        speed_error: float,
        burn_error: float = 0.02,
        smallest: float = 0.0,
        missions: int = 1000,
        seed: int | None = None,
    ) -> Fuel:
        """Simulate the fuel that keeps a spacecraft close to the route.

        Nobody knows exactly where a spacecraft is, and an error grows in an unstable orbit. At
        each burn, the engine corrects the part of the measured error that grows, with the least
        fuel. The errors are small, so they follow linear equations.

        Parameters
        ----------
        burns
            Numbers of the points of the route where there is a burn.
        position_error, speed_error
            Error of the measured position, in km, and velocity, in m/s, of each component before
            each burn. It is one standard deviation.
        burn_error
            Error of each component of a burn, over its size.
        smallest
            Burns smaller than this one, in m/s, are not done.
        missions
            Number of simulated missions.
        seed
            Seed of the random numbers.
        """
        points = np.unique(np.asarray(burns, dtype=np.intp))
        if len(points) < 2 or points[0] < 0 or points[-1] >= len(self.dates):
            raise ValueError(f"burns must be two or more points from 0 to {len(self.dates) - 1}")
        if min(position_error, speed_error, burn_error, smallest) < 0:
            raise ValueError("the errors and the smallest burn cannot be negative")
        steps = [_product(self._matrices[a:b]) for a, b in pairwise(points)]
        gains = _gains(steps)
        random = np.random.default_rng(seed)
        noise = np.r_[np.full(3, position_error / _LENGTH), np.full(3, speed_error / _SPEED / 1e3)]
        errors = noise * random.standard_normal((missions, 6))
        sizes = np.zeros((missions, len(steps)))
        distances = np.zeros_like(sizes)
        for k, (step, gain) in enumerate(zip(steps, gains, strict=True)):
            distances[:, k] = np.linalg.norm(errors[:, :3], axis=1) * _LENGTH
            wanted = -(errors + noise * random.standard_normal(errors.shape)) @ gain.T
            size = np.linalg.norm(wanted, axis=1)
            wanted *= (size * _SPEED * 1e3 >= smallest)[:, None]
            sizes[:, k] = np.linalg.norm(wanted, axis=1) * _SPEED * 1e3
            wrong = burn_error * size[:, None] * random.standard_normal(wanted.shape)
            errors[:, 3:] += wanted + np.where(sizes[:, k, None] > 0, wrong, 0)
            errors = errors @ step.T
        years = (_days(self.dates[points[-1:]]) - _days(self.dates[points[:1]])) / 365.25
        return Fuel(self.dates[points[:-1]], sizes, sizes.sum(1) / years, distances)


@dataclass(frozen=True)
class Sky:
    """The real Earth, Moon and Sun, from 1995 to 2050, and the motion of a spacecraft.

    The positions come from the ephemeris DE440 of the Jet Propulsion Laboratory. A spacecraft
    also feels the shape of the Earth and of the Moon, and the light of the Sun.

    Parameters
    ----------
    area
        Area that gets the light of the Sun over the mass of the spacecraft, in m^2/kg. Multiply
        it by two for a mirror. It is usually from 0.005 to 0.05.

    Examples
    --------
    Artemis II goes around the Moon, from its state some hours after it left the Earth:

    >>> from threebodykit import Sky
    >>> state = [-94843.5, -161874.6, -89234.2, -0.3379, -1.2392, -0.6753]
    >>> flight = Sky().propagate(state, "2026-04-04T00:18:51", days=6.5)
    >>> date, distance = flight.closest("moon")
    >>> print(date.astype("datetime64[h]"), round(float(distance) / 100))
    2026-04-06T23 83
    """

    area: float = 0.0

    def states(self, body: Body, dates: ArrayLike | str) -> Array:
        """Position of a body in km and its velocity in km/s, from the centre of the Earth.

        Parameters
        ----------
        body
            ``"moon"``, ``"sun"`` or ``"earth"``, which is always at zero.
        dates
            Dates in UTC, such as ``"2026-04-06T23:00"``.
        """
        days = _days(dates)
        if body == "earth":
            return np.zeros((*days.shape, 6))
        if body not in ("moon", "sun"):
            raise ValueError(f"body must be earth, moon or sun, got {body}")
        flat = days.ravel()
        found = np.concatenate([_position(body, flat), _velocity(body, flat)])
        return np.asarray((found.T * _SCALE).reshape(*days.shape, 6))

    def propagate(
        self,
        states: ArrayLike,
        start: str | np.datetime64,
        days: float,
        frames: int = 500,
        *,
        centre: Body = "earth",
        tolerance: float = 1e-12,
    ) -> Flight:
        """Follow the motion of one or several spacecraft without their engines.

        Parameters
        ----------
        states
            First positions in km and velocities in km/s along the last axis, in the axes of the
            ICRF. Each row is a spacecraft.
        start
            Date of these states, in UTC.
        days
            Time to follow them. If it is negative, they go back in time.
        frames
            Number of states to save, with uniform times and both ends.
        centre
            Body at the origin of the first states.
        tolerance
            Largest error of each step.
        """
        first = np.asarray(states, dtype=np.float64)
        if first.ndim not in (1, 2) or first.shape[-1] != 6:
            raise ValueError(f"a state has six components, got an array of shape {first.shape}")
        if frames < 2:
            raise ValueError(f"frames must be two or more, got {frames}")
        begin = _days(start)
        times = np.linspace(0, days, frames)
        _check(begin + times[[0, -1]])
        several = (np.atleast_2d(first) + self.states(centre, start)) / _SCALE
        y = np.concatenate(
            [several.T, np.full((1, len(several)), begin), np.ones((1, len(several)))]
        )
        if np.any(_heights(y) <= 0):
            raise ValueError("a spacecraft starts inside the Earth or the Moon")
        found, last, _, border = integrate(self._slope, y, times, tolerance, _heights)
        saved, final = found[:, :6].transpose(0, 2, 1) * _SCALE, last[:6].T * _SCALE
        if first.ndim == 1:
            saved, final, border = saved[:, 0], final[0], border[0]
        return Flight(self, _dates(begin + times), saved, final, border + 1)

    def follow(
        self,
        orbit: PeriodicOrbit,
        start: str | np.datetime64,
        turns: int,
        points: int = 11,
    ) -> Route:
        """Find a real trajectory that repeats a periodic orbit some turns, without fuel.

        Parameters
        ----------
        orbit
            Orbit of ``EARTH_MOON`` or ``SUN_EARTH``.
        start
            Date of the first point, in UTC. It is the one farthest from the second body.
        turns
            Number of turns.
        points
            Points of the route in each turn.
        """
        system = orbit.system
        path = orbit.trajectory(20 * points + 1)
        far = int(np.argmax(system.distances(path.states[:-1])[1]))
        order = (far + 20 * np.arange(turns * points + 1)) % (20 * points)
        # The bodies turn faster when they are closer, so each point comes at its angle.
        angles = orbit.period / points * np.arange(turns * points + 1)
        begin, length = _days(start), angles[-1] * system.time / _DAY
        grid = begin + np.linspace(0, 1.05 * length + 3, int(8 * length) + 50)
        _check(grid[[0, -1]])
        turning = _axes(self, grid, system).turning
        days = np.interp(angles, cumulative_trapezoid(turning, grid, initial=0), grid)
        guess = _axes(self, days, system).back(path.states[order].T).T
        return self._solve(days, guess, system)

    def route(self, dates: ArrayLike, states: ArrayLike, *, centre: Body = "earth") -> Route:
        """Find a trajectory without fuel close to some states, such as the ones of a flight.

        The dates of the points can change a little too.

        Parameters
        ----------
        dates
            Dates of the states, in UTC. Some hours or days between them are enough.
        states
            Positions in km and velocities in km/s, one row for each date.
        centre
            Body at their origin.
        """
        days, several = _track(self, dates, states, centre)
        return self._solve(days, several, _system(None))

    def burns(
        self,
        dates: ArrayLike,
        states: ArrayLike,
        *,
        centre: Body = "earth",
        smallest: float = 0.01,
    ) -> Burns:
        """Find when a real spacecraft used its engine, and how much, from its trajectory.

        Each state is followed until the date of the next one. If the real velocity there is
        another one, the engine was on.

        Parameters
        ----------
        dates
            Dates of the states, in UTC. Steps from some minutes to one hour are good.
        states
            Positions in km and velocities in km/s, one row for each date.
        centre
            Body at their origin.
        smallest
            Changes of the speed below this one, in m/s, are ignored.
        """
        days, several = _track(self, dates, states, centre)
        last = _arcs(self, several, days, _ENDS, matrices=False)[0][-1]
        change = several[1:] - last
        spans = np.diff(days)
        # The light pushes all the time in a known direction, so its effect is easy to find.
        middle = (days[1:] + days[:-1]) / 2
        away = several[:-1, :3].T - _position("sun", middle)
        push = (_LIGHT * _cube(away) * spans).T
        weights = np.einsum("ij,ij->i", change[:, 3:], push) / np.einsum("ij,ij->i", push, push)
        area = float(np.median(weights))
        change[:, 3:] -= area * push
        change[:, :3] -= area * push * spans[:, None] / 2
        speed = np.linalg.norm(change[:, 3:], axis=1) * _SPEED * 1e3
        noise = float(np.median(speed))
        # Close to the Moon, the small details of its shape, which are not here, look like burns.
        shape = np.linalg.norm(_shape(several[:, :3].T, _position("moon", days)), axis=0)
        unsure = np.maximum(shape[1:], shape[:-1]) * spans * _SPEED * 1e3
        # A burn inside a step moves the spacecraft less than its new speed during the whole step.
        moved = np.linalg.norm(change[:, :3], axis=1) * _LENGTH * 1e3
        joins = moved > 1.2 * (speed + unsure + 10 * noise) * spans * _DAY + 20
        found = np.flatnonzero((speed > np.maximum(smallest, 10 * noise) + unsure) & ~joins)
        groups = np.split(found, np.flatnonzero(np.diff(found) > 2) + 1) if len(found) else []
        when, changes = self._meet(
            several, days, [(int(group[0]), int(group[-1]) + 1) for group in groups], area
        )
        return Burns(
            _dates(when),
            changes * _SPEED * 1e3,
            self.area + area,
            noise,
            _dates(days[1:][joins]),
        )

    def _meet(
        self, states: Array, days: Array, pairs: list[tuple[int, int]], area: float
    ) -> tuple[Array, Array]:
        """Day and change of velocity of the burn between each two states.

        The trajectory before a burn goes forward and the one after it goes back. They are
        closest when the burn is.
        """
        if not pairs:
            return np.empty(0), np.empty((0, 3))
        first, last = np.array(pairs).T
        spans, sky = days[last] - days[first], Sky(self.area + area)
        parts = np.linspace(0, 1, 401)
        ahead = np.concatenate([states[first].T, days[None, first], spans[None]])
        back = np.concatenate([states[last].T, days[None, last], -spans[None]])
        before = integrate(sky._slope, ahead, parts, 1e-12)[0][:, :6]
        after = integrate(sky._slope, back, parts, 1e-12)[0][::-1, :6]
        gap = after - before
        row = np.argmin(np.linalg.norm(gap[:, :3], axis=1), axis=0)
        each = np.arange(len(pairs))
        return days[first] + parts[row] * spans, gap[row, 3:, each]

    def _solve(self, days: Array, guess: Array, system: System) -> Route:
        """Change some states and their dates until each one gets to the next one.

        There are six equations for each arc and seven unknowns for each point. From all the
        solutions, each step of the method of Newton takes the one with the smallest change.
        """
        # The sizes of the motion close to the second body make the changes comparable.
        time, size = system.time / _DAY, system.length / _LENGTH * np.cbrt(system.ratio / 3)
        weight = np.r_[np.full(3, 1 / size), np.full(3, time / size)]
        every = np.r_[weight, 1 / time]
        points = np.column_stack([guess, days])
        change, before, fine, damping = np.zeros_like(points), np.inf, 1e-7, 1e-4
        parts: tuple[Array, Array, Array] | None = None
        for _ in range(60):
            new, error = points + change, np.inf
            if np.all(np.diff(new[:, 6]) > 0):
                with contextlib.suppress(FloatingPointError):
                    found, matrices = _arcs(self, new[:, :6], new[:, 6], _ENDS, tolerance=fine)
                    wrong = (found[-1] - new[1:, :6]) * weight
                    error = float(np.sqrt(np.mean(np.sum(wrong**2, axis=1))))
            if error < before:
                points, before, damping = new, error, damping / 10
                fine = min(max(1e-4 * error, 1e-12), 1e-7)
                if error < 1e-9:
                    jumps = np.linalg.norm((found[-1] - points[1:, :6])[:-1, 3:], axis=1)
                    dates, states = _dates(points[:, 6]), points[:, :6] * _SCALE
                    return Route(self, dates, states, jumps * _SPEED * 1e3, matrices[..., :6])
                end = self._slope(np.r_[found[-1].T, points[None, 1:, 6], np.ones((1, len(wrong)))])
                first, second = matrices.copy(), np.zeros_like(matrices)
                first[..., 6] -= end[:6].T
                first[0, :, 6] = 0  # the first date does not change
                second[:, range(6), range(6)] = -1
                second[..., 6] = end[:6].T
                scale = weight[:, None] / every
                parts = scale * first, scale * second, wrong
            else:
                damping *= 5
            if parts is None or damping > 1e6:
                break
            change = _smallest_change(*parts, damping) / every
        raise ValueError(
            "there is no trajectory without fuel close to those states; try fewer turns, other "
            "dates or another orbit"
        )

    def _slope(self, y: Array) -> Array:
        """Change of the states with time. The last two rows are the day and its speed."""
        days, place = y[6], y[:3]
        moon = _position("moon", days)
        sun = _sun(days, moon)
        pull = -_EARTH * _cube(place)
        pull -= _MOON * (_cube(place - moon) + _cube(moon))
        away = place - sun
        pull -= _SUN * (_cube(away) + _cube(sun)) - self.area * _LIGHT * _cube(away)
        pull += _shape(place, moon)
        result = np.empty_like(y)
        result[:3], result[3:6], result[6], result[7] = y[3:6], pull, 1.0, 0.0
        return np.asarray(result * y[7])

    def _variations(self, y: Array) -> Array:
        """Change of the states, and of their derivatives with the first state and its date."""
        result = np.empty_like(y)
        result[:8] = self._slope(y[:8])
        days, place = y[6], y[:3]
        moon, speed = _position("moon", days), _velocity("moon", days)
        sun = _sun(days, moon)
        tensor = -_EARTH * _spread(place)
        ahead = np.zeros_like(place)
        for mass, centre, motion in ((_MOON, moon, speed), (_SUN, sun, _velocity("sun", days))):
            near = mass * _spread(place - centre)
            tensor -= near
            ahead += np.einsum("ijn,jn->in", near - mass * _spread(centre), motion)
        # The derivatives of the small terms are differences.
        small, step = _shape(place, moon), 1e-6
        for k in range(3):
            moved = place.copy()
            moved[k] += step
            column = (_shape(moved, moon) - small) / step
            tensor[:, k] += column
            ahead -= column * speed[k]
        matrix, change = y[8:].reshape(6, 7, -1), result[8:].reshape(6, 7, -1)
        change[:3] = matrix[3:]
        change[3:] = np.einsum("ijn,jkn->ikn", tensor, matrix[:3])
        change[3:, 6] += ahead
        change *= y[7]
        return result


class _Axes(NamedTuple):
    """Axes that turn with two bodies, with the distance between them as the unit."""

    origin: Array  # 6 rows
    base: Array  # the axes as rows, as (axis, component, time)
    distance: Array
    growth: Array
    turning: Array  # angle in a day

    def turn(self, states: Array) -> Array:
        """States in these axes, from the ones from the Earth. The first axis is the component."""
        extra = (None,) * (states.ndim - 2)
        origin, base = self.origin[(..., *extra)], self.base[(..., *extra)]
        distance, growth = self.distance[(..., *extra)], self.growth[(..., *extra)]
        turning = self.turning[(..., *extra)]
        place = np.einsum("ij...,j...->i...", base, states[:3] - origin[:3]) / distance
        speed = np.einsum("ij...,j...->i...", base, states[3:] - origin[3:]) / distance
        speed = (speed - growth / distance * place) / turning
        speed[0] += place[1]
        speed[1] -= place[0]
        return np.concatenate([place, speed])

    def back(self, states: Array) -> Array:
        """Inverse of :meth:`turn`."""
        place, speed = states[:3], states[3:].copy()
        speed[0] -= place[1]
        speed[1] += place[0]
        speed = self.distance * self.turning * speed + self.growth * place
        both = (self.distance * place, speed)
        turned = [np.einsum("ijn,in->jn", self.base, part) for part in both]
        return np.asarray(np.concatenate(turned) + self.origin)


def _axes(sky: Sky, days: Array, system: System | None) -> _Axes:
    """Axes of the Earth and the Moon, or of the Sun and both of them."""
    system = _system(system)
    if system.ratio > 1e-3:
        first = np.zeros((6, len(days)))
        second = np.concatenate([_position("moon", days), _velocity("moon", days)])
    else:
        first = np.concatenate([_position("sun", days), _velocity("sun", days)])
        second = _SHARE * np.concatenate([_position("moon", days), _velocity("moon", days)])
    ratio = system.ratio
    place, speed = (second - first)[:3], (second - first)[3:]
    distance = np.linalg.norm(place, axis=0)
    spin = np.cross(place, speed, axis=0)
    size = np.linalg.norm(spin, axis=0)
    x, z = place / distance, spin / size
    base = np.stack([x, np.cross(z, x, axis=0), z])
    origin = first + ratio * (second - first)
    return _Axes(origin, base, distance, np.sum(x * speed, axis=0), size / distance**2)


def _system(system: System | None) -> System:
    """Return the system, or the one of the Earth and the Moon."""
    from threebodykit.system import EARTH_MOON, SUN_EARTH

    if system is None:
        return EARTH_MOON
    if system not in (EARTH_MOON, SUN_EARTH):
        raise ValueError("the system must be EARTH_MOON or SUN_EARTH")
    return system


@cache
def _table(name: str) -> tuple[Array, Array]:
    """Coefficients of the polynomials of a body, and of their derivatives, by days."""
    with (files("threebodykit") / "_ephemeris.npz").open("rb") as file, np.load(file) as data:
        whole = data[name]
    span, digit = _SERIES[name]
    values = np.asarray(whole, dtype=np.float64) * digit / _LENGTH
    slopes = np.polynomial.chebyshev.chebder(values, axis=1) * 2 / span
    return values, slopes


def _polynomial(table: Array, span: int, days: Array) -> Array:
    """Value of the polynomial of each day, with the method of Clenshaw."""
    part = (days - _FIRST) / span
    row = np.clip(part.astype(np.intp), 0, len(table) - 1)
    x = 2 * (part - row)[:, None] - 1
    terms = table[row]
    after, later = terms[:, -1], np.zeros((len(days), 3))
    for k in range(terms.shape[1] - 2, 0, -1):
        after, later = terms[:, k] + 2 * x * after - later, after
    return np.asarray((terms[:, 0] + x * after - later).T)


def _position(name: str, days: Array) -> Array:
    """Position of the Moon or of the Sun from the centre of the Earth."""
    if name == "sun":
        return _sun(days, _position("moon", days))
    return _polynomial(_table(name)[0], _SERIES[name][0], days)


def _velocity(name: str, days: Array) -> Array:
    found = _polynomial(_table(name)[1], _SERIES[name][0], days)
    return found + _SHARE * _velocity("moon", days) if name == "sun" else found


def _sun(days: Array, moon: Array) -> Array:
    """Position of the Sun. Its table is from the centre of mass of the Earth and the Moon."""
    return _polynomial(_table("sun")[0], _SERIES["sun"][0], days) + _SHARE * moon


def _cube(vector: Array) -> Array:
    """Vector over the cube of its length."""
    square = np.sum(vector**2, axis=0)
    return np.asarray(vector / (square * np.sqrt(square)))


def _spread(vector: Array) -> Array:
    """Calculate the derivatives of :func:`_cube`."""
    square = np.sum(vector**2, axis=0)
    strength = 1 / (square * np.sqrt(square))
    tensor = -3 * strength / square * vector[:, None] * vector[None]
    tensor[[0, 1, 2], [0, 1, 2]] += strength
    return np.asarray(tensor)


def _shape(place: Array, moon: Array) -> Array:
    """Pull of the Earth and the Moon because they are not spheres."""
    near = place - moon
    pull = _flatness(place, _POLE_EARTH, _EARTH * _FLAT_EARTH * _RADII[0] ** 2)
    pull += _flatness(near, _POLE_MOON, _MOON * _FLAT_MOON * _RADII[1] ** 2)
    return pull + _length(near, moon, _MOON * _LONG_MOON * _RADII[1] ** 2)


def _flatness(place: Array, pole: Array, strength: float) -> Array:
    """Pull of a body that is flat at its poles, without the one of a sphere."""
    square = np.sum(place**2, axis=0)
    height = pole @ place
    factor = 1.5 * strength / (square**2 * np.sqrt(square))
    return np.asarray(factor * ((5 * height**2 / square - 1) * place - 2 * height * pole[:, None]))


def _length(place: Array, moon: Array, strength: float) -> Array:
    """Pull of the part of the Moon that is longer towards the Earth."""
    first = -moon / np.sqrt(np.sum(moon**2, axis=0))
    second = np.cross(_POLE_MOON, first, axisb=0, axisc=0)
    a, b = np.sum(place * first, axis=0), np.sum(place * second, axis=0)
    square = np.sum(place**2, axis=0)
    factor = 3 * strength / (square**2 * np.sqrt(square))
    return np.asarray(
        factor * (2 * a * first - 2 * b * second - 5 * (a**2 - b**2) / square * place)
    )


def _heights(y: Array) -> Array:
    """Height above the Earth and the Moon."""
    places = y[:3], y[:3] - _position("moon", y[6])
    return np.stack(
        [
            np.sqrt(np.sum(place**2, axis=0)) - radius * (1 - 1e-12)
            for place, radius in zip(places, _RADII, strict=True)
        ]
    )


def _arcs(
    sky: Sky,
    states: Array,
    days: Array,
    times: Array,
    matrices: bool = True,
    tolerance: float = 1e-12,
) -> tuple[Array, Array]:
    """Follow each state until the day of the next one.

    The times go from 0 to 1. The result has the states as (time, arc, component), and the
    derivatives of the last state of each arc with the first one, and with the first day if the
    length of the arc does not change.
    """
    count = len(states) - 1
    y = np.concatenate([states[:-1].T, days[None, :-1], np.diff(days)[None]])
    if matrices:
        y = np.concatenate([y, np.repeat(np.eye(6, 7).reshape(42, 1), count, axis=1)])
    slope = sky._variations if matrices else sky._slope
    found = integrate(slope, y, times, tolerance)[0]
    last = found[-1, 8:].reshape(6, 7, count).transpose(2, 0, 1) if matrices else np.empty(0)
    return found[:, :6].transpose(0, 2, 1), last


def _smallest_change(first: Array, second: Array, wrong: Array, damping: float) -> Array:
    """Smallest change of the points that corrects the errors of the arcs, to first order.

    The error of each arc depends on its first point and on its second one, with a matrix each.
    """
    count = len(first)
    diagonal = first @ first.transpose(0, 2, 1) + second @ second.transpose(0, 2, 1)
    beside = second[:-1] @ first[1:].transpose(0, 2, 1)
    bands = np.zeros((12, 6 * count))
    diagonal[:, range(6), range(6)] += damping
    for row in range(6):
        for column in range(row, 6):
            bands[11 + row - column, column::6] = diagonal[:, row, column]
        for column in range(6):
            bands[5 + row - column, 6 + column :: 6] = beside[:, row, column]
    forces = solveh_banded(bands, wrong.ravel()).reshape(count, 6)
    change = np.zeros((count + 1, first.shape[2]))
    change[:-1] -= np.einsum("nij,ni->nj", first, forces)
    change[1:] -= np.einsum("nij,ni->nj", second, forces)
    return change


def _product(matrices: Array) -> Array:
    """Matrix of several arcs, one after the other."""
    total = np.eye(6)
    for matrix in matrices:
        total = matrix @ total
    return np.asarray(total)


def _gains(steps: list[Array]) -> list[Array]:
    """Matrices that give each burn from the error, so that the errors do not grow.

    They are the ones with the least sum of squares of the burns. To know what comes after the
    route, its steps repeat.
    """
    cost, gains = np.eye(6), []
    for step in [*steps, *steps][::-1]:
        after = step.T @ cost @ step
        gain = np.linalg.solve(after[3:, 3:] + np.eye(3), after[3:])
        cost = after - after[:, 3:] @ gain
        cost = (cost + cost.T) / 2
        gains.append(gain)
    return gains[::-1][: len(steps)]


def _lowest(times: Array, states: Array) -> tuple[float, float]:
    """Time and value of the smallest distance, from up to three states."""
    best = (float(times[0]), float(np.linalg.norm(states[0, :3])))
    for k in range(len(times) - 1):
        span = times[k + 1] - times[k]
        (a, b), (u, v) = states[k : k + 2, :3], states[k : k + 2, 3:] * span
        curve = np.polynomial.Polynomial([0.0])
        for values in zip(a, b, u, v, strict=True):
            start, end, first, second = values
            powers = [start, first, 3 * (end - start) - 2 * first - second]
            curve = (
                curve + np.polynomial.Polynomial([*powers, 2 * (start - end) + first + second]) ** 2
            )
        roots = curve.deriv().roots()
        parts = np.r_[
            0, 1, roots.real[(abs(roots.imag) < 1e-9) & (roots.real > 0) & (roots.real < 1)]
        ]
        values = np.sqrt(curve(parts))
        row = int(np.argmin(values))
        if values[row] < best[1]:
            best = float(times[k] + parts[row] * span), float(values[row])
    return best


def _track(sky: Sky, dates: ArrayLike, states: ArrayLike, centre: Body) -> tuple[Array, Array]:
    """Days and states of a trajectory in the units of the calculation, from the Earth."""
    days, several = _days(dates), np.asarray(states, dtype=np.float64)
    if days.ndim != 1 or several.shape != (len(days), 6) or len(days) < 2:
        raise ValueError("give two or more dates, and a state with six components for each one")
    if np.any(np.diff(days) <= 0):
        raise ValueError("the dates must increase")
    return days, (several + sky.states(centre, dates)) / _SCALE


def _days(dates: ArrayLike | str) -> Array:
    """Days from the year 2000 in the time of the ephemeris, from dates in UTC."""
    utc = np.asarray(dates, dtype="datetime64[us]")
    leap = _LEAPS[1][np.searchsorted(_LEAPS[0], utc, side="right") - 1]
    days = np.asarray((utc - _EPOCH) / np.timedelta64(1, "D") + leap / _DAY)
    _check(days)
    return days


def _dates(days: Array) -> Dates:
    """Inverse of :func:`_days`."""
    dates = _EPOCH + np.rint(np.asarray(days) * _DAY * 1e6).astype("timedelta64[us]")
    leaps = np.rint(_LEAPS[1] * 1e6).astype("timedelta64[us]")
    return np.asarray(dates - leaps[np.searchsorted(_LEAPS[0] + leaps, dates, side="right") - 1])


def _check(days: Array) -> None:
    if not np.all((days >= _FIRST) & (days <= _LAST)):
        raise ValueError("the dates must be from 1995 to 2049")
