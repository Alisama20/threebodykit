"""Two bodies that move in circles, and the motion of a small third one."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from threebodykit._integrate import Array, integrate
from threebodykit.orbits import (
    Family,
    PeriodicOrbit,
    around_secondary,
    axial,
    butterfly,
    correct,
    halo,
    lyapunov,
    triangular,
    vertical,
)

__all__ = ["EARTH_MOON", "SUN_EARTH", "SUN_JUPITER", "System", "Trajectory"]

Centre = Literal["barycentre", "primary", "secondary"]
Collinear = Literal["L1", "L2", "L3"]
Triangular = Literal["L4", "L5"]


@dataclass(frozen=True)
class Trajectory:
    """Motion of one or several small bodies in the rotating frame.

    Attributes
    ----------
    system
        System where they move.
    times
        Time of each frame, from zero.
    states
        Positions and velocities ``x, y, z, vx, vy, vz`` along the last axis. The first one is
        the time and, if there are several bodies, the second one is the body. They are NaN
        after a body stops.
    last
        Last state of each body.
    duration
        Time of the last state of each body.
    hit
        What stopped each body: 1 or 2 if it hit the primary or the secondary, 3 if it reached
        the border ``stop``, and 0 if it got to the end.
    """

    system: System
    times: Array
    states: Array
    last: Array
    duration: Array
    hit: NDArray[np.intp]

    @property
    def jacobi(self) -> Array:
        """Jacobi constant of each frame. Its changes are the error of the integration."""
        return self.system.jacobi(self.states)

    def inertial(self, centre: Centre = "barycentre") -> Array:
        """States in axes that do not rotate, relative to the barycentre or to one body."""
        times = self.times.reshape(-1, *[1] * (self.states.ndim - 2))
        return self.system.to_inertial(self.states, times, centre)


@dataclass(frozen=True)
class System:
    r"""Circular restricted three-body problem.

    Two bodies move in circles around their centre of mass, the barycentre. A third one is too
    small to pull them. The axes rotate with the bodies, so they are always at the points
    :math:`(-\mu, 0, 0)` and :math:`(1 - \mu, 0, 0)`.

    The unit of distance is the one between the bodies. The unit of time is the one that they
    take to turn one radian.

    Parameters
    ----------
    ratio
        Mass of the second body over the total one, :math:`\mu`, up to 1/2.
    length
        Distance between the bodies, in km.
    time
        Unit of time, in seconds.
    radii
        Radius of each body, in km. A trajectory that gets there stops.

    Examples
    --------
    >>> import numpy as np
    >>> from threebodykit import EARTH_MOON
    >>> EARTH_MOON.points["L1"].round(6)
    array([0.836915, 0.      , 0.      ])
    """

    ratio: float
    length: float = 1.0
    time: float = 1.0
    radii: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if not 0 < self.ratio <= 0.5:
            raise ValueError(f"ratio must be more than 0 and at most 1/2, got {self.ratio}")

    @property
    def speed(self) -> float:
        """Unit of speed, in km/s."""
        return self.length / self.time

    @cached_property
    def points(self) -> dict[str, Array]:
        """Lagrange points, ``"L1"`` to ``"L5"``, where a body can stay at rest."""
        mu = self.ratio
        near = (mu / 3) ** (1 / 3)

        def pull(x: float) -> float:
            return float(self._acceleration(np.array([x, 0, 0, 0, 0, 0.0]))[3])

        found = {
            "L1": brentq(pull, 1 - mu - 1.5 * near, 1 - mu - 0.3 * near, xtol=1e-15),
            "L2": brentq(pull, 1 - mu + 0.3 * near, 1 - mu + 2.5 * near, xtol=1e-15),
            "L3": brentq(pull, -mu - 1.5, -mu - 0.5, xtol=1e-15),
        }
        points = {name: np.array([x, 0.0, 0.0]) for name, x in found.items()}
        points["L4"] = np.array([0.5 - mu, np.sqrt(3) / 2, 0.0])
        points["L5"] = np.array([0.5 - mu, -np.sqrt(3) / 2, 0.0])
        return points

    def distances(self, states: ArrayLike) -> tuple[Array, Array]:
        """Distance to each body.

        Parameters
        ----------
        states
            Positions, or positions and velocities, along the last axis.
        """
        x, y, z = np.moveaxis(np.asarray(states, dtype=np.float64)[..., :3], -1, 0)
        square = y * y + z * z
        return (
            np.asarray(np.sqrt((x + self.ratio) ** 2 + square)),
            np.asarray(np.sqrt((x - 1 + self.ratio) ** 2 + square)),
        )

    def jacobi(self, states: ArrayLike) -> Array:
        r"""Jacobi constant, :math:`C = x^2 + y^2 + 2(1-\mu)/r_1 + 2\mu/r_2 - v^2`.

        It does not change along a trajectory. With only positions, it is the value of a body
        at rest: a body with a larger constant cannot get to that point.

        Parameters
        ----------
        states
            Positions, or positions and velocities, along the last axis.
        """
        states = np.asarray(states, dtype=np.float64)
        first, second = self.distances(states)
        potential = 2 * (1 - self.ratio) / first + 2 * self.ratio / second
        speed = np.sum(states[..., 3:] ** 2, axis=-1)
        return np.asarray(np.sum(states[..., :2] ** 2, axis=-1) + potential - speed)

    def propagate(
        self,
        states: ArrayLike,
        time: float,
        frames: int = 500,
        *,
        stop: Callable[[Array], Array] | None = None,
        tolerance: float = 1e-12,
    ) -> Trajectory:
        """Follow the motion of one or several bodies.

        Parameters
        ----------
        states
            First positions and velocities, ``x, y, z, vx, vy, vz``, along the last axis. Each
            row is a body. It can start on the ground of the primary or of the secondary, but
            not below it.
        time
            Time to follow them. If it is negative, they go back in time.
        frames
            Number of states to save, with uniform times and both ends.
        stop
            Function of the states, with the components along the last axis. A body stops when
            its value goes from positive to negative.
        tolerance
            Largest error of each step.

        Returns
        -------
        Trajectory
            The states of the bodies, and what stopped each one.
        """
        start = np.asarray(states, dtype=np.float64)
        if start.ndim not in (1, 2) or start.shape[-1] != 6:
            raise ValueError(f"a state has six components, got an array of shape {start.shape}")
        if frames < 2:
            raise ValueError(f"frames must be two or more, got {frames}")
        # With this margin, a body that starts on the ground is above it in spite of the rounding.
        radii = [radius / self.length * (1 - 1e-12) for radius in self.radii]
        if any(np.any(d <= r) for d, r in zip(self.distances(start), radii, strict=True)):
            raise ValueError("a body starts inside the primary or the secondary")

        def borders(y: Array) -> Array:
            distances = self.distances(y.T)
            rows = [distance - radius for distance, radius in zip(distances, radii, strict=True)]
            if stop is not None:
                rows.append(np.asarray(stop(y.T)))
            return np.stack(rows)

        times = np.linspace(0, time, frames)
        found, last, end, border = integrate(
            self._acceleration, np.atleast_2d(start).T, times, tolerance, borders
        )
        saved, final = found.transpose(0, 2, 1), last.T
        if start.ndim == 1:
            saved, final, end, border = saved[:, 0], final[0], end[0], border[0]
        return Trajectory(self, times, saved, final, end, border + 1)

    def to_inertial(
        self, states: ArrayLike, times: ArrayLike, centre: Centre = "barycentre"
    ) -> Array:
        """Change to axes that do not rotate. They are the same ones as the others at time zero.

        Parameters
        ----------
        states
            States in the rotating axes, with the components along the last axis.
        times
            Time of each state.
        centre
            Origin of the new axes: the ``"barycentre"``, the ``"primary"`` or the
            ``"secondary"``. It also moves.
        """
        x, y, z, u, v, w = np.moveaxis(np.asarray(states, dtype=np.float64), -1, 0)
        x = x - self._origin(centre)
        u, v = u - y, v + x
        angles = np.asarray(times, dtype=np.float64)
        cos, sin = np.cos(angles), np.sin(angles)
        turned = (cos * x - sin * y, sin * x + cos * y, z, cos * u - sin * v, sin * u + cos * v, w)
        return np.stack(np.broadcast_arrays(*turned), axis=-1)

    def to_rotating(
        self, states: ArrayLike, times: ArrayLike = 0.0, centre: Centre = "barycentre"
    ) -> Array:
        """Change from axes that do not rotate. It is the inverse of :meth:`to_inertial`."""
        x, y, z, u, v, w = np.moveaxis(np.asarray(states, dtype=np.float64), -1, 0)
        angles = np.asarray(times, dtype=np.float64)
        cos, sin = np.cos(angles), np.sin(angles)
        x, y, u, v = cos * x + sin * y, cos * y - sin * x, cos * u + sin * v, cos * v - sin * u
        turned = (x + self._origin(centre), y, z, u + y, v - x, w)
        return np.stack(np.broadcast_arrays(*turned), axis=-1)

    def lyapunov(self, point: Collinear) -> Family:
        """Periodic orbits around L1, L2 or L3 in the plane of the bodies, from the smallest."""
        return lyapunov(self, self._point(point, "L1", "L2", "L3"))

    def halo(self, point: Collinear, north: bool = True) -> Family:
        """Periodic orbits around L1, L2 or L3 that go out of the plane.

        Parameters
        ----------
        point
            ``"L1"``, ``"L2"`` or ``"L3"``.
        north
            If true, the largest distance to the plane is on the side of positive z.
        """
        return halo(self, self._point(point, "L1", "L2", "L3"), north)

    def vertical(self, point: Collinear | Triangular) -> Family:
        """Periodic orbits around any Lagrange point that go up and down, from the smallest.

        Around L1, L2 and L3, they look like a figure of eight.
        """
        return vertical(self, self._point(point, "L1", "L2", "L3", "L4", "L5"))

    def axial(self, point: Collinear, north: bool = True) -> Family:
        """Periodic orbits that go from the family of Lyapunov to the vertical one.

        Parameters
        ----------
        point
            ``"L1"``, ``"L2"`` or ``"L3"``.
        north
            If true, they start upwards from the line between the bodies.
        """
        return axial(self, self._point(point, "L1", "L2", "L3"), north)

    def butterfly(self, north: bool = True) -> Family:
        """Periodic orbits with two wings, one on each side of the secondary.

        They start from a halo orbit of L2, with twice its period.

        Parameters
        ----------
        north
            If true, the wings are on the side of positive z.
        """
        return butterfly(self, north)

    def short_period(self, point: Triangular) -> Family:
        """Periodic orbits around L4 or L5, from the smallest, with a period close to one turn."""
        return triangular(self, self._point(point, "L4", "L5"), long=False)

    def long_period(self, point: Triangular) -> Family:
        """Periodic orbits around L4 or L5, from the smallest, with a period of several turns."""
        return triangular(self, self._point(point, "L4", "L5"), long=True)

    def prograde(self) -> Family:
        """Orbits around the secondary, in the direction of its motion, from the closest."""
        return around_secondary(self, direct=True)

    def retrograde(self) -> Family:
        """Orbits around the secondary, against its motion, from the closest to the distant."""
        return around_secondary(self, direct=False)

    def periodic(self, state: ArrayLike, period: float) -> PeriodicOrbit:
        """Find the periodic orbit closest to a guess.

        Parameters
        ----------
        state
            A state of the orbit. If the orbit crosses the plane ``y = 0`` or the line between
            the bodies at a right angle, start there: it is faster and more exact. In the first
            case only x, z and vy are not zero, and in the second only x, vy and vz.
        period
            Approximate period.
        """
        return correct(self, np.asarray(state, dtype=np.float64), period)

    def _point(self, point: str, *names: str) -> Array:
        if point not in names:
            raise ValueError(f"point must be {', '.join(names[:-1])} or {names[-1]}, got {point}")
        return self.points[point]

    def _origin(self, centre: str) -> float:
        origins = {"barycentre": 0.0, "primary": -self.ratio, "secondary": 1 - self.ratio}
        if centre not in origins:
            raise ValueError(f"centre must be one of {', '.join(origins)}, got {centre}")
        return origins[centre]

    def _acceleration(self, y: Array) -> Array:
        """Change of the states with time, with the components along the first axis."""
        mu = self.ratio
        a, b = y[0] + mu, y[0] - 1 + mu
        square = y[1] * y[1] + y[2] * y[2]
        first, second = a * a + square, b * b + square
        near = (1 - mu) / (first * np.sqrt(first))
        far = mu / (second * np.sqrt(second))
        both = near + far
        result = np.empty_like(y)
        result[:3] = y[3:]
        result[3] = 2 * y[4] + y[0] - near * a - far * b
        result[4] = -2 * y[3] + y[1] - both * y[1]
        result[5] = -both * y[2]
        return result

    def _variations(self, y: Array) -> Array:
        """Change of the states, and of their derivatives with the first state.

        The first axis has the 6 components of the state and the 36 of the matrix by rows.
        """
        apart = y[:3] - np.array([[[-self.ratio], [0], [0]], [[1 - self.ratio], [0], [0]]])
        square = np.einsum("bin,bin->bn", apart, apart)
        weight = np.array([[1 - self.ratio], [self.ratio]]) / (square * np.sqrt(square))
        hessian = np.einsum("bin,bjn->ijn", (3 * weight / square)[:, None] * apart, apart)
        total = weight[0] + weight[1]
        hessian[0, 0] += 1 - total
        hessian[1, 1] += 1 - total
        hessian[2, 2] -= total
        result = np.empty_like(y)
        result[:6] = self._acceleration(y[:6])
        matrix, change = y[6:].reshape(6, 6, -1), result[6:].reshape(6, 6, -1)
        change[:3] = matrix[3:]
        change[3:] = np.einsum("ijn,jkn->ikn", hessian, matrix[:3])
        change[3] += 2 * matrix[4]
        change[4] -= 2 * matrix[3]
        return result


# The first two ratios are the ones of the catalogue of periodic orbits of the Jet Propulsion
# Laboratory, https://ssd.jpl.nasa.gov/tools/periodic_orbits.html. The distances are the mean
# ones, and the times follow from the third law of Kepler with the masses of the ephemeris DE440.
EARTH_MOON = System(1.215058560962404e-2, 384400.0, 375190.2619, (6378.1366, 1737.4))
"""The Earth and the Moon."""

SUN_EARTH = System(3.0542e-6, 149597870.7, 5022635.34820215, (695700.0, 6378.1366))
"""The Sun and the Earth."""

SUN_JUPITER = System(9.5388115193e-04, 778297882.0, 59573857.7811, (695700.0, 71492.0))
"""The Sun and Jupiter."""
