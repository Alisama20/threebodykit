"""Periodic orbits, their families and their invariant manifolds."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

from threebodykit._integrate import Array, integrate

if TYPE_CHECKING:
    from threebodykit.system import System, Trajectory

__all__ = ["Family", "PeriodicOrbit"]

# An orbit that crosses the plane y = 0 twice at a right angle is periodic, because the motion
# is the same backwards with y in place of -y. The unknowns are x, z and vy at the first
# crossing, and the time to the second one. There y, vx and vz must be zero.
_UNKNOWNS = [0, 2, 4]
_ZEROS = [1, 3, 5]

Extra = Callable[[Array], tuple[float, Array]]


class _Solution(NamedTuple):
    """Unknowns of an orbit, and what the last iteration found about them."""

    unknowns: Array
    slopes: Array  # derivatives of the three equations with the unknowns
    matrix: Array  # derivatives of the state at the second crossing with the first one
    end: Array  # state at the second crossing
    iterations: int


@dataclass(frozen=True)
class PeriodicOrbit:
    """Orbit that repeats itself in the rotating frame.

    Attributes
    ----------
    system
        System of the orbit.
    state
        State where it crosses the plane ``y = 0`` at a right angle.
    period
        Time of one turn.
    """

    system: System
    state: Array
    period: float

    @property
    def jacobi(self) -> float:
        """Jacobi constant."""
        return float(self.system.jacobi(self.state))

    @cached_property
    def monodromy(self) -> Array:
        """Derivative of the state after one period with the first one, a 6 x 6 matrix."""
        times = np.array([0, self.period])
        return np.asarray(_variations(self.system, self.state, times)[1][-1])

    @property
    def multipliers(self) -> NDArray[np.complex128]:
        """Eigenvalues of the monodromy matrix. Their product is one, and two of them are one."""
        return np.asarray(np.linalg.eigvals(self.monodromy), dtype=np.complex128)

    @property
    def stability(self) -> float:
        r"""Stability index, :math:`(|\lambda| + 1/|\lambda|)/2` of the largest multiplier.

        It is one if the orbit is stable. If it is larger, a small error grows in each period
        by almost twice this number.
        """
        largest = float(np.max(np.abs(self.multipliers)))
        return (largest + 1 / largest) / 2

    def trajectory(self, frames: int = 500) -> Trajectory:
        """Follow the orbit for one period."""
        return self.system.propagate(self.state, self.period, frames)

    def manifold(
        self,
        time: float,
        count: int = 50,
        frames: int = 500,
        *,
        stable: bool = False,
        side: int = 1,
        offset: float | None = None,
        stop: Callable[[Array], Array] | None = None,
    ) -> Trajectory:
        """Trajectories that leave the orbit without fuel, or that arrive at it.

        They cover a surface with the shape of a tube, the invariant manifold.

        Parameters
        ----------
        time
            Time to follow them. The ones that arrive go back in time.
        count
            Number of trajectories, from points at uniform times along the orbit.
        frames
            Number of states to save of each one.
        stable
            If true, the trajectories that arrive at the orbit. If false, the ones that leave.
        side
            Each manifold has two halves. With 1, the first trajectory starts towards positive
            x, and with -1 towards negative x.
        offset
            Distance of the first points to the orbit. By default, 0.001 times its width.
        stop
            Border where the trajectories stop, as in :meth:`System.propagate`.

        Returns
        -------
        Trajectory
            One trajectory per point of the orbit.
        """
        if side not in (1, -1):
            raise ValueError(f"side must be 1 or -1, got {side}")
        times = np.linspace(0, self.period, count + 1)
        states, matrices = _variations(self.system, self.state, times)
        values, vectors = np.linalg.eig(matrices[-1])
        order = np.argsort(np.abs(values))
        value, vector = values[order[-1]], vectors[:, order[0 if stable else -1]]
        if abs(value) < 1.01 or abs(value.imag) > 1e-6 * abs(value):
            raise ValueError("the orbit has no manifolds, because it is stable")
        # The direction at each point is the first one, carried by the motion.
        directions = matrices[:-1] @ (vector / vector[np.argmax(np.abs(vector))]).real
        directions *= side * np.sign(directions[0, 0])
        directions /= np.linalg.norm(directions[:, :3], axis=1, keepdims=True)
        if offset is None:
            offset = 1e-3 * float(np.ptp(states[:, 0]))
        first = states[:-1] + offset * directions
        return self.system.propagate(first, -time if stable else time, frames, stop=stop)


@dataclass(frozen=True)
class Family:
    """Periodic orbits that change little by little from one to the next.

    It can be used in a loop, which gives the orbits from the first one. The loop ends when an
    orbit hits one of the bodies. Some families are very long.

    Examples
    --------
    >>> from itertools import islice
    >>> from threebodykit import EARTH_MOON
    >>> small, large = islice(EARTH_MOON.lyapunov("L1"), 0, 12, 11)
    >>> small.jacobi > large.jacobi
    True
    >>> print(round(EARTH_MOON.lyapunov("L1").find(period=3.0).jacobi, 4))
    3.1197
    """

    system: System
    _first: Array
    _direction: Array
    _scale: Array
    _mirror: bool = field(default=False)

    def __iter__(self) -> Iterator[PeriodicOrbit]:
        """Go along the family."""
        for found in self._follow():
            yield self._orbit(found.unknowns)

    def find(self, *, jacobi: float | None = None, period: float | None = None) -> PeriodicOrbit:
        """Find the first orbit of the family with some Jacobi constant or period.

        Parameters
        ----------
        jacobi, period
            Value of the orbit. Give one of them.

        Raises
        ------
        ValueError
            If the family ends before that value, or after 1000 orbits.
        """
        if (jacobi is None) == (period is None):
            raise ValueError("give the Jacobi constant or the period")

        def extra(unknowns: Array) -> tuple[float, Array]:
            if period is not None:
                return 2 * unknowns[3] - period, np.array([0.0, 0, 0, 2])
            assert jacobi is not None
            state = _state(unknowns)
            slope = self.system._acceleration(np.r_[state[:3], np.zeros(3)])
            gradient = np.array([2 * slope[3], 2 * slope[5], -2 * unknowns[2], 0])
            return float(self.system.jacobi(state)) - jacobi, gradient

        before: Array | None = None
        for number, (unknowns, *_) in enumerate(self._follow()):
            value = extra(unknowns)[0]
            if before is not None:
                old = extra(before)[0]
                if old * value <= 0:
                    guess = before + (unknowns - before) * old / (old - value)
                    found = _solve(self.system, guess, extra, self._scale)
                    if found is not None:
                        return self._orbit(found.unknowns)
            before = unknowns
            if number == 1000:
                break
        raise ValueError("the family has no orbit with that value")

    def _orbit(self, unknowns: Array) -> PeriodicOrbit:
        state = _state(unknowns)
        if self._mirror:
            state[2] = -state[2]
        return PeriodicOrbit(self.system, state, float(2 * unknowns[3]))

    def _follow(self) -> Iterator[_Solution]:
        """Go along the family with steps that adapt to its curvature."""
        radii = np.array(self.system.radii) / self.system.length
        unknowns, direction, step = self._first, self._direction, 0.05
        curvature = np.zeros(4)
        while step > 1e-5:
            guess = unknowns + (step * direction + step**2 / 2 * curvature) * self._scale
            found = _solve(self.system, guess, _along(guess, direction / self._scale), self._scale)
            if found is None:
                step /= 2
                continue
            new = found.unknowns
            tangent = _tangent(found.slopes * self._scale, new[1] == 0)
            tangent *= np.sign(tangent @ direction)
            if tangent @ direction < 0.95:
                step /= 2
                continue
            unknowns, direction, curvature = new, tangent, (tangent - direction) / step
            # The closest point to a body is one of the crossings.
            closest = np.min(self.system.distances([_state(new), found.end]), axis=1)
            if np.any(closest < radii):
                return
            yield found
            if found.iterations <= 3:
                step = min(1.4 * step, 0.4)


def lyapunov(system: System, point: Array) -> Family:
    """Family of planar orbits around a collinear point."""
    _, matrices = _slopes(system, np.r_[point, np.zeros(3)])
    plane = [0, 1, 3, 4]
    values, vectors = np.linalg.eig(matrices[np.ix_(plane, plane)])
    k = int(np.argmax(values.imag))
    shape = vectors[:, k] / vectors[0, k]
    size = _size(system, point)
    # The first crossing is the one that is farther from the secondary.
    side = 1.0 if point[0] > 1 - system.ratio else -1.0
    scale = np.array([size, size, size, 1.0])
    amplitude = 0.005 * side * size
    guess = np.array([point[0] + amplitude, 0, amplitude * shape[3].real, np.pi / values[k].imag])
    return _family(system, guess, scale, side)


def halo(system: System, point: Array, north: bool) -> Family:
    """Family that leaves the one of Lyapunov where it is no longer stable out of the plane."""
    planar = lyapunov(system, point)
    before: tuple[Array, float] | None = None
    for unknowns, _, matrix, *_ in planar._follow():
        # Slope of vz at the second crossing with z at the first one. At zero, an orbit that
        # is a little out of the plane is also periodic.
        value = float(matrix[5, 2])
        if before is not None and before[1] * value < 0:
            break
        before = unknowns, value
    else:
        raise ValueError("the family of Lyapunov does not reach the first halo orbit")
    low, high = before, (unknowns, value)
    for _ in range(30):
        part = low[1] / (low[1] - high[1])
        guess = low[0] + part * (high[0] - low[0])
        found = _solve(system, guess, _along(guess, high[0] - low[0]), planar._scale)
        assert found is not None
        middle = found.unknowns, float(found.matrix[5, 2])
        if abs(middle[1]) < 1e-9 * abs(value):
            break
        low, high = (middle, high) if low[1] * middle[1] > 0 else (low, middle)
    return Family(system, middle[0], np.array([0.0, 1, 0, 0]), planar._scale, not north)


def retrograde(system: System) -> Family:
    """Family that starts as a small circle around the secondary."""
    size = _size(system, system.points["L1"])
    radius = 0.1 * size
    speed = np.sqrt(system.ratio / radius) + radius
    guess = np.array([1 - system.ratio - radius, 0, speed, np.pi * radius / speed])
    return _family(system, guess, np.array([size, size, size, 1.0]), -1.0)


def correct(system: System, state: Array, period: float) -> PeriodicOrbit:
    """Orbit closest to a guess."""
    if state.shape != (6,):
        raise ValueError(f"a state has six components, got an array of shape {state.shape}")
    guess = np.r_[state[_UNKNOWNS], period / 2]
    found = _solve(system, guess, None, np.ones(4))
    if found is None:
        raise ValueError("there is no periodic orbit close to that state")
    return PeriodicOrbit(system, _state(found.unknowns), float(2 * found.unknowns[3]))


def _family(system: System, guess: Array, scale: Array, side: float) -> Family:
    """Planar family from an approximate orbit, towards one side of x."""
    first = _solve(system, guess, _along(guess, np.array([1.0, 0, 0, 0])), scale)
    if first is None:
        raise ValueError("the first orbit of the family was not found")
    direction = _tangent(first.slopes * scale, True)
    return Family(system, first.unknowns, direction * side * np.sign(direction[0]), scale)


def _size(system: System, point: Array) -> float:
    """Distance from a Lagrange point to the closest body, the scale of its orbits."""
    return float(min(system.distances(point)))


def _state(unknowns: Array) -> Array:
    state = np.zeros(6)
    state[_UNKNOWNS] = unknowns[:3]
    return state


def _along(guess: Array, direction: Array) -> Extra:
    """Equation of the plane through a guess that is normal to a direction."""
    return lambda unknowns: (float((unknowns - guess) @ direction), direction)


def _tangent(slopes: Array, planar: bool) -> Array:
    """Direction where the equations do not change."""
    if planar:
        slopes = np.vstack([slopes[:2], [0, 1, 0, 0]])
    return np.asarray(np.linalg.svd(slopes)[2][-1])


def _solve(system: System, guess: Array, extra: Extra | None, scale: Array) -> _Solution | None:
    """Solve the equations of a periodic orbit, and another one, with the method of Newton.

    Without the other equation, it takes the solution that is closest to the guess. The result
    is None if it does not converge.
    """
    unknowns = guess.copy()
    planar = guess[1] == 0
    for iteration in range(1, 9):
        if unknowns[3] <= 0:
            return None
        try:
            states, matrices = _variations(system, _state(unknowns), np.array([0, unknowns[3]]))
        except FloatingPointError:
            return None
        end, matrix = states[-1], matrices[-1]
        speed = system._acceleration(end)
        slopes = np.column_stack([matrix[np.ix_(_ZEROS, _UNKNOWNS)], speed[_ZEROS]])
        values, system_slopes = end[_ZEROS], slopes
        if planar:
            values, system_slopes = values[:2], slopes[:2]
        if extra is not None:
            value, gradient = extra(unknowns)
            values, system_slopes = np.r_[values, value], np.vstack([system_slopes, gradient])
        if planar:
            values, system_slopes = np.r_[values, 0], np.vstack([system_slopes, [0, 1, 0, 0]])
        change = -scale * np.linalg.lstsq(system_slopes * scale, values, rcond=None)[0]
        size = float(np.max(np.abs(change / scale)))
        if size < 1e-7:  # the error after this change is some hundred times its square
            return _Solution(unknowns + change, slopes, matrix, end, iteration)
        if size > 1:
            return None
        unknowns = unknowns + change
    return None


def _slopes(system: System, state: Array) -> tuple[Array, Array]:
    """Slope of a state, and its derivatives with the state."""
    change = system._variations(np.r_[state, np.eye(6).ravel()][:, None])[:, 0]
    return change[:6], change[6:].reshape(6, 6)


def _variations(system: System, state: Array, times: Array) -> tuple[Array, Array]:
    """States at some times, and their derivatives with the first one."""
    start = np.r_[state, np.eye(6).ravel()][:, None]
    frames = integrate(system._variations, start, times, 1e-12)[0][..., 0]
    return frames[:, :6], frames[:, 6:].reshape(-1, 6, 6)
