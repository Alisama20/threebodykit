"""Periodic orbits, their families and their invariant manifolds."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

from threebodykit._integrate import Array, integrate

if TYPE_CHECKING:
    from threebodykit.system import System, Trajectory

__all__ = ["Family", "PeriodicOrbit"]

Extra = Callable[[Array], tuple[float, Array]]


@dataclass(frozen=True)
class _Shape:
    """Symmetry of an orbit, which says what is unknown and what has to be zero.

    The unknowns are some components of the first state, and a time. The other components are
    zero. In a symmetric orbit, the time is half of the period, and some components are zero
    again after it. Without a symmetry, the time is the period and the state is the first one.
    """

    free: tuple[int, ...]
    zero: tuple[int, ...] = ()

    @property
    def turns(self) -> int:
        """Times that the orbit has to be followed to complete a period."""
        return 2 if self.zero else 1

    def state(self, unknowns: Array) -> Array:
        """First state."""
        state = np.zeros(6)
        state[list(self.free)] = unknowns[:-1]
        return state

    def equations(
        self, system: System, state: Array, end: Array, matrix: Array
    ) -> tuple[Array, Array]:
        """Values that have to be zero, and their derivatives with the unknowns."""
        speed = system._acceleration(end)
        if self.zero:
            zero = list(self.zero)
            return end[zero], np.column_stack([matrix[np.ix_(zero, self.free)], speed[zero]])
        # Any state of the orbit is a solution. The last equation forbids a change along it.
        slopes = np.column_stack([matrix - np.eye(6), speed])
        along = np.r_[system._acceleration(state), 0]
        return np.r_[end - state, 0], np.vstack([slopes, along])

    def flat(self, unknowns: Array) -> Array:
        """Equations that keep an orbit in the plane of the bodies, if it is there."""
        rows = [k for k, component in enumerate(self.free) if component in (2, 5)]
        if np.any(unknowns[rows] != 0):
            return np.empty((0, len(unknowns)))
        return np.eye(len(unknowns))[rows]


# The motion is the same backwards with y in place of -y, and also if z changes sign too. An
# orbit that crosses the plane y = 0 twice at a right angle is then periodic, and also one that
# crosses the line between the bodies twice at a right angle.
_PLANE = _Shape((0, 2, 4), (1, 3, 5))
_AXIS = _Shape((0, 4, 5), (1, 2, 3))
_ANY = _Shape((0, 1, 2, 3, 4, 5))
_MIRROR = np.array([1.0, -1, 1, -1, 1, -1])


class _Solution(NamedTuple):
    """Unknowns of an orbit, and what the last iteration found about them."""

    unknowns: Array
    slopes: Array  # derivatives of the equations with the unknowns
    matrix: Array  # derivatives of the last state with the first one
    end: Array  # last state
    iterations: int


@dataclass(frozen=True)
class PeriodicOrbit:
    """Orbit that repeats itself in the rotating frame.

    Attributes
    ----------
    system
        System of the orbit.
    state
        One of its states. In a symmetric orbit, where it crosses the plane ``y = 0``, or the
        line between the bodies, at a right angle.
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

    It can be used in a loop, which gives the orbits from the first one that does not hit a body.
    The loop ends when an orbit hits one of the bodies. Some families are very long, and others
    come back to their start and repeat.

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
    _shape: _Shape
    _first: Array
    _direction: Array
    _scale: Array
    _mirror: bool = field(default=False)

    def __iter__(self) -> Iterator[PeriodicOrbit]:
        """Go along the family."""
        for found, _ in self._follow():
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
        shape = self._shape

        def extra(unknowns: Array) -> tuple[float, Array]:
            gradient = np.zeros(len(unknowns))
            if period is not None:
                gradient[-1] = shape.turns
                return shape.turns * unknowns[-1] - period, gradient
            assert jacobi is not None
            state = shape.state(unknowns)
            slope = self.system._acceleration(np.r_[state[:3], np.zeros(3)])
            gradient[:-1] = np.r_[2 * slope[3:], -2 * state[3:]][list(shape.free)]
            return float(self.system.jacobi(state)) - jacobi, gradient

        before: Array | None = None
        for number, ((unknowns, *_), _) in enumerate(self._follow()):
            value = extra(unknowns)[0]
            if before is not None:
                old = extra(before)[0]
                if old * value <= 0:
                    guess = before + (unknowns - before) * old / (old - value)
                    found = _solve(self.system, shape, guess, extra, self._scale)
                    if found is not None:
                        return self._orbit(found.unknowns)
            before = unknowns
            if number == 1000:
                break
        raise ValueError("the family has no orbit with that value")

    def _orbit(self, unknowns: Array) -> PeriodicOrbit:
        state = self._shape.state(unknowns)
        if self._mirror:
            state[[2, 5]] *= -1
        return PeriodicOrbit(self.system, state, float(self._shape.turns * unknowns[-1]))

    def _follow(self) -> Iterator[tuple[_Solution, Array]]:
        """Orbits and directions of the family, with steps that adapt to its curvature."""
        system, shape, scale = self.system, self._shape, self._scale
        unknowns, direction, step = self._first, self._direction, 0.05
        curvature = np.zeros(len(unknowns))
        started = False
        while step > 1e-5:
            guess = unknowns + (step * direction + step**2 / 2 * curvature) * scale
            found = _solve(system, shape, guess, _along(guess, direction / scale), scale)
            if found is None:
                step /= 2
                continue
            new = found.unknowns
            tangent = _tangent(np.vstack([found.slopes, shape.flat(new)]) * scale)
            tangent *= np.sign(tangent @ direction)
            if tangent @ direction < 0.95:
                step /= 2
                continue
            unknowns, direction, curvature = new, tangent, (tangent - direction) / step
            if not _hits(system, shape.state(new), new[-1]):
                started = True
                yield found, direction
            elif started:
                return
            if found.iterations <= 4:
                step = min((1.4 if found.iterations < 4 else 1.2) * step, 0.4)


def lyapunov(system: System, point: Array) -> Family:
    """Family of planar orbits around a collinear point."""
    frequencies, shapes = _oscillations(system, point)
    size = _size(system, point)
    # The first crossing is the one that is farther from the secondary.
    side = 1.0 if point[0] > 1 - system.ratio else -1.0
    amplitude = 0.005 * side * size
    speed = amplitude * (shapes[-1][3] / shapes[-1][0]).real
    guess = np.array([point[0] + amplitude, 0, speed, np.pi / frequencies[-1]])
    return _start(system, _PLANE, guess, np.array([side, 0, 0, 0]), size)


def halo(system: System, point: Array, north: bool) -> Family:
    """Family that leaves the one of Lyapunov and is symmetric about the plane y = 0."""
    return _branch(lyapunov(system, point), _PLANE, not north)


def axial(system: System, point: Array, north: bool) -> Family:
    """Family that leaves the one of Lyapunov and is symmetric about the line of the bodies."""
    return _branch(lyapunov(system, point), _AXIS, not north)


def butterfly(system: System, north: bool) -> Family:
    """Family that leaves the halo orbits of L2 with twice their period.

    Two families do. The first one leaves far from the secondary, and this is the other one.
    """
    halos = halo(system, system.points["L2"], True)
    return _branch(halos, _PLANE, not north, double=True, skip=1)


def vertical(system: System, point: Array) -> Family:
    """Family that starts as an oscillation out of the plane."""
    size = _size(system, point)
    frequency = np.sqrt(-_slopes(system, np.r_[point, np.zeros(3)])[1][5, 2])
    speed = 0.02 * size * frequency
    if point[1] == 0:
        guess = np.array([point[0], 0, speed, np.pi / frequency])
        return _start(system, _AXIS, guess, np.array([0.0, 0, 1, 0]), size)
    guess = np.r_[point, 0, 0, speed, 2 * np.pi / frequency]
    return _start(system, _ANY, guess, np.eye(7)[5], size)


def triangular(system: System, point: Array, long: bool) -> Family:
    """Family of planar orbits around L4 or L5."""
    frequencies, shapes = _oscillations(system, point)
    if len(frequencies) < 2:
        raise ValueError("there are no small orbits around L4 and L5 with a ratio above 0.0385")
    shape = shapes[0 if long else 1]
    change = np.zeros(6)
    change[[0, 1, 3, 4]] = 0.005 * (shape / np.max(np.abs(shape[:2]))).real
    guess = np.r_[np.r_[point, np.zeros(3)] + change, 2 * np.pi / frequencies[0 if long else 1]]
    return _start(system, _ANY, guess, np.r_[change, 0] / np.linalg.norm(change), 1.0)


def around_secondary(system: System, direct: bool) -> Family:
    """Family that starts as a small circle around the secondary."""
    size = _size(system, system.points["L1"])
    radius = 0.1 * size
    side = 1.0 if direct else -1.0
    speed = np.sqrt(system.ratio / radius) - side * radius
    guess = np.array([1 - system.ratio + side * radius, 0, speed, np.pi * radius / speed])
    return _start(system, _PLANE, guess, np.array([side, 0, 0, 0]), size)


def correct(system: System, state: Array, period: float) -> PeriodicOrbit:
    """Orbit closest to a guess."""
    if state.shape != (6,):
        raise ValueError(f"a state has six components, got an array of shape {state.shape}")
    state = np.where(np.abs(state) < 1e-14, 0, state)
    shape = next((s for s in (_PLANE, _AXIS) if np.all(state[list(s.zero)] == 0)), _ANY)
    guess = np.r_[state[list(shape.free)], period / shape.turns]
    found = _solve(system, shape, guess, None, np.ones(len(guess)))
    if found is None:
        raise ValueError("there is no periodic orbit close to that state")
    return PeriodicOrbit(
        system, shape.state(found.unknowns), float(shape.turns * found.unknowns[-1])
    )


def _start(system: System, shape: _Shape, guess: Array, towards: Array, size: float) -> Family:
    """Family that goes from an approximate orbit in some direction."""
    scale = np.r_[np.full(len(guess) - 1, size), 1.0]
    first = _solve(system, shape, guess, _along(guess, towards), scale)
    if first is None:
        raise ValueError("the first orbit of the family was not found")
    direction = _tangent(np.vstack([first.slopes, shape.flat(first.unknowns)]) * scale)
    return Family(system, shape, first.unknowns, direction * np.sign(direction @ towards), scale)


def _branch(
    family: Family, shape: _Shape, mirror: bool, double: bool = False, skip: int = 0
) -> Family:
    """Family that crosses another one, with some symmetry and the same period or twice it.

    At the crossing, the equations have two directions without a change: the ones of both
    families. A determinant with the equations and the first direction is then zero.
    """
    # The crossing can be at an orbit that goes through one of the bodies.
    original, system = family.system, replace(family.system, radii=(0.0, 0.0))
    family = replace(family, system=system)
    old, scale = family._shape, family._scale

    def equations(found: _Solution, direction: Array) -> tuple[Array, Array]:
        state, end, matrix = old.state(found.unknowns), found.end, found.matrix
        time, change = found.unknowns[-1], direction[-1]
        if double:
            # The second half of a symmetric orbit is the first one backwards.
            matrix = np.linalg.inv(matrix * _MIRROR) * _MIRROR @ matrix
            end, time, change = state, 2 * time, 2 * change
        slopes = shape.equations(system, state, end, matrix)[1]
        known = np.r_[old.state(direction)[list(shape.free)], change]
        return np.r_[state[list(shape.free)], time], np.vstack([slopes * scale, known])

    before: tuple[Array, float] | None = None
    for found, direction in family._follow():
        value = float(np.linalg.det(equations(found, direction)[1]))
        if before is not None and before[1] * value < 0:
            if skip == 0:
                break
            skip -= 1
        before = found.unknowns, value
    else:
        raise ValueError("the family does not cross that one")
    # Find the zero with the method of Illinois.
    (low, below), (high, above), last = before, (found.unknowns, value), 0
    for _ in range(40):
        guess = low + below / (below - above) * (high - low)
        middle = _solve(system, old, guess, _along(guess, direction / scale), scale)
        if middle is None:
            raise ValueError("the start of the family was not found")
        rows = np.vstack([middle.slopes, old.flat(middle.unknowns)]) * scale
        tangent = _tangent(rows)
        first, table = equations(middle, tangent * np.sign(tangent @ direction))
        now = float(np.linalg.det(table))
        if abs(now) < 1e-9 * abs(value):
            break
        if below * now > 0:
            low, below, above, last = middle.unknowns, now, above / (1 + (last == 1)), 1
        else:
            high, above, below, last = middle.unknowns, now, below / (1 + (last == 2)), 2
    towards = _tangent(table)
    # The orbits of one half of the family are above the plane, and the others below.
    out = next(k for k, component in enumerate(shape.free) if component in (2, 5))
    towards *= np.sign(towards[out])
    # This direction is normal to the first family. The one of the new family can be another.
    guess = first + 0.01 * towards * scale
    close = _solve(system, shape, guess, _along(guess, towards / scale), scale)
    if close is None:
        raise ValueError("the first orbit of the family was not found")
    direction = (close.unknowns - first) / scale
    direction /= np.linalg.norm(direction)
    return Family(original, shape, first, direction, scale, mirror)


def _oscillations(system: System, point: Array) -> tuple[Array, list[NDArray[np.complex128]]]:
    """Frequencies of the small motions in the plane around a point, and their shapes."""
    plane = [0, 1, 3, 4]
    matrix = _slopes(system, np.r_[point, np.zeros(3)])[1][np.ix_(plane, plane)]
    values, vectors = np.linalg.eig(matrix)
    found = [k for k in np.argsort(values.imag) if values[k].imag > 1e-6 > abs(values[k].real)]
    return values[found].imag, [vectors[:, k] for k in found]


def _size(system: System, point: Array) -> float:
    """Distance from a Lagrange point to the closest body, the scale of its orbits."""
    return float(min(system.distances(point)))


def _hits(system: System, state: Array, time: float) -> bool:
    """Whether an orbit goes through one of the bodies."""
    if system.radii == (0, 0):
        return False
    try:
        return bool(system.propagate(state, time, 2, tolerance=1e-9).hit)
    except ValueError:  # it starts inside
        return True


def _along(guess: Array, direction: Array) -> Extra:
    """Equation of the plane through a guess that is normal to a direction."""
    return lambda unknowns: (float((unknowns - guess) @ direction), direction)


def _tangent(slopes: Array) -> Array:
    """Direction where the equations do not change."""
    return np.asarray(np.linalg.svd(slopes)[2][-1])


def _solve(
    system: System, shape: _Shape, guess: Array, extra: Extra | None, scale: Array
) -> _Solution | None:
    """Solve the equations of a periodic orbit, and another one, with the method of Newton.

    Without the other equation, it takes the solution that is closest to the guess. The result
    is None if it does not converge.
    """
    unknowns, flat = guess.copy(), shape.flat(guess)
    tolerance = 1e-8  # a rough integration is enough while the guess is far
    for iteration in range(1, 9):
        if unknowns[-1] <= 0:
            return None
        state = shape.state(unknowns)
        try:
            states, matrices = _variations(system, state, np.array([0, unknowns[-1]]), tolerance)
        except FloatingPointError:
            return None
        end, matrix = states[-1], matrices[-1]
        values, slopes = shape.equations(system, state, end, matrix)
        rows, right = [slopes, flat], [values, np.zeros(len(flat))]
        if extra is not None:
            value, gradient = extra(unknowns)
            rows, right = [*rows, gradient[None]], [*right, np.array([value])]
        # One of the equations can be redundant. Without the other one, a direction is also free.
        left, sizes, across = np.linalg.svd(np.vstack(rows) * scale, full_matrices=False)
        rank = len(unknowns) - (extra is None)
        parts = (left.T @ np.concatenate(right))[:rank] / sizes[:rank]
        change = -scale * (parts @ across[:rank])
        size = float(np.max(np.abs(change / scale)))
        # The error after this change is some hundred times its square.
        if size < 1e-7 and tolerance < 1e-8:
            return _Solution(unknowns + change, slopes, matrix, end, iteration)
        if size > 1:
            return None
        unknowns = unknowns + change
        tolerance = 1e-12 if size < 1e-3 else 1e-8
    return None


def _slopes(system: System, state: Array) -> tuple[Array, Array]:
    """Slope of a state, and its derivatives with the state."""
    change = system._variations(np.r_[state, np.eye(6).ravel()][:, None])[:, 0]
    return change[:6], change[6:].reshape(6, 6)


def _variations(
    system: System, state: Array, times: Array, tolerance: float = 1e-12
) -> tuple[Array, Array]:
    """States at some times, and their derivatives with the first one."""
    start = np.r_[state, np.eye(6).ravel()][:, None]
    frames = integrate(system._variations, start, times, tolerance)[0][..., 0]
    return frames[:, :6], frames[:, 6:].reshape(-1, 6, 6)
