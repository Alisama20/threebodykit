"""Integration of many trajectories at once, each one with its own step."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import DOP853

Array = NDArray[np.float64]

# Coefficients of the method of Dormand and Prince of order 8, with its interpolation of
# order 7. The class of SciPy that has them integrates only one system, with one step.
_STAGES = 12
_A, _B, _E3, _E5, _D, _EXTRA = (
    DOP853.A,
    DOP853.B,
    DOP853.E3,
    DOP853.E5,
    DOP853.D,
    DOP853.A_EXTRA,
)


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def integrate(
    slope: Callable[[Array], Array],
    start: Array,
    times: Array,
    tolerance: float,
    borders: Callable[[Array], Array] | None = None,
) -> tuple[Array, Array, Array, NDArray[np.intp]]:
    """Integrate dy/dt = slope(y) for each column of ``start``.

    Parameters
    ----------
    slope
        Function of an array with one column per trajectory.
    start
        First state of each trajectory.
    times
        Times to save, from zero, all with the same sign. The integration ends at the last.
    tolerance
        Largest error of a step, relative to each component, or absolute if it is below one.
    borders
        Function of the states with one row per border. A trajectory stops when a row goes from
        positive to negative.

    Returns
    -------
    frames : ndarray
        States at each time, as (time, component, trajectory), and NaN after the end.
    last, end : ndarray
        Last state and time of each trajectory.
    border : ndarray
        Row of the border that stopped it, or -1.
    """
    size, count = start.shape
    frames = np.full((len(times), size, count), np.nan)
    frames[0] = start
    last, end = start.copy(), np.full(count, times[-1])
    stopped = np.full(count, -1)
    direction = np.sign(times[-1])
    clock = np.abs(times)
    if direction == 0:
        frames[:] = start
        return frames, last, end, stopped

    who = np.arange(count)
    y, t = start.copy(), np.zeros(count)
    f = direction * slope(y)
    step = _first_step(y, f, tolerance, clock[-1])
    following = np.ones(count, dtype=np.intp)  # next time to save
    sides = None if borders is None else borders(y)
    stages = np.empty((_STAGES + 4, size, count))
    while len(who):
        h = np.minimum(step, clock[-1] - t)
        k = stages[..., : len(who)]
        k[0] = f
        for s in range(1, _STAGES):
            k[s] = direction * slope(y + h * np.tensordot(_A[s, :s], k[:s], 1))
        new = y + h * np.tensordot(_B, k[:_STAGES], 1)
        k[_STAGES] = direction * slope(new)

        scale = tolerance * np.maximum(1.0, np.maximum(np.abs(y), np.abs(new)))
        fifth = np.sum((np.tensordot(_E5, k[: _STAGES + 1], 1) / scale) ** 2, axis=0)
        third = np.sum((np.tensordot(_E3, k[: _STAGES + 1], 1) / scale) ** 2, axis=0)
        error = h * fifth / np.sqrt(np.maximum((fifth + 0.01 * third) * size, 1e-300))
        # A trajectory that is not finite fails, and tries again with a shorter step.
        error = np.where(np.isfinite(error), error, 1e10)
        step = h * np.clip(0.9 * np.maximum(error, 1e-16) ** -0.125, 0.2, 10)
        good = error <= 1
        if not np.all(step >= 1e-14 * np.maximum(1.0, t)):
            raise FloatingPointError("a trajectory goes through one of the bodies")

        ahead = np.where(good, t + h, t)
        finished = ahead >= clock[-1] * (1 - 1e-15)
        saves = good & (following < len(clock))
        saves &= clock[np.minimum(following, len(clock) - 1)] <= ahead * (1 + 1e-15)
        crossed = None
        if borders is not None and sides is not None:
            after = borders(new)
            crossed = good & (sides > 0) & (after <= 0)
            sides = np.where(good, after, sides)
            crosses = np.any(crossed, axis=0)
        else:
            crosses = np.zeros_like(good)
        # The interpolation needs three more slopes, so it is only for the ones that use it.
        used = np.flatnonzero(saves | crosses)
        if len(used):
            curve = _Interpolation(
                slope, y[:, used], new[:, used], h[used], k[..., used], direction
            )
            limit = ahead[used]
            if borders is not None and crossed is not None and np.any(crosses):
                columns = np.flatnonzero(crosses[used])
                ends = used[columns]
                part, row = _crossing(curve, columns, borders, crossed[:, ends])
                limit[columns] = t[ends] + part * h[ends]
                stopped[who[ends]], end[who[ends]] = row, direction * limit[columns]
                last[:, who[ends]] = curve(part, columns)
            while True:
                index = np.minimum(following[used], len(clock) - 1)
                due = (following[used] < len(clock)) & (clock[index] <= limit * (1 + 1e-15))
                if not np.any(due):
                    break
                columns, index = np.flatnonzero(due), index[due]
                part = (clock[index] - t[used[columns]]) / h[used[columns]]
                frames[index, :, who[used[columns]]] = curve(part, columns).T
                following[used[columns]] += 1

        y = np.where(good, new, y)
        f = np.where(good, k[_STAGES], f)
        t = ahead
        done = finished & good & ~crosses
        last[:, who[done]] = y[:, done]
        stay = ~(done | crosses)
        if not np.all(stay):
            who, y, f, t, step = who[stay], y[:, stay], f[:, stay], t[stay], step[stay]
            following = following[stay]
            sides = None if sides is None else sides[:, stay]
    return frames, last, end, stopped


def _first_step(y: Array, f: Array, tolerance: float, longest: float) -> Array:
    """Step for a change of the state that is small, from the size of its slope."""
    speed = np.max(np.abs(f) / np.maximum(1.0, np.abs(y)), axis=0)
    guess = tolerance**0.125 / np.maximum(speed, 1e-3)
    return np.asarray(np.minimum(0.1 * guess, longest))


class _Interpolation:
    """Polynomials of degree 7 inside a step."""

    def __init__(
        self,
        slope: Callable[[Array], Array],
        old: Array,
        new: Array,
        h: Array,
        k: Array,
        direction: float,
    ) -> None:
        for s, row in enumerate(_EXTRA, start=_STAGES + 1):
            k[s] = direction * slope(old + h * np.tensordot(row[:s], k[:s], 1))
        change = new - old
        first = h * k[0] - change
        second = 2 * change - h * (k[_STAGES] + k[0])
        self.terms = np.stack([change, first, second, *(h * np.tensordot(_D, k, 1))])
        self.old = old

    def __call__(self, part: Array, columns: NDArray[np.intp]) -> Array:
        """States at a fraction of the step of some columns."""
        result = np.zeros((len(self.old), len(columns)))
        for i, term in enumerate(self.terms[::-1]):
            result += term[:, columns]
            result *= part if i % 2 == 0 else 1 - part
        return np.asarray(result + self.old[:, columns])


def _crossing(
    curve: _Interpolation,
    columns: NDArray[np.intp],
    borders: Callable[[Array], Array],
    crossed: NDArray[np.bool_],
) -> tuple[Array, NDArray[np.intp]]:
    """Fraction of the step where each trajectory reaches the first of its borders."""
    low, high = np.zeros(len(columns)), np.ones(len(columns))
    for _ in range(50):
        middle = (low + high) / 2
        beyond = crossed & (borders(curve(middle, columns)) <= 0)
        found = np.any(beyond, axis=0)
        crossed = np.where(found, beyond, crossed)
        low, high = np.where(found, low, middle), np.where(found, middle, high)
    return high, np.argmax(crossed, axis=0)
