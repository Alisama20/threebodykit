"""A trip around the Moon that comes back to the Earth without its engine, as in Apollo 13.

The path is symmetric, so it is enough to start behind the Moon. The speed there is the one that
brings the ship to 185 km above the ground.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.optimize import brentq

from threebodykit import EARTH_MOON

IMAGES = Path(__file__).parent.parent / "docs" / "images"
MU = EARTH_MOON.ratio
KM = 1 / EARTH_MOON.length
DAY = 86400 / EARTH_MOON.time
ABOVE_MOON, ABOVE_EARTH = 254, 185  # km


def approach(state):
    """Return a positive number while the ship gets closer to the Earth."""
    return -(state[..., 0] + MU) * state[..., 3] - state[..., 1] * state[..., 4]


def return_from(speed):
    """Trip from behind the Moon to the closest point to the Earth."""
    x = 1 - MU + (EARTH_MOON.radii[1] + ABOVE_MOON) * KM
    start = [x, 0, 0, 0, -speed / EARTH_MOON.speed, 0]
    return EARTH_MOON.propagate(start, 8 * DAY, stop=approach)


def height(speed):
    return EARTH_MOON.distances(return_from(speed).last)[0] / KM - EARTH_MOON.radii[0]


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    speeds = np.linspace(2.45, 2.75, 31)
    heights = np.array([height(speed) for speed in speeds])
    k = np.flatnonzero((heights[:-1] > ABOVE_EARTH) != (heights[1:] > ABOVE_EARTH))[0]
    speed = brentq(lambda v: height(v) - ABOVE_EARTH, speeds[k], speeds[k + 1], xtol=1e-9)
    half = return_from(speed)
    # The way out is the way back with y in place of -y, and backwards.
    start = half.last * [1, -1, 1, -1, 1, 1]
    trip = EARTH_MOON.propagate(start, 2 * half.duration, 181)
    launch = EARTH_MOON.to_inertial(start, 0.0, "primary")
    print(f"{speed:.3f} km/s behind the Moon, {ABOVE_MOON} km above it")
    print(f"{np.linalg.norm(launch[3:]) * EARTH_MOON.speed:.2f} km/s at the start")
    print(f"{2 * half.duration / DAY:.1f} days, back at {height(speed):.0f} km from the ground")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
    fixed = trip.inertial("primary")
    moon = EARTH_MOON.to_inertial(np.tile([1 - MU, 0, 0, 0, 0, 0], (181, 1)), trip.times, "primary")
    paths = (trip.states + np.array([MU, 0, 0, 0, 0, 0]), fixed)
    bodies = (np.tile([1.0, 0], (181, 1)), moon[:, :2])
    titles = ("Axes that turn with the Moon", "Fixed axes")
    drawn = []
    for ax, path, body, title in zip(axes, paths, bodies, titles, strict=True):
        ax.plot(*path[:, :2].T, color="0.85", lw=1)
        ax.plot(0, 0, "o", color="#1baf7a", ms=12)
        ship = ax.plot([], [], color="#2a78d6", lw=2)[0]
        dot = ax.plot([], [], "o", color="#2a78d6", ms=5)[0]
        disc = ax.plot([], [], "o", color="0.45", ms=7)[0]
        drawn.append((ship, dot, disc, path, body))
        ax.set(aspect="equal", title=title)
        ax.axis("off")
    axes[0].set(xlim=(-0.15, 1.15), ylim=(-0.5, 0.5))
    axes[1].set(xlim=(-0.35, 0.95), ylim=(-0.1, 0.9))
    clock = axes[0].text(-0.1, -0.45, "")

    def draw(frame):
        for ship, dot, disc, path, body in drawn:
            ship.set_data(*path[: frame + 1, :2].T)
            dot.set_data(*path[frame : frame + 1, :2].T)
            disc.set_data(*body[frame : frame + 1].T)
        clock.set_text(f"day {trip.times[frame] / DAY:.1f}")

    movie = FuncAnimation(fig, draw, frames=[*range(181), *[180] * 20])
    movie.save(IMAGES / "free_return.gif", writer=PillowWriter(fps=20), dpi=80)


if __name__ == "__main__":
    main()
