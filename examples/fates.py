"""Where a stone thrown near the Moon ends up.

Each point is the start of a stone that moves around the Moon, in the direction of its rotation.
All have the same Jacobi constant. The colour is the end of the stone. Two close points can have
different ends, because the motion is chaotic.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from threebodykit import EARTH_MOON

IMAGES = Path(__file__).parent.parent / "docs" / "images"
MU = EARTH_MOON.ratio
JACOBI = 3.165
POINTS = 400
DAYS = 90
FATES = ["it hits the Moon", "it goes towards the Earth", "it goes away"]
COLOURS = ["#4a3aa7", "#1baf7a", "#eda100"]


def inside(states):
    """Return a positive number between L1 and L2, with some margin."""
    x = states[..., 0]
    return np.minimum(x - EARTH_MOON.points["L1"][0] + 0.03, EARTH_MOON.points["L2"][0] + 0.03 - x)


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    side = np.linspace(-0.15, 0.15, POINTS)
    x, y = np.meshgrid(1 - MU + side, side)
    states = np.stack([x, y, 0 * x, 0 * x, 0 * x, 0 * x], axis=-1)
    square = EARTH_MOON.jacobi(states) - JACOBI
    distance = EARTH_MOON.distances(states)[1]
    start = (square > 0) & (distance > EARTH_MOON.radii[1] / EARTH_MOON.length)
    start &= inside(states) > 0
    speed = np.sqrt(square[start]) / distance[start]
    states[start, 3] = -speed * y[start]
    states[start, 4] = speed * (x[start] - 1 + MU)
    time = DAYS * 86400 / EARTH_MOON.time
    stones = EARTH_MOON.propagate(states[start], time, 2, stop=inside, tolerance=1e-9)
    left = stones.last[:, 0] < 1 - MU
    fates = np.select(
        [stones.hit == 2, (stones.hit == 3) & left, stones.hit == 3], [0, 1, 2], np.nan
    )
    for number, fate in enumerate(FATES):
        print(f"{np.mean(fates == number):6.1%} {fate}")

    print(f"{np.mean(np.isnan(fates)):6.1%} it is still there after {DAYS} days")

    picture = np.full(x.shape, np.nan)
    picture[start] = fates
    fig, ax = plt.subplots(figsize=(6.6, 5.2), layout="constrained")
    limits = [1e3 * v for v in (-0.15 * 384.4, 0.15 * 384.4)]
    ax.imshow(
        picture,
        origin="lower",
        extent=(*limits, *limits),
        cmap=ListedColormap(COLOURS),
        vmin=-0.5,
        vmax=2.5,
        interpolation="nearest",
    )
    for fate, colour in zip(FATES, COLOURS, strict=True):
        ax.plot([], [], "s", color=colour, label=fate)
    ax.set(xlabel="Distance from the Moon (km), away from the Earth", ylabel="km")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncols=3, fontsize=9)
    fig.savefig(IMAGES / "fates.png", dpi=130)


if __name__ == "__main__":
    main()
