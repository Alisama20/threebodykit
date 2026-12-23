"""Families of periodic orbits of the Earth and the Moon, in space.

Each panel has some orbits of one family. The colour goes from the first to the last.
"""

from itertools import islice
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from threebodykit import EARTH_MOON

IMAGES = Path(__file__).parent.parent / "docs" / "images"
# Name, family, orbits to compute and orbits to skip between two drawn ones.
FAMILIES = [
    ("Lyapunov, L1", EARTH_MOON.lyapunov("L1"), 16, 1),
    ("Halo, L2", EARTH_MOON.halo("L2"), 20, 1),
    ("Vertical, L1", EARTH_MOON.vertical("L1"), 26, 2),
    ("Axial, L1", EARTH_MOON.axial("L1"), 26, 2),
    ("Butterfly", EARTH_MOON.butterfly(), 21, 3),
    ("Distant retrograde", EARTH_MOON.retrograde(), 26, 2),
    ("Short period, L4", EARTH_MOON.short_period("L4"), 16, 1),
    ("Vertical, L4", EARTH_MOON.vertical("L4"), 20, 1),
]


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(12, 6), layout="constrained")
    for place, (name, family, count, skip) in enumerate(FAMILIES, start=1):
        ax = fig.add_subplot(2, 4, place, projection="3d")
        orbits = list(islice(family, 0, count, skip + 1))
        colours = plt.cm.viridis(np.linspace(0, 0.9, len(orbits)))
        for orbit, colour in zip(orbits, colours, strict=True):
            ax.plot(*orbit.trajectory(400).states[:, :3].T, color=colour, lw=1)
        ax.plot(1 - EARTH_MOON.ratio, 0, 0, "o", color="0.45", ms=4)
        if ax.get_xlim()[0] < 0:
            ax.plot(-EARTH_MOON.ratio, 0, 0, "o", color="#2a78d6", ms=7)
        sides = [np.ptp(limits) for limits in (ax.get_xlim(), ax.get_ylim(), ax.get_zlim())]
        # A flat family has no height, but the axes need some.
        zoom = 1.05 if sides[2] == max(sides) else 1.45
        flat = sides[2] < 0.2 * max(sides) and np.ptp(orbits[-1].trajectory().states[:, 2]) == 0
        ax.set_box_aspect((*sides[:2], 0.05 * max(sides) if flat else sides[2]), zoom=zoom)
        ax.set_title(name)
        ax.view_init(22, -65)
        ax.set_axis_off()
        print(f"{name}: periods from {orbits[0].period:.2f} to {orbits[-1].period:.2f}")
    fig.savefig(IMAGES / "families.png", dpi=110)


if __name__ == "__main__":
    main()
