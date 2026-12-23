"""Halo orbits around L1 and L2. Seen from the Earth, some look like a halo around the Moon.

The red one is the orbit planned for the Gateway station. It is almost stable, and it makes nine
turns in two months of the Moon, so it can stay out of the shadow of the Earth.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from threebodykit import EARTH_MOON

IMAGES = Path(__file__).parent.parent / "docs" / "images"
DAY = 86400 / EARTH_MOON.time
# A month from new moon to new moon, over the time that the Moon takes to go around.
MONTH = 29.530589 / 27.321661 * 2 * np.pi


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(10, 4.6), layout="constrained")
    space = fig.add_subplot(1, 2, 1, projection="3d")
    chart = fig.add_subplot(1, 2, 2)
    for point, colour in (("L1", "#2a78d6"), ("L2", "#1baf7a")):
        days, stability = [], []
        for number, orbit in enumerate(EARTH_MOON.halo(point, north=False)):
            days.append(orbit.period / DAY)
            stability.append(orbit.stability)
            if number % 2 == 0:
                x, y, z = (orbit.trajectory(300).states[:, :3] * EARTH_MOON.length / 1e3).T
                space.plot(x, y, z, color=colour, lw=0.7)
            if number == 40:
                break
        chart.semilogy(days, stability, "o-", ms=3, color=colour, lw=2, label=f"around {point}")
        x = EARTH_MOON.points[point][0] * EARTH_MOON.length / 1e3
        space.plot(x, 0, 0, "x", color=colour)

    gateway = EARTH_MOON.halo("L2", north=False).find(period=2 / 9 * MONTH)
    path = gateway.trajectory(1000)
    space.plot(*(path.states[:, :3] * EARTH_MOON.length / 1e3).T, color="#e34948", lw=2)
    chart.plot(gateway.period / DAY, gateway.stability, "o", color="#e34948", label="Gateway")
    heights = EARTH_MOON.distances(path.states)[1] * EARTH_MOON.length
    print(f"Gateway: {gateway.period / DAY:.2f} days, stability {gateway.stability:.2f}")
    print(f"from {heights.min():.0f} to {heights.max():.0f} km from the centre of the Moon")
    moon = (1 - EARTH_MOON.ratio) * EARTH_MOON.length / 1e3
    space.plot(moon, 0, 0, "o", color="0.45", ms=6)
    space.set(xlabel="x (1000 km)", ylabel="y", zlabel="z", aspect="equal")
    space.view_init(18, -60)
    chart.set(xlabel="Period (days)", ylabel="Stability index, 1 if it is stable")
    chart.grid(color="0.92")
    chart.spines[["top", "right"]].set_visible(False)
    chart.legend(frameon=False)
    fig.savefig(IMAGES / "halo.png", dpi=130)


if __name__ == "__main__":
    main()
