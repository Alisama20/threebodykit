"""Tubes that lead to the Moon without fuel.

The trajectories that leave a small orbit around L1, and the ones that arrive at it, cover two
tubes. A body inside a tube goes through the gate between the Earth and the Moon, and one
outside turns back. The bodies of this energy cannot enter the grey region.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from threebodykit import EARTH_MOON

IMAGES = Path(__file__).parent.parent / "docs" / "images"
MU = EARTH_MOON.ratio


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    orbit = EARTH_MOON.lyapunov("L1").find(jacobi=3.165)
    print(f"period {orbit.period * EARTH_MOON.time / 86400:.2f} days")
    print(f"an error grows {2 * orbit.stability:.0f} times in each one")

    fig, ax = plt.subplots(figsize=(9, 6.2), layout="constrained")
    x, y = np.meshgrid(np.linspace(-1.0, 1.35, 900), np.linspace(-0.8, 0.8, 600))
    allowed = EARTH_MOON.jacobi(np.stack([x, y, 0 * x], axis=-1))
    ax.contourf(x, y, allowed, levels=[0, orbit.jacobi], colors=["0.86"])
    for stable, colour, name in ((False, "#eb6834", "leave"), (True, "#2a78d6", "arrive")):
        for side, time in ((1, 3.3), (-1, 4.2)):
            tube = orbit.manifold(time, count=60, stable=stable, side=side)
            label = [f"trajectories that {name}"] + 59 * [None] if side == 1 else None
            ax.plot(tube.states[..., 0], tube.states[..., 1], color=colour, lw=0.5, label=label)
    path = orbit.trajectory().states
    ax.plot(path[:, 0], path[:, 1], color="0.1", lw=2, label="orbit around L1")
    for x, size, colour, name in ((-MU, 16, "#1baf7a", "Earth"), (1 - MU, 7, "0.45", "Moon")):
        ax.plot(x, 0, "o", ms=size, color=colour, zorder=5)
        ax.annotate(name, (x, 0), (0, 14), textcoords="offset points", ha="center")
    ax.set(aspect="equal", xlim=(-1.0, 1.35), ylim=(-0.8, 0.8))
    ax.set(xlabel="x (distance from the Earth to the Moon)", ylabel="y")
    ax.legend(frameon=False, loc="lower right", ncols=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(IMAGES / "tubes.png", dpi=130)


if __name__ == "__main__":
    main()
