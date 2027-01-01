"""Halo orbits that do not exist with the real Moon.

An ideal orbit goes on forever. With the real Moon some of them cannot repeat even a few times, and
it is not because of the method. Park and Howell (2024) explain it: the distance to the Moon changes
each month, and the orbits with a period close to a third of a month get out of step. They give the
range from 8.6 to 11.0 days.

Here the program tries to follow each orbit 12 turns, from three dates.
"""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from threebodykit import EARTH_MOON, Sky

IMAGES = Path(__file__).parent.parent / "docs" / "images"
DATES = ["2027-01-10", "2028-05-20", "2030-09-01"]
PERIODS = np.r_[7:8.5:0.5, 8.5:11.6:0.25, 12:14.6:0.5]
FIRST, LAST = 8.6, 11.0  # published


def exists(days, date):
    orbit = EARTH_MOON.halo("L2", north=False).find(period=days * 86400 / EARTH_MOON.time)
    try:
        Sky().follow(orbit, date, turns=12)
    except ValueError:
        return False
    return True


def main():
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        found = pool.map(exists, np.repeat(PERIODS, len(DATES)), DATES * len(PERIODS))
        found = np.reshape(list(found), (len(PERIODS), len(DATES)))
    print("period (days)   dates with a trajectory of 12 turns, of 3")
    for days, row in zip(PERIODS, found, strict=True):
        print(f"{days:13.2f}   {row.sum()}")
    inside = (PERIODS > FIRST) & (PERIODS <= LAST)
    print(f"inside the published range: {found[inside].mean():.0%}")
    print(f"outside: {found[~inside].mean():.0%}")
    assert found[inside].mean() < 0.35
    assert found[~inside].mean() > 0.9
    draw(found)


def draw(found):
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    ax.axvspan(FIRST, LAST, color="#eb6834", alpha=0.18, lw=0, label="lost, Park and Howell (2024)")
    ax.bar(PERIODS, found.sum(1), width=0.17, color="#2a78d6", label="found here")
    ax.set(xlabel="Period of the ideal orbit (days)", ylabel="Dates with a trajectory, of 3")
    ax.set_yticks(range(4))
    ax.set_ylim(0, 4.1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncols=2, loc="upper left")
    fig.savefig(IMAGES / "lost_halos.png", dpi=130)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
