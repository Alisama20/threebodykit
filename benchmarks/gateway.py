"""Fuel to stay for a year in the orbit of the Gateway station, against a study and a real ship.

The orbit goes around L2 in 6.5 days and passes 1500 km above the Moon. With the real Moon and Sun
it still exists. An error grows slowly there, so a small burn in each turn is enough. How small
depends on how well the position and the velocity are known.

Davis et al. (2017) simulated the same orbit, with the errors of the table. I read them as three
standard deviations of each component. They only control one number when the ship passes by the
Moon, and not its whole state, so it can go away from the route and they need less fuel. With
another method, in an orbit that passes a bit higher, they need 2.4 and 8.4 m/s.

CAPSTONE, a ship of 25 kg, arrived at this orbit in November 2022. The program finds its burns in
its public trajectory.
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from flights import read

from threebodykit import EARTH_MOON, Sky

IMAGES = Path(__file__).parent.parent / "docs" / "images"
POINTS = range(0, 56 * 11 + 1, 11)  # the ones farthest from the Moon
# Mean fuel in m/s for a year, table 7 of their paper, for 3233 km from the centre of the Moon.
PUBLISHED = {1: 0.19, 10: 1.88, 100: 20.13}


def fuel():
    orbit = EARTH_MOON.halo("L2", north=False).find(period=1.5)
    start = time.perf_counter()
    route = Sky(area=0.004).follow(orbit, "2027-03-01", turns=56)
    print(f"56 turns, until {str(route.dates[-1])[:10]}, in {time.perf_counter() - start:.0f} s")
    flight = route.flight(frames=40)
    heights = np.linalg.norm(flight.about("moon")[:, :3], axis=1)
    lowest = np.array([part.min() for part in np.array_split(heights, 56)])
    ideal = EARTH_MOON.distances(orbit.trajectory(2000).states)[1].min() * EARTH_MOON.length
    print(f"closest to the centre of the Moon: {lowest.min():.0f} to {lowest.max():.0f} km")
    print(f"closest in the ideal orbit: {ideal:.0f} km")
    assert route.jumps.max() < 1e-4
    print("\nerror of position and velocity (3 sigma)   fuel (m/s in a year)   Davis et al.")
    for size, published in PUBLISHED.items():
        simulated = route.keep(POINTS, size / 3, size / 300, burn_error=0.01, seed=1).per_year
        print(f"{size:4} km, {size:4} cm/s {simulated.mean():37.2f} {published:14.2f}")
        assert 1 < simulated.mean() / published < 1.6
    return orbit, route, flight


def capstone():
    dates, states = read("capstone")
    found = Sky().burns(dates, states, centre="moon")
    print("\nCAPSTONE  burns   fuel (m/s)   largest (m/s)")
    years = found.dates.astype("datetime64[Y]")
    for year in np.unique(years)[1:]:
        sizes = found.sizes[years == year]
        print(f"{year} {len(sizes):10} {sizes.sum():12.1f} {sizes.max():15.2f}")
    whole = found.sizes.sum() / ((dates[-1] - dates[0]) / np.timedelta64(1, "D") / 365.25)
    print(f"mean: {whole:.1f} m/s in a year")
    assert 5 < whole < 7
    return found


def draw(orbit, route, flight, found):
    fig, (side, front, chart) = plt.subplots(
        1, 3, figsize=(10.5, 4.6), width_ratios=[0.55, 1, 1.5], layout="constrained"
    )
    thousands = EARTH_MOON.length / 1e3
    moon = np.array([1 - EARTH_MOON.ratio, 0, 0])
    lines = [
        (flight.rotating()[:, :3], "#2a78d6", 0.5, "a real year"),
        (orbit.trajectory(1000).states[:, :3], "#eb6834", 2, "ideal orbit"),
    ]
    for ax, axis, name, title in (
        (side, 0, "away from the Earth", "From the side"),
        (front, 1, "along the path of the Moon", "From the Earth"),
    ):
        for points, colour, width, label in lines:
            x, z = ((points - moon) * thousands)[:, [axis, 2]].T
            ax.plot(x, z, color=colour, lw=width)
            ax.plot([], [], color=colour, lw=2, label=label)
        ax.plot(0, 0, "o", color="0.55", ms=6)
        ax.set(xlabel=name, title=title, aspect="equal")
    side.set(ylabel="to the north (1000 km)")
    front.legend(frameon=False, loc="center")

    for error, colour in ((10, "#1baf7a"), (30, "#2a78d6")):
        fuel = route.keep(POINTS, error / 3, error / 300, seed=1)
        days = (fuel.dates - fuel.dates[0]) / np.timedelta64(1, "D")
        low, middle, high = np.percentile(np.cumsum(fuel.burns, axis=1), [5, 50, 95], axis=0)
        chart.fill_between(days, low, high, color=colour, alpha=0.25, lw=0)
        label = f"simulated, error of {error} km and {error} cm/s"
        chart.plot(days, middle, color=colour, lw=2, label=label)
    for year, mark in ((2023, ":"), (2024, "--"), (2025, "-")):
        begin = np.datetime64(f"{year}-01-01")
        inside = (found.dates >= begin) & (found.dates < begin + np.timedelta64(365, "D"))
        days = (found.dates[inside] - begin) / np.timedelta64(1, "D")
        total = np.cumsum(found.sizes[inside])
        chart.step(
            np.r_[0, days, 365], np.r_[0, total, total[-1]], mark, where="post", color="#3c3c3a",
            lw=1.5, label=f"CAPSTONE, {year}",
        )  # fmt: skip
    chart.set(xlabel="Days", ylabel="m/s", title="Fuel to stay there", ylim=(0, 13))
    chart.legend(frameon=False, loc="upper left")
    chart.grid(color="0.92")
    for ax in (side, front, chart):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(IMAGES / "gateway.png", dpi=130)


if __name__ == "__main__":
    draw(*fuel(), capstone())
