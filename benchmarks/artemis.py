"""Two flights around the Moon: the burns of Artemis I, and the way of Artemis II.

The trajectories are the public ones of Horizons, of the Jet Propulsion Laboratory.

**Artemis I (2022).** The program only knows where the ship was every 10 minutes. It finds when the
engines were on and how much they changed the velocity. The European Space Agency, which makes the
engines, published the burns that the ship did. The program also finds other changes, which are not
in that list: most of them are smaller than 0.4 m/s.

**Artemis II (2026).** From one state after the large burn that leaves the Earth, the program
follows the ship for a week without its engines. The real one corrected its way a little. The same
with a Moon that goes around in a circle shows why the real one matters.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from flights import read

from threebodykit import EARTH_MOON, Sky

IMAGES = Path(__file__).parent.parent / "docs" / "images"
# Start in UTC, seconds, and change of velocity in m/s. https://blogs.esa.int/orion/?p=12529
PUBLISHED = [
    ("2022-11-16T14:32:39", 30, 34.94837),
    ("2022-11-17T11:32:39", 8, 0.222504),
    ("2022-11-20T12:12:44", 5.7, 0.871728),
    ("2022-11-21T06:44:14", 8, 0.21336),
    ("2022-11-21T12:44:14", 149.65, 179.576),
    ("2022-11-22T06:02:44", 6, 0.978408),
    ("2022-11-24T21:52:28", 16, 2.679192),
    ("2022-11-25T21:52:28", 88, 110.6),
    ("2022-11-26T21:52:28", 2, 0.018288),
    ("2022-11-30T21:53:57", 100, 13.22222),
    ("2022-12-01T21:53:56", 105, 138.4798),
    ("2022-12-02T03:53:56", 5, 0.146304),
    ("2022-12-04T16:43:20", 17, 0.521208),
    ("2022-12-05T10:43:20", 20.1, 0.621792),
    ("2022-12-05T16:43:19", 207, 293.0317),
    ("2022-12-06T10:43:20", 5.7, 0.164592),
    ("2022-12-10T20:20:13", 7.2, 1.563624),
    ("2022-12-11T12:20:13", 8.4, 0.33528),
]


def artemis_1():
    """Burns of the list that the program finds, and the others."""
    found = Sky().burns(*read("artemis_1"))
    print("burn of Artemis I   published (m/s)     found   difference   seconds from its middle")
    pairs, used, times = [], set(), []
    for start, length, size in PUBLISHED:
        late = (found.dates - np.datetime64(start)) / np.timedelta64(1, "s") - length / 2
        row = int(np.argmin(np.abs(late)))
        pairs.append((size, found.sizes[row]))
        times.append(abs(late[row]))
        used.add(row)
        change = 100 * (found.sizes[row] / size - 1)
        print(f"{start}  {size:15.3f}  {found.sizes[row]:8.3f}  {change:9.1f} %  {late[row]:8.1f}")
        assert abs(found.sizes[row] - size) < max(0.08, 2e-3 * size)
    print(f"in the middle, {np.median(times):.1f} seconds from the published time")
    assert np.sort(times)[-2] < 3
    assert len(used) == len(PUBLISHED)
    others = np.delete(found.sizes, list(used))
    print(f"other changes: {len(others)}, the median one of {np.median(others):.2f} m/s, and")
    print("the largest ones of", ", ".join(f"{x:.2f}" for x in np.sort(others)[:-4:-1]), "m/s")
    return np.array(pairs)


def artemis_2():
    """Real way of the ship, and the calculated one with the real Moon and with a circular one."""
    dates, states = read("artemis_2")
    first = int(np.searchsorted(dates, np.datetime64("2026-04-03T00:10")))
    dates, states = dates[first:], states[first:]
    sky = Sky(area=0.004)
    days = (dates[-1] - dates[0]) / np.timedelta64(1, "D")
    flight = sky.propagate(states[0], dates[0], days, frames=len(dates))
    circular = EARTH_MOON.propagate(
        flight.rotating()[0], days * 86400 / EARTH_MOON.time, frames=len(dates)
    )
    moon = sky.states("moon", dates)[:, :3]
    print(f"\nArtemis II from {dates[0]} UTC, without engines")
    print("                 height over the Moon (km)      date    farthest from the Earth (km)")
    rows = {"real": states, "this package": flight.states}
    for name, way in rows.items():
        near = np.linalg.norm(way[:, :3] - moon, axis=1)
        k = int(np.argmin(near))
        far = np.linalg.norm(way[:, :3], axis=1).max()
        print(f"{name:16} {near[k] - 1737.4:25.0f}  {str(dates[k])[5:16]}  {far:10.0f}")
    heights = EARTH_MOON.distances(circular.states)[1] * EARTH_MOON.length - 1737.4
    k = int(np.nanargmin(heights))
    print(f"{'circular Moon':16} {heights[k]:25.0f}  {str(dates[k])[5:16]}")
    near = [np.linalg.norm(way[:, :3] - moon, axis=1).min() for way in rows.values()]
    assert abs(near[1] - near[0]) < 100
    for day in (1, 2, 3):
        row = 144 * day
        error = np.linalg.norm(flight.states[row, :3] - states[row, :3])
        print(f"error after {day} days: {error:.0f} km")
    return states, flight, circular


def draw(pairs, states, flight, circular):
    fig, (way, chart) = plt.subplots(
        1, 2, figsize=(11, 4.2), width_ratios=[1.75, 1], layout="constrained"
    )
    # The plane of the flight: one axis to the Moon when the ship is there.
    moon = flight.sky.states("moon", flight.dates)[:, :3]
    k = int(np.argmin(np.linalg.norm(states[:, :3] - moon, axis=1)))
    x = moon[k] / np.linalg.norm(moon[k])
    y = np.cross(np.cross(states[0, :3], states[0, 3:]), x)
    y /= np.linalg.norm(y)
    # The circular Moon starts in the same direction as the real one.
    start = flight.sky.states("moon", flight.dates[0])
    axes = np.array([start[:3], np.zeros(3), np.cross(start[:3], start[3:])])
    axes[1] = np.cross(axes[2], axes[0])
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    turned = circular.inertial(centre="primary")[:, :3] * EARTH_MOON.length @ axes
    lines = [
        (turned, "--", "#8a8a85", 1.5, "calculated, circular Moon"),
        (flight.states[:, :3], "-", "#2a78d6", 2.5, "calculated, this package"),
        (states[::36, :3], "o", "#eb6834", 4, "the real one, each 6 hours"),
    ]
    for points, mark, colour, size, label in lines:
        way.plot(
            points @ x / 1e3, points @ y / 1e3, mark, color=colour, lw=size, ms=size, label=label
        )
    way.plot(0, 0, "o", color="#3b6ea5", ms=9)
    way.annotate("Earth", (0, 0), (8, -18), textcoords="offset points")
    way.plot(moon[k] @ x / 1e3, 0, "o", color="0.55", ms=6)
    way.annotate("Moon", (moon[k] @ x / 1e3, 0), (-16, -24), textcoords="offset points")
    way.set(xlabel="1000 km", ylabel="1000 km", title="Artemis II around the Moon, without engines")
    way.set(xlim=(-30, 470), ylim=(-120, 160), aspect="equal")
    way.legend(frameon=False, loc="upper left")
    ends = [0.01, 500]
    chart.loglog(ends, ends, color="0.75", lw=1.5, label="equal")
    chart.loglog(*pairs.T, "o", color="#2a78d6", ms=6, label="18 burns")
    chart.set(xlabel="Published change of velocity (m/s)", ylabel="Found in the trajectory (m/s)")
    chart.set_title("Burns of Artemis I")
    chart.grid(color="0.92")
    chart.legend(frameon=False)
    for ax in (way, chart):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(IMAGES / "artemis.png", dpi=130)


if __name__ == "__main__":
    burns = artemis_1()
    draw(burns, *artemis_2())
