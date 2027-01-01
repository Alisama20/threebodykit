from itertools import pairwise

import numpy as np
import pytest

from threebodykit import EARTH_MOON, SUN_EARTH, Sky, System
from threebodykit.sky import _arcs, _axes, _dates, _days, _gains, _product, _smallest_change

# States in km and km/s from Horizons, of the Jet Propulsion Laboratory, at dates in UTC.
# https://ssd.jpl.nasa.gov/horizons/
MOON = {
    "2001-02-03T04:05": (
        *(1.635893819611672e05, 3.177361092436134e05, 1.131782763368181e05),
        *(-9.642378020049333e-01, 3.337821736109773e-01, 2.273316938547383e-01),
    ),
    "2026-04-06T23:00": (
        *(-1.293346632826564e05, -3.359701993602162e05, -1.852724049935227e05),
        *(9.154011616627741e-01, -2.916811933849959e-01, -1.212552992205674e-01),
    ),
    "2045-10-01T00:00": (
        *(1.744589935941861e05, 2.999854190713218e05, 1.667912952966270e05),
        *(-9.264649131377228e-01, 3.998984320212342e-01, 1.486613033459915e-01),
    ),
}
SUN = {
    "2001-02-03T04:05": (1.031441835058737e08, -9.668136625121848e07, -4.191654923273989e07),
    "2026-04-06T23:00": (1.433412436134877e08, 3.966596131052631e07, 1.719312051382374e07),
    "2045-10-01T00:00": (-1.484789989089294e08, -1.815815213749843e07, -7.868388432543899e06),
}
# Artemis II after it left the Earth, without engines, and its real pass by the Moon.
SHIP = np.array([-94843.5, -161874.6, -89234.2, -0.3379, -1.2392, -0.6753])
LEFT = np.datetime64("2026-04-04T00:18:51")


@pytest.fixture(scope="module")
def halo():
    return EARTH_MOON.halo("L2", north=False).find(period=3.0)


@pytest.fixture(scope="module")
def route(halo):
    return Sky(area=0.01).follow(halo, "2027-03-01", turns=6)


def test_positions():
    sky = Sky()
    moon = sky.states("moon", list(MOON))
    np.testing.assert_allclose(moon[:, :3], np.array(list(MOON.values()))[:, :3], atol=0.004)
    np.testing.assert_allclose(moon[:, 3:], np.array(list(MOON.values()))[:, 3:], atol=1e-7)
    sun = sky.states("sun", list(SUN))
    np.testing.assert_allclose(sun[:, :3], list(SUN.values()), atol=0.5)
    np.testing.assert_array_equal(sky.states("earth", "2026-01-01"), np.zeros(6))


def test_velocities():
    sky, step = Sky(), np.timedelta64(60, "s")
    date = np.datetime64("2033-05-06T07:08")
    for body in ("moon", "sun"):
        before, middle, after = sky.states(body, date + step * np.arange(-1, 2))
        np.testing.assert_allclose((after - before)[:3] / 120, middle[3:], rtol=1e-6)


def test_dates():
    assert _days("2000-01-01T11:58:55.816") == pytest.approx(0, abs=1e-10)
    # A second was added at the end of 2016.
    day = np.diff(_days(["2016-12-31T00:00", "2017-01-01T00:00"]))[0]
    assert day == pytest.approx(1 + 1 / 86400, abs=1e-10)
    dates = np.array(["1995-06-01", "2016-12-31T23:59:59", "2017-01-01", "2049-12-31"])
    dates = dates.astype("datetime64[us]")
    np.testing.assert_array_equal(_dates(_days(dates)), dates)


def test_a_real_flight():
    flight = Sky().propagate(SHIP, LEFT, days=6.5)
    date, distance = flight.closest("moon")
    assert abs(date - np.datetime64("2026-04-06T22:59")) < np.timedelta64(6, "m")
    assert distance == pytest.approx(8283, abs=50)
    assert flight.hit == 0
    assert flight.states.shape == (500, 6)
    away = np.linalg.norm(flight.about("moon")[:, :3], axis=1)
    assert away.min() >= distance


def test_back_in_time():
    sky = Sky(area=0.02)
    ships = SHIP + np.outer([0, 1, 2], [100, 0, -50, 0.001, 0, 0])
    there = sky.propagate(ships, LEFT, days=4)
    back = sky.propagate(there.last, there.dates[-1], days=-4)
    np.testing.assert_allclose(back.last[:, :3], ships[:, :3], atol=0.02)
    np.testing.assert_allclose(there.closest("moon")[1], [8312, 8700, 9100], rtol=0.2)
    one = sky.propagate(ships[1], LEFT, days=4)
    np.testing.assert_allclose(one.last, there.last[1], rtol=1e-9)


def test_from_another_centre():
    sky, date = Sky(), "2026-04-05T00:00"
    state = np.array([0, 4000, 0, 1.0, 0, 0.3])
    moon = sky.propagate(state, date, days=0.5, centre="moon")
    earth = sky.propagate(state + sky.states("moon", date), date, days=0.5)
    np.testing.assert_allclose(moon.last, earth.last, rtol=1e-12)


def test_hits():
    sky, date = Sky(), "2030-01-01"
    moon = sky.states("moon", date)
    fall = [[7000, 0, 0, 0, 0, 0], moon + np.array([3000, 0, 0, 0, 0, 0]), [3e5, 0, 0, 0, 0.9, 0]]
    flight = sky.propagate(fall, date, days=1)
    np.testing.assert_array_equal(flight.hit, [1, 2, 0])
    assert np.linalg.norm(flight.last[0, :3]) == pytest.approx(6378.1366, rel=1e-9)
    assert np.all(np.isnan(flight.states[-1, :2]))
    with pytest.raises(ValueError, match="starts inside"):
        sky.propagate([1000, 0, 0, 0, 0, 0], date, days=1)


def test_shape_of_the_earth():
    """A flat Earth turns the plane of a low orbit, in a known time."""
    radius, angle = 7000.0, np.radians(50)
    speed = np.sqrt(398600.4355 / radius)
    state = [radius, 0, 0, 0, speed * np.cos(angle), speed * np.sin(angle)]
    flight = Sky().propagate(state, "2028-02-02", days=3, frames=4)
    spin = np.cross(flight.states[:, :3], flight.states[:, 3:])
    turned = np.unwrap(np.arctan2(spin[:, 0], -spin[:, 1]))
    expected = -1.5 * 1.08263e-3 * (6378.1366 / radius) ** 2 * speed / radius * np.cos(angle)
    assert (turned[-1] - turned[0]) / (3 * 86400) == pytest.approx(expected, rel=0.01)


def test_push_of_the_light():
    days, state = 2, [2e5, 2e5, 0, -0.5, 0.5, 0]
    dark = Sky().propagate(state, "2028-02-02", days).last
    light = Sky(area=0.1).propagate(state, "2028-02-02", days).last
    sun = Sky().states("sun", "2028-02-03")[:3]
    away = -(light - dark)[:3] @ sun / np.linalg.norm(sun)
    # The same pressure that moves a comet: 4.54 N in a square of 1 km at this distance.
    expected = 4.54e-6 * 0.1 * (days * 86400) ** 2 / 2 / 1e3 * (149.6e6 / np.linalg.norm(sun)) ** 2
    assert away == pytest.approx(expected, rel=0.05)


@pytest.mark.parametrize("system", [EARTH_MOON, SUN_EARTH])
def test_axes(system):
    sky, days = Sky(), np.array([100.0, 5000.0, 9000.5])
    axes = _axes(sky, days, system)
    random = np.random.default_rng(1).standard_normal((6, 3))
    np.testing.assert_allclose(axes.turn(axes.back(random)), random, atol=1e-10)
    moon = sky.states("moon", _dates(days))
    flight = sky.propagate(moon[0] / 2, _dates(days)[0], days=0.1, frames=3)
    assert flight.rotating(system).shape == (3, 6)
    if system is EARTH_MOON:
        place = flight.rotating()[0]
        np.testing.assert_allclose(place[:3], [0.5 - system.ratio, 0, 0], atol=1e-6)
        np.testing.assert_allclose(place[3:], 0, atol=1e-5)


def test_derivatives():
    """The matrices of the arcs against differences."""
    sky = Sky(area=0.03)
    moon = sky.states("moon", "2029-03-03")
    state = moon + np.array([4000, 1000, 2000, 0.2, 0.8, -0.3])
    state = state / np.r_[[384400] * 3, [384400 / 86400] * 3]
    day = float(_days("2029-03-03"))

    def end(change):
        states = np.array([state, state]) + change[:6]
        days = np.array([day, day + 0.3]) + change[6]
        return _arcs(sky, states, days, np.array([0.0, 1.0]), matrices=not change.any())

    found = end(np.zeros(7))[1][0]
    step = 1e-6
    for k in range(7):
        change = step * np.eye(7)[k]
        column = (end(change)[0][-1, 0] - end(-change)[0][-1, 0]) / (2 * step)
        np.testing.assert_allclose(found[:, k], column, rtol=1e-4, atol=1e-4 * abs(found).max())


def test_smallest_change():
    random = np.random.default_rng(2)
    first, second = random.standard_normal((2, 5, 6, 7))
    wrong = random.standard_normal((5, 6))
    whole = np.zeros((30, 42))
    for k in range(5):
        whole[6 * k : 6 * k + 6, 7 * k : 7 * k + 7] = first[k]
        whole[6 * k : 6 * k + 6, 7 * k + 7 : 7 * k + 14] = second[k]
    expected = -np.linalg.pinv(whole) @ wrong.ravel()
    found = _smallest_change(first, second, wrong, 0.0)
    np.testing.assert_allclose(found.ravel(), expected, atol=1e-9)


def test_follow(halo, route):
    assert len(route.dates) == 67
    assert route.dates[0] == np.datetime64("2027-03-01")
    assert route.jumps.max() < 1e-3  # mm/s
    flight = route.flight(frames=10)
    assert len(flight.dates) == 661
    np.testing.assert_allclose(flight.states[::10], route.states, atol=1e-3)
    ideal = halo.trajectory(500).states[:, :3]
    gaps = [np.linalg.norm(ideal - x, axis=1).min() for x in flight.rotating()[:, :3]]
    assert 0.001 < max(gaps) < 0.02
    # One flight alone goes along the route until the errors grow.
    days = (route.dates[11] - route.dates[0]) / np.timedelta64(1, "D")
    alone = route.sky.propagate(route.states[0], route.dates[0], days, frames=2)
    assert np.linalg.norm(alone.last[:3] - route.states[11, :3]) < 1


def test_follow_around_the_sun():
    orbit = SUN_EARTH.halo("L2").find(period=3.1)
    route = Sky(area=0.04).follow(orbit, "2030-01-01", turns=2)
    away = np.linalg.norm(route.states[:, :3], axis=1)
    assert 1e6 < away.min() < away.max() < 2e6


def test_route_of_a_flight():
    sky = Sky()
    flight = sky.propagate(SHIP, LEFT, days=5, frames=21)
    random = np.random.default_rng(3)
    noise = random.standard_normal(flight.states.shape) * [20] * 6 * [1, 1, 1, 1e-5, 1e-5, 1e-5]
    route = sky.route(flight.dates, flight.states + noise)
    # The dates can change a little too, so only the distance to the path counts.
    path = flight.states[:, 3:] / np.linalg.norm(flight.states[:, 3:], axis=1)[:, None]
    gap = (route.states - flight.states)[:, :3]
    off = np.linalg.norm(gap - np.sum(gap * path, axis=1)[:, None] * path, axis=1)
    assert np.median(off) < 150
    assert route.jumps.max() < 1e-3


def test_lost_orbits():
    """Halo orbits close to a third of a month do not exist with the real Moon."""
    orbit = EARTH_MOON.halo("L2", north=False).find(period=2.3)
    assert len(Sky().follow(orbit, "2027-01-10", turns=2).dates) == 23
    with pytest.raises(ValueError, match="try fewer turns"):
        Sky().follow(orbit, "2027-01-10", turns=12)


def test_gains():
    """With the least fuel, an error that grows by a factor then gets smaller by the same one."""
    random = np.random.default_rng(4)
    factors = np.array([4.0, 2.5, -1.7, 0.6, -0.4, 0.1])
    base = np.eye(6) + 0.3 * random.standard_normal((6, 6))
    step = base @ np.diag(factors) @ np.linalg.inv(base)
    gain = _gains([step] * 30)[0]
    found = np.linalg.eigvals(step @ (np.eye(6) - np.eye(6)[:, 3:] @ gain))
    expected = np.where(abs(factors) > 1, 1 / factors, factors)
    np.testing.assert_allclose(np.sort(found.real), np.sort(expected), atol=1e-6)
    np.testing.assert_allclose(found.imag, 0, atol=1e-6)


def test_keep(route):
    points = range(0, len(route.dates), 3)
    fuel = route.keep(points, position_error=3, speed_error=0.03, seed=5)
    assert fuel.burns.shape == fuel.distances.shape == (1000, 22)
    assert len(fuel.dates) == 22
    years = (route.dates[66] - route.dates[0]) / np.timedelta64(1, "D") / 365.25
    np.testing.assert_allclose(fuel.per_year, fuel.burns.sum(1) / years)
    assert np.median(fuel.distances) < 150
    # The equations are linear, so all grows with the errors.
    double = route.keep(points, position_error=6, speed_error=0.06, seed=5)
    np.testing.assert_allclose(double.burns, 2 * fuel.burns)
    quiet = route.keep(points, 3, 0.03, smallest=0.05, seed=5)
    assert np.all((quiet.burns == 0) | (quiet.burns >= 0.05))
    worse = route.keep(points, 3, 0.03, burn_error=0.5, seed=5)
    assert worse.per_year.mean() > fuel.per_year.mean()


def test_keep_against_the_whole_motion(route):
    """The linear equations against the real motion of 40 ships."""
    sky, points = route.sky, np.arange(0, 45, 11)
    steps = [_product(route._matrices[a:b]) for a, b in pairwise(points)]
    gains = _gains(steps)
    random, size = np.random.default_rng(6), np.r_[[0.3] * 3, [3e-6] * 3]
    scale = np.r_[[384400.0] * 3, [384400 / 86400] * 3]
    ships, total = route.states[0] + size * random.standard_normal((40, 6)), 0.0
    for k, gain in enumerate(gains):
        seen = ships - route.states[points[k]] + size * random.standard_normal((40, 6))
        burns = -(seen / scale) @ gain.T * scale[3:]
        total = total + np.linalg.norm(burns, axis=1) * 1e3
        ships[:, 3:] += burns
        days = (route.dates[points[k + 1]] - route.dates[points[k]]) / np.timedelta64(1, "D")
        ships = sky.propagate(ships, route.dates[points[k]], days, frames=2).last
    linear = route.keep(points, 0.3, 0.003, burn_error=0, seed=7).burns.sum(1)
    assert np.mean(total) == pytest.approx(linear.mean(), rel=0.35)


def test_burns():
    """Burns that are known, with the light of the Sun on the ship."""
    sky, minutes = Sky(area=0.02), 10
    when = [300.3, 420.0, 611.5]
    sizes = np.array([[0.5, -0.2, 0.1], [20.0, 10.0, 0.0], [0.0, 0.03, -0.03]])
    state, begin, dates, states = SHIP, 0.0, [], []
    for stop, size in zip([*when, 900.0], [*sizes, np.zeros(3)], strict=True):
        rows = np.arange(np.ceil(begin / minutes), np.ceil(stop / minutes)) * minutes
        for row in np.r_[rows, stop]:
            start = LEFT + np.timedelta64(round(begin * 60e6), "us")
            if row > begin:
                state = sky.propagate(state, start, (row - begin) / 1440, frames=2).last
            begin = row
            if row in rows:
                dates.append(LEFT + np.timedelta64(round(row * 60e6), "us"))
                states.append(state)
        state = state + np.r_[np.zeros(3), size / 1e3]
    found = Sky().burns(dates, states)
    assert len(found.dates) == 3
    late = (found.dates - LEFT) / np.timedelta64(1, "m") - when
    assert np.abs(late).max() < 0.1
    np.testing.assert_allclose(found.changes, sizes, atol=2e-3)
    np.testing.assert_allclose(found.sizes, np.linalg.norm(sizes, axis=1), atol=2e-3)
    assert found.area == pytest.approx(0.02, rel=0.02)
    assert len(found.joins) == 0


def test_joined_trajectories():
    """A jump of the position is not a burn."""
    first = Sky().propagate(SHIP, LEFT, days=0.5, frames=73)
    second = Sky().propagate(SHIP + np.array([3, 0, 0, 0, 1e-5, 0]), LEFT, days=0.5, frames=73)
    states = np.concatenate([first.states[:40], second.states[40:]])
    found = Sky().burns(first.dates, states)
    assert len(found.dates) == 0
    assert found.changes.shape == (0, 3)
    np.testing.assert_array_equal(found.joins, first.dates[40:41])


def test_errors(route, halo):
    sky = Sky()
    with pytest.raises(ValueError, match="from 1995 to 2049"):
        sky.states("moon", "1994-01-01")
    with pytest.raises(ValueError, match="from 1995 to 2049"):
        sky.propagate(SHIP, "2049-12-30", days=30)
    with pytest.raises(ValueError, match="body must be"):
        sky.states("mars", "2030-01-01")
    with pytest.raises(ValueError, match="six components"):
        sky.propagate([1, 2, 3], "2030-01-01", days=1)
    with pytest.raises(ValueError, match="frames"):
        sky.propagate(SHIP, LEFT, days=1, frames=1)
    with pytest.raises(ValueError, match="two or more dates"):
        sky.route(["2030-01-01"], [SHIP])
    with pytest.raises(ValueError, match="must increase"):
        sky.burns(["2030-01-02", "2030-01-01"], [SHIP, SHIP])
    with pytest.raises(ValueError, match="two or more points"):
        route.keep([0], 1, 0.01)
    with pytest.raises(ValueError, match="negative"):
        route.keep([0, 1], -1, 0.01)
    other = next(iter(System(0.3).lyapunov("L1")))
    with pytest.raises(ValueError, match="EARTH_MOON or SUN_EARTH"):
        sky.follow(other, "2030-01-01", turns=1)
