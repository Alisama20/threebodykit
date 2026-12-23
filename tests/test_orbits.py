from itertools import islice

import numpy as np
import pytest

from threebodykit import EARTH_MOON, SUN_EARTH, System

# Orbits of the catalogue of the Jet Propulsion Laboratory:
# x, z, vy, Jacobi constant, period and stability index.
# https://ssd.jpl.nasa.gov/tools/periodic_orbits.html
CATALOGUE = {
    "halo L2, south": (
        1.0225293572044083,
        -0.1824445065992231,
        -0.10435995011600951,
        3.04599801919558,
        1.5178035526683518,
        1.33678978716321,
    ),
    "halo L1, north": (
        0.8528443964489971,
        0.48883078797447427,
        0.1445147818021075,
        2.74287230167353,
        2.7493416186250723,
        28.7010662031821,
    ),
    "Lyapunov L1": (
        0.8079717047943549,
        0.0,
        0.2925651754312427,
        3.11135173106267,
        3.0498742471044205,
        630.659836143377,
    ),
    "Lyapunov L2": (
        1.0852033051865622,
        0.0,
        0.3455058596983955,
        3.10832961465616,
        3.549357013874646,
        393.38313051591,
    ),
    "distant retrograde": (
        0.8150472765931289,
        0.0,
        0.5088149374559816,
        2.93446297938002,
        3.0191359944124887,
        1.00000000020995,
    ),
    "Sun and Earth, halo L1, south": (
        0.989408633252001,
        -0.00629659603449753,
        0.012804764099804612,
        3.00061747402158,
        3.020094562787846,
        309.735086947572,
    ),
}


# The other families: first state, Jacobi constant, period and stability index.
OTHERS = {
    "vertical L1": (
        [0.86221899389, 0.0, 0.0, 0.0, 0.088612113504, -0.438630657937],
        *(2.99617593983767, 4.0188102048786885, 263.734000399635),
    ),
    "vertical L4": (
        [0.638919640384, 0.42545, 0.633387647774, -0.310730887906, -0.486516049835, 0.648069342531],
        *(1.83466455106048, 6.297676195424915, 1.00120754589215),
    ),
    "axial L1": (
        [0.820215577, 0.0, 0.0, 0.0, 0.287835533189, -0.328731881751],
        *(3.0003988344216, 4.030223345482065, 237.840972706959),
    ),
    "butterfly, north": (
        [0.948477495012, 0.0, 0.157646960464, 0.0, -0.204063091421, 0.0],
        *(3.03704999774302, 5.465265509710201, 35.615079579768),
    ),
    "short period L4": (
        [0.487849413449, 1.256707581957, 0.0, 0.585886158704, -0.275352419888, 0.0],
        *(2.87694919945748, 6.506927564910662, 1.0),
    ),
    "long period L4": (
        [0.487849413449, 0.641884884015, 0.0, -0.304684063128, 0.145246944166, 0.0],
        *(2.99416234951899, 25.44418787848994, 9.02757298573586),
    ),
    "prograde": (
        [1.019709467299, 0.0, 0.0, 0.0, 0.588145293197, 0.0],
        *(3.37133636803681, 0.34488438101205826, 1.00000000000049),
    ),
    "distant prograde": (
        [1.041971445684, 0.0, 0.0, 0.0, 0.573429091252, 0.0],
        *(3.0801506435224, 3.6798806532224844, 272.790845339468),
    ),
}

# The catalogue also has orbits that go through the Moon, so it is a point here.
POINTS = {"Earth": System(EARTH_MOON.ratio), "Sun": System(SUN_EARTH.ratio)}


def state_of(row):
    return np.array([row[0], 0, row[1], 0, row[2], 0])


@pytest.mark.parametrize("name", CATALOGUE)
def test_orbits_of_the_catalogue(name):
    row = CATALOGUE[name]
    system = POINTS["Sun" if name.startswith("Sun") else "Earth"]
    # Start from a guess with four digits.
    orbit = system.periodic(state_of(row).round(6 if name.startswith("Sun") else 4), row[4])
    # The family is a line, so the orbit is not the same one. Ask for its period.
    assert abs(orbit.period - row[4]) < 0.01
    exact = system.periodic(state_of(row), row[4])
    np.testing.assert_allclose(exact.state, state_of(row), atol=1e-11)
    assert exact.jacobi == pytest.approx(row[3], abs=1e-12)
    assert exact.period == pytest.approx(row[4], abs=1e-11)
    assert exact.stability == pytest.approx(row[5], rel=1e-5)
    np.testing.assert_allclose(exact.trajectory(2).last, exact.state, atol=1e-8)


@pytest.mark.parametrize("name", OTHERS)
def test_orbits_of_other_families(name):
    state, jacobi, period, stability = OTHERS[name]
    orbit = POINTS["Earth"].periodic(state, period)
    np.testing.assert_allclose(orbit.state, state, atol=1e-8)
    assert orbit.jacobi == pytest.approx(jacobi, abs=1e-9)
    assert orbit.period == pytest.approx(period, abs=1e-8)
    assert orbit.stability == pytest.approx(stability, rel=1e-6)


@pytest.mark.parametrize(
    ("name", "family"),
    [
        ("vertical L1", lambda: EARTH_MOON.vertical("L1")),
        ("vertical L4", lambda: EARTH_MOON.vertical("L4")),
        ("axial L1", lambda: EARTH_MOON.axial("L1")),
        ("butterfly, north", EARTH_MOON.butterfly),
        ("short period L4", lambda: EARTH_MOON.short_period("L4")),
        ("prograde", EARTH_MOON.prograde),
    ],
)
def test_other_families(name, family):
    _, jacobi, period, stability = OTHERS[name]
    orbit = family().find(jacobi=jacobi)
    assert orbit.period == pytest.approx(period, abs=1e-8)
    assert orbit.stability == pytest.approx(stability, rel=1e-5)
    np.testing.assert_allclose(orbit.trajectory(2).last, orbit.state, atol=1e-7)


def test_small_orbits_around_l4():
    # Frequencies of the linear theory: w^4 - w^2 + 27/4 mu (1 - mu) = 0.
    mu = EARTH_MOON.ratio
    squares = np.roots([1, -1, 27 / 4 * mu * (1 - mu)])
    families = (EARTH_MOON.long_period, EARTH_MOON.short_period)
    for family, square in zip(families, np.sort(squares), strict=True):
        for point in ("L4", "L5"):
            first = next(iter(family(point)))
            assert first.period == pytest.approx(2 * np.pi / np.sqrt(square), rel=1e-4)
            assert first.stability == pytest.approx(1, abs=1e-6)
    with pytest.raises(ValueError, match="no small orbits around L4"):
        System(0.1).short_period("L4")


def test_guess_without_symmetry():
    # The same halo orbit, from another of its points.
    row = CATALOGUE["halo L2, south"]
    halo = EARTH_MOON.periodic(state_of(row), row[4])
    middle = halo.trajectory(8).states[2]
    orbit = EARTH_MOON.periodic(middle, row[4])
    np.testing.assert_allclose(orbit.state, middle, atol=1e-8)
    assert orbit.jacobi == pytest.approx(halo.jacobi, abs=1e-9)
    assert orbit.stability == pytest.approx(halo.stability, rel=1e-5)


def test_axial_orbits_above_and_below():
    north, south = (next(iter(EARTH_MOON.axial("L1", north))) for north in (True, False))
    assert north.state[5] > 0
    np.testing.assert_allclose(south.state, north.state * [1, 1, 1, 1, 1, -1], atol=1e-12)


def find(family, name, **value):
    row = CATALOGUE[name]
    orbit = family.find(**value)
    np.testing.assert_allclose(orbit.state, state_of(row), atol=1e-9)
    assert orbit.jacobi == pytest.approx(row[3], abs=1e-10)
    assert orbit.period == pytest.approx(row[4], abs=1e-9)


def test_family_of_lyapunov():
    for point in ("L1", "L2"):
        name = f"Lyapunov {point}"
        family = EARTH_MOON.lyapunov(point)
        if point == "L1":
            find(family, name, jacobi=CATALOGUE[name][3])
        else:
            orbit = family.find(period=CATALOGUE[name][4])
            assert orbit.jacobi == pytest.approx(CATALOGUE[name][3], abs=1e-10)


def test_family_of_halo_orbits():
    name = "halo L2, south"
    find(EARTH_MOON.halo("L2", north=False), name, period=CATALOGUE[name][4])


def test_family_around_the_moon():
    name = "distant retrograde"
    find(EARTH_MOON.retrograde(), name, period=CATALOGUE[name][4])


def test_small_orbits_follow_the_linear_theory():
    mu = EARTH_MOON.ratio
    for point in ("L1", "L2", "L3"):
        first = next(iter(EARTH_MOON.lyapunov(point)))
        r = EARTH_MOON.distances(EARTH_MOON.points[point])
        c = (1 - mu) / r[0] ** 3 + mu / r[1] ** 3
        frequency = np.sqrt((2 - c + np.sqrt(9 * c**2 - 8 * c)) / 2)
        assert first.period == pytest.approx(2 * np.pi / frequency, rel=5e-3)


def test_north_and_south_are_mirror_images():
    north, south = (next(iter(EARTH_MOON.halo("L1", north))) for north in (True, False))
    assert north.state[2] > 0
    np.testing.assert_allclose(south.state, north.state * [1, 1, -1, 1, 1, -1], atol=1e-12)
    assert south.stability == pytest.approx(north.stability, rel=1e-6)


def test_equal_masses():
    # Both sides are the same, so the orbits around L2 and L3 are too.
    system = System(0.5)
    for name in ("lyapunov", "halo"):
        one, other = (list(islice(getattr(system, name)(point), 3))[-1] for point in ("L2", "L3"))
        assert other.period == pytest.approx(one.period, abs=1e-9)
        assert other.jacobi == pytest.approx(one.jacobi, abs=1e-9)
        assert other.stability == pytest.approx(one.stability, rel=1e-6)


@pytest.mark.parametrize("ratio", [1e-6, 0.1])
def test_families_of_other_systems(ratio):
    system = System(ratio)
    for family in (system.lyapunov("L3"), system.halo("L1"), system.retrograde()):
        orbit = list(islice(family, 3))[-1]
        np.testing.assert_allclose(orbit.trajectory(2).last, orbit.state, atol=1e-8)


def test_orbit_of_arenstorf():
    # A classical test of integrators: it passes close to the secondary twice in each turn.
    speed, period = -2.00158510637908252240537862224, 17.0652165601579625588917206249
    orbit = System(0.012277471).periodic([0.994, 0, 0, 0, speed, 0], period)
    np.testing.assert_allclose(orbit.state, [0.994, 0, 0, 0, speed, 0], atol=1e-11)
    assert orbit.period == pytest.approx(period, abs=1e-10)


def test_monodromy():
    row = CATALOGUE["halo L1, north"]
    orbit = POINTS["Earth"].periodic(state_of(row), row[4])
    assert np.linalg.det(orbit.monodromy) == pytest.approx(1, abs=1e-7)
    values = np.sort(np.abs(orbit.multipliers))
    np.testing.assert_allclose(values * values[::-1], 1, atol=1e-6)
    # Against differences of the states after one period.
    h = 1e-6
    steps = np.vstack([np.eye(6), -np.eye(6)]) * h
    ends = orbit.system.propagate(orbit.state + steps, orbit.period, 2).last
    np.testing.assert_allclose((ends[:6] - ends[6:]).T / (2 * h), orbit.monodromy, atol=1e-3)


@pytest.mark.parametrize(("ratio", "stable"), [(0.0384, True), (0.0386, False)])
def test_stability_of_l4(ratio, stable):
    # Routh: L4 and L5 are stable up to a ratio of 0.03852.
    system = System(ratio)
    start = np.r_[system.points["L4"], 0, 0, 0]
    slopes = system._variations(np.r_[start, np.eye(6).ravel()][:, None])[6:].reshape(6, 6)
    growth = np.max(np.linalg.eigvals(slopes).real)
    assert (growth < 1e-6) == stable


def test_manifolds():
    row = CATALOGUE["Lyapunov L1"]
    orbit = EARTH_MOON.periodic(state_of(row), row[4])
    path = orbit.trajectory(2000).states

    def distance(states):
        return np.min(np.linalg.norm(states[:, None, :3] - path[None, :, :3], axis=2), axis=1)

    for stable in (False, True):
        for side in (1, -1):
            tube = orbit.manifold(3.5, count=8, frames=40, stable=stable, side=side)
            assert np.sign(tube.times[-1]) == (-1 if stable else 1)
            assert side * (tube.states[0, 0, 0] - orbit.state[0]) > 0
            np.testing.assert_allclose(tube.jacobi[0], orbit.jacobi, atol=1e-5)
            assert np.max(distance(tube.states[0])) < 1e-3
            far = np.array([distance(frame) for frame in tube.states])
            assert np.min(np.nanmax(far, axis=0)) > 0.02


def test_stable_orbit_has_no_manifolds():
    row = CATALOGUE["distant retrograde"]
    with pytest.raises(ValueError, match="it is stable"):
        EARTH_MOON.periodic(state_of(row), row[4]).manifold(1.0)
    with pytest.raises(ValueError, match="side must be"):
        EARTH_MOON.periodic(state_of(row), row[4]).manifold(1.0, side=0)


def test_orbit_through_the_moon():
    row = CATALOGUE["halo L1, north"]
    run = EARTH_MOON.periodic(state_of(row), row[4]).trajectory()
    assert run.hit == 2
    assert run.duration == pytest.approx(row[4] / 2, abs=0.01)


def test_family_ends_at_a_body():
    # With a large Moon, the orbits around L1 hit it soon.
    system = System(EARTH_MOON.ratio, 1.0, 1.0, (0.01, 0.1))
    orbits = list(islice(system.lyapunov("L1"), 100))
    assert 3 < len(orbits) < 100
    assert min(system.distances(orbits[-1].state)) > 0.1
    with pytest.raises(ValueError, match="no orbit with that value"):
        system.lyapunov("L1").find(period=6.0)


def test_wrong_arguments():
    with pytest.raises(ValueError, match="point must be L1, L2 or L3"):
        EARTH_MOON.halo("L4")
    with pytest.raises(ValueError, match="point must be L4 or L5"):
        EARTH_MOON.long_period("L1")
    with pytest.raises(ValueError, match="or the period"):
        EARTH_MOON.lyapunov("L1").find()
    with pytest.raises(ValueError, match="six components"):
        EARTH_MOON.periodic([1, 2, 3], 1.0)
    with pytest.raises(ValueError, match="no periodic orbit close"):
        EARTH_MOON.periodic([0.5, 0, 0, 0, 3.0, 0], 0.3)
