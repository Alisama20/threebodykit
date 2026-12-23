import numpy as np
import pytest
from scipy.integrate import solve_ivp

from threebodykit import EARTH_MOON, SUN_EARTH, SUN_JUPITER, System

rng = np.random.default_rng(3)

# Points of the catalogue of the Jet Propulsion Laboratory, for the same mass ratio.
JPL_POINTS = {"L1": 0.836915125772357, "L2": 1.15568216544488, "L3": -1.00506264581028}


def reference(system, state, time):
    """The same motion in fixed axes, with the bodies as two moving masses."""
    mu = system.ratio

    def slope(t, y):
        turn = np.array([np.cos(t), np.sin(t), 0])
        first, second = y[:3] + mu * turn, y[:3] - (1 - mu) * turn
        pull = (1 - mu) * first / np.linalg.norm(first) ** 3
        return np.r_[y[3:], -pull - mu * second / np.linalg.norm(second) ** 3]

    start = system.to_inertial(state, 0.0)
    end = solve_ivp(slope, (0, time), start, method="DOP853", rtol=1e-13, atol=1e-14).y[:, -1]
    return system.to_rotating(end, time)


def test_points_of_the_catalogue():
    for name, x in JPL_POINTS.items():
        np.testing.assert_allclose(EARTH_MOON.points[name], [x, 0, 0], atol=1e-13)


@pytest.mark.parametrize("ratio", [1e-9, 3e-6, 0.01, 0.3, 0.5])
def test_a_body_stays_at_the_points(ratio):
    system = System(ratio)
    for point in system.points.values():
        slope = system._acceleration(np.r_[point, 0, 0, 0])
        np.testing.assert_allclose(slope, 0, atol=1e-8 * min(system.distances(point)))


def test_units():
    # A month and a year, and the mean speed of each planet.
    assert 2 * np.pi * EARTH_MOON.time / 86400 == pytest.approx(27.32, rel=2e-3)
    assert 2 * np.pi * SUN_EARTH.time / 86400 == pytest.approx(365.256, rel=1e-5)
    assert SUN_EARTH.speed == pytest.approx(29.785, rel=1e-4)
    assert 2 * np.pi * SUN_JUPITER.time / 86400 == pytest.approx(4332.6, rel=1e-4)


@pytest.mark.parametrize("time", [6.0, -6.0])
def test_motion_against_fixed_axes(time):
    states = np.array([[0.6, 0.1, 0.05, 0.1, 0.6, -0.1], [0.3, -0.2, 0.1, 0.4, 1.1, 0.2]])
    run = EARTH_MOON.propagate(states, time, 7)
    assert run.states.shape == (7, 2, 6)
    for number, state in enumerate(states):
        expected = reference(EARTH_MOON, state, time)
        np.testing.assert_allclose(run.last[number], expected, atol=1e-9)
    np.testing.assert_allclose(run.states[-1], run.last)
    np.testing.assert_allclose(run.duration, time)
    np.testing.assert_array_equal(run.hit, 0)
    np.testing.assert_allclose(run.jacobi, run.jacobi[[0] * 7], atol=1e-11)


def test_frames_inside_a_step():
    state = [0.6, 0.1, 0.05, 0.1, 0.6, -0.1]
    many = EARTH_MOON.propagate(state, 2.0, 1001)
    assert many.states.shape == (1001, 6)
    for frame in (1, 137, 500, 999):
        direct = EARTH_MOON.propagate(state, many.times[frame], 2).last
        np.testing.assert_allclose(many.states[frame], direct, atol=1e-10)


def test_each_body_is_independent():
    states = np.array([0.5, 0.1, 0, 0, 0.8, 0]) + rng.normal(scale=0.05, size=(20, 6))
    system = System(0.1)
    together = system.propagate(states, 3.0, 5)
    alone = np.stack([system.propagate(state, 3.0, 5).states for state in states], axis=1)
    np.testing.assert_allclose(together.states, alone, atol=1e-12)


def test_there_and_back():
    state = np.array([0.6, 0.1, 0.05, 0.1, 0.6, -0.1])
    there = EARTH_MOON.propagate(state, 5.0, 2).last
    np.testing.assert_allclose(EARTH_MOON.propagate(there, -5.0, 2).last, state, atol=1e-10)


def test_orbit_of_kepler():
    # Without the secondary, an ellipse with its period, which does not turn in fixed axes.
    system = System(1e-15)
    start = system.to_rotating([0.4, 0, 0, 0, np.sqrt(2 / 0.4 - 1 / 0.5), 0])
    run = system.propagate(start, 2 * np.pi * 0.5**1.5, 101)
    path = run.inertial("primary")
    np.testing.assert_allclose(path[-1], path[0], atol=1e-10)
    assert np.linalg.norm(path[50, :3]) == pytest.approx(0.6)


def test_impacts():
    system = System(0.0121506, 1.0, 1.0, (0.0166, 0.0045))
    states = np.array([[0.5, 0, 0, 0, -0.5, 0], [0.95, 0, 0, 0, 0, 0], [0.4, 0, 0, 0, 1.2, 0]])
    run = system.propagate(states, 2.0, 50)
    np.testing.assert_array_equal(run.hit, [1, 2, 0])
    assert system.distances(run.last[0])[0] == pytest.approx(0.0166, abs=1e-12)
    assert system.distances(run.last[1])[1] == pytest.approx(0.0045, abs=1e-12)
    # The frames after the impact are empty, and the ones before are not.
    empty = np.isnan(run.states[:, 0, 0])
    np.testing.assert_array_equal(empty, run.times > run.duration[0])
    again = system.propagate(states[0], run.duration[0] * 0.999, 2)
    np.testing.assert_allclose(again.hit, 0)


def test_launch_from_the_ground():
    ground = EARTH_MOON.radii[0] / EARTH_MOON.length
    launch = EARTH_MOON.to_rotating([0, ground, 0, 1, 11 / EARTH_MOON.speed, 0], 0.0, "primary")
    run = EARTH_MOON.propagate(launch, 0.5, 2)
    assert run.hit == 0
    assert EARTH_MOON.distances(run.last)[0] > 0.5


def test_launch_towards_the_ground():
    ground = EARTH_MOON.radii[0] / EARTH_MOON.length
    for angle in np.linspace(0, 6, 7):
        place = ground * np.array([np.cos(angle), np.sin(angle), 0]) - [EARTH_MOON.ratio, 0, 0]
        run = EARTH_MOON.propagate([*place, -np.cos(angle), -np.sin(angle), 0], 0.1, 2)
        assert run.hit == 1
        assert run.duration < 1e-6


def test_stop():
    run = EARTH_MOON.propagate(
        [0.6, 0, 0, 0, 0.7, 0], 5.0, 11, stop=lambda states: 0.1 - states[..., 1]
    )
    assert run.hit == 3
    assert run.last[1] == pytest.approx(0.1, abs=1e-13)
    assert 0 < run.duration < 5
    # The bodies that start beyond the border can cross it to the other side first.
    run = EARTH_MOON.propagate([0.6, 0.2, 0, 0, 0, 0], 0.01, 2, stop=lambda s: 0.1 - s[..., 1])
    assert run.hit == 0


def test_no_time():
    run = EARTH_MOON.propagate([0.6, 0, 0, 0, 0.7, 0], 0.0, 3)
    np.testing.assert_allclose(run.states, [[0.6, 0, 0, 0, 0.7, 0]] * 3)


@pytest.mark.parametrize("centre", ["barycentre", "primary", "secondary"])
def test_change_of_axes(centre):
    states, times = rng.normal(size=(30, 6)), rng.uniform(-9, 9, 30)
    fixed = EARTH_MOON.to_inertial(states, times, centre)
    np.testing.assert_allclose(EARTH_MOON.to_rotating(fixed, times, centre), states, atol=1e-13)
    origin = {"barycentre": 0, "primary": -EARTH_MOON.ratio, "secondary": 1 - EARTH_MOON.ratio}
    rest = np.array([origin[centre], 0, 0, 0, 0, 0])
    np.testing.assert_allclose(EARTH_MOON.to_inertial(rest, 1.3, centre), 0, atol=1e-15)


def test_jacobi_of_positions():
    positions = rng.uniform(-1, 1, (4, 5, 3))
    states = np.concatenate([positions, np.zeros((4, 5, 3))], axis=-1)
    np.testing.assert_allclose(EARTH_MOON.jacobi(positions), EARTH_MOON.jacobi(states))
    # The constant at L4 is 3 - mu (1 - mu) with this definition.
    mu = EARTH_MOON.ratio
    assert EARTH_MOON.jacobi(EARTH_MOON.points["L4"]) == pytest.approx(3 - mu * (1 - mu))


def test_through_a_point_mass():
    with pytest.raises(FloatingPointError, match="goes through one of the bodies"):
        System(0.01).propagate([0.9899, 0, 0, 0, 0, 0], 1.0)


def test_wrong_arguments():
    for ratio in (0, 0.6):
        with pytest.raises(ValueError, match="ratio must be"):
            System(ratio)
    with pytest.raises(ValueError, match="six components"):
        EARTH_MOON.propagate([1, 0, 0], 1.0)
    for x in (-EARTH_MOON.ratio, 0.99):
        with pytest.raises(ValueError, match="starts inside"):
            EARTH_MOON.propagate([x, 0, 0, 0, 0, 0], 1.0)
    with pytest.raises(ValueError, match="frames must be"):
        EARTH_MOON.propagate([1, 0, 0, 0, 0, 0], 1.0, 1)
    with pytest.raises(ValueError, match="centre must be"):
        EARTH_MOON.to_inertial(np.zeros(6), 0.0, "sun")
