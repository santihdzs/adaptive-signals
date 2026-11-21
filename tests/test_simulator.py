import numpy as np
import pytest

from atsc import scenarios
from atsc.model import SEMEX, Intersection
from atsc.simulate import Adaptive, Fixed, simulate


class Bad(Fixed):
    def decide(self, obs):
        return (70, 36, 37), {}


def test_simulator_conserves_vehicles():
    sc = scenarios.constant_scenario("c", 0.8)
    rows, s = simulate(Fixed(SEMEX), sc, 0)
    arr = sum(r["arrivals"].sum() for r in rows)
    dep = sum(r["departures"].sum() for r in rows)
    assert arr == pytest.approx(dep + s["queue_final"])


def test_zero_demand_has_zero_delay():
    rows, s = simulate(Adaptive("HC"), scenarios.constant_scenario("z", 0.0), 0)
    assert s["queue_mean"] == 0 and s["queue_final"] == 0


def test_infeasible_plan_is_never_applied():
    with pytest.raises(AssertionError):
        simulate(Bad(SEMEX), scenarios.constant_scenario("c", 0.5), 0)


def test_identical_arrivals_for_every_controller():
    sc = scenarios.constant_scenario("c", 0.7)
    a, b = sc.arrivals(3), sc.arrivals(3)
    assert np.array_equal(a, b)
    _, s1 = simulate(Fixed(SEMEX), sc, 3)
    _, s2 = simulate(Adaptive("Greedy"), sc, 3)
    assert s1["arrived"] == s2["arrived"]


def test_fixed_time_matches_fluid_capacity():
    # long undersaturated run: served flow equals demand
    rows, s = simulate(Fixed(SEMEX), scenarios.constant_scenario("c", 0.5), 1)
    assert s["served"] > 0.99


def test_adaptive_reacts_to_more_side_street_demand():
    x = Intersection()
    low = scenarios.constant_scenario("lo", 1.0, [1, 1, 1, 0.5, 0.5])
    high = scenarios.constant_scenario("hi", 1.0, [1, 1, 1, 2.0, 2.0])
    g_lo = np.mean([r["plan"][2] for r in simulate(Adaptive("HC"), low, 0)[0][5:]])
    g_hi = np.mean([r["plan"][2] for r in simulate(Adaptive("HC"), high, 0)[0][5:]])
    assert g_hi > g_lo + 5
