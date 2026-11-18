import numpy as np
import pytest

from atsc.algorithms import ALGORITHMS, feasible_plans
from atsc.model import SEMEX, VISTRO_EFFECTIVE, Intersection, assert_feasible, fluid_cycle, is_feasible, violations

X = Intersection()


def test_documented_plans_are_feasible():
    assert SEMEX == (66, 36, 37)
    assert is_feasible(SEMEX, X)
    assert is_feasible(VISTRO_EFFECTIVE, X)


@pytest.mark.parametrize("plan", [(65, 36, 37), (67, 36, 37), (80, 10, 49), (100, 20, 19), (66.5, 35.5, 37), (66, 73)])
def test_checker_rejects(plan):
    assert violations(plan, X)
    with pytest.raises(AssertionError):
        assert_feasible(plan, X)


def test_bounds_and_budget():
    assert X.gmin == (16, 15, 16)
    assert X.gmax == (99, 54, 55)
    assert X.green_budget == 139
    with pytest.raises(ValueError):
        Intersection(gmin=(60, 50, 40))


def test_feasible_plan_enumeration_is_exact():
    plans = feasible_plans(X)
    brute = [(X.green_budget - b - c, b, c) for b in range(0, 140) for c in range(0, 140)
             if is_feasible((X.green_budget - b - c, b, c), X)]
    assert sorted(plans) == sorted(brute)


def test_fluid_cycle_matches_webster_uniform_delay():
    C, g, s, a = 150.0, 60.0, 0.5, 0.1
    # red first from an empty queue is the steady state of an undersaturated cycle
    q3, area, _ = fluid_cycle(0.0, a, s, C - g, C, C)
    assert q3 == 0
    webster = 0.5 * C * (1 - g / C) ** 2 / (1 - a / s)
    assert area / (a * C) == pytest.approx(webster)


def test_fluid_cycle_conserves_vehicles():
    q3, area, q2 = fluid_cycle(10.0, 0.3, 0.2, 20, 80, 150)
    assert q3 == pytest.approx(10 + 0.3 * 150 - 0.2 * 60)
    assert q2 == pytest.approx(10 + 0.3 * 80 - 0.2 * 60)
    assert area > 0
