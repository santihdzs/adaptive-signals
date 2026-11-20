import itertools

import numpy as np
import pytest

from atsc import data
from atsc.algorithms import ALGORITHMS, branch_and_bound, feasible_plans, greedy
from atsc.model import SEMEX, Intersection, is_feasible
from atsc.objective import Objective

X = Intersection()
V = np.array([g[4] for g in data.LANE_GROUPS]) / 3600


def states(n=6, seed=0):
    rng = np.random.default_rng(seed)
    plans = feasible_plans(X)
    for _ in range(n):
        yield list(rng.uniform(0, 40, 5)), V * rng.uniform(0.3, 1.2, 5), plans[rng.integers(len(plans))]


@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_every_algorithm_returns_feasible_plans(name):
    for q0, a, prev in states():
        obj = Objective(X, 2)
        plans, info = ALGORITHMS[name](obj, obj.context(q0, a, prev), np.random.default_rng(0))
        assert len(plans) == 2
        assert all(is_feasible(p, X) for p in plans)
        assert info["J"] == pytest.approx(obj.evaluate(obj.context(q0, a, prev), plans))


def test_branch_and_bound_equals_exhaustive_search_h1():
    for q0, a, prev in states(5, 1):
        obj = Objective(X, 1)
        ctx = obj.context(q0, a, prev)
        best = min(obj.evaluate(ctx, (p,)) for p in feasible_plans(X))
        _, info = branch_and_bound(obj, ctx)
        assert info["J"] == pytest.approx(best)


def test_branch_and_bound_equals_exhaustive_search_h2_coarse():
    for q0, a, prev in states(2, 2):
        obj = Objective(X, 2)
        ctx = obj.context(q0, a, prev)
        P = feasible_plans(X, step=6)
        best = min(obj.evaluate(ctx, pp) for pp in itertools.product(P, P))
        _, info = branch_and_bound(obj, ctx, step=6)
        assert info["J"] == pytest.approx(best)


def test_heuristics_never_beat_the_exact_optimum():
    for q0, a, prev in states(4, 3):
        obj = Objective(X, 2)
        ctx = obj.context(q0, a, prev)
        opt = branch_and_bound(obj, ctx)[1]["J"]
        for name in ("Greedy", "HC", "SA"):
            assert ALGORITHMS[name](obj, ctx, np.random.default_rng(0))[1]["J"] >= opt - 1e-9


def test_greedy_is_demand_proportional_when_bounds_are_slack():
    x = Intersection(gmin=(5, 5, 5), gmax=(130, 130, 130))
    obj = Objective(x, 1)
    a = [0.3, 0.0, 0.1, 0.0, 0.05]   # stage flow ratios proportional to 0.3/s1, 0.1/s3, 0.05/s5
    plans, _ = greedy(obj, obj.context([0] * 5, a, (50, 50, 39)))
    y = [a[0] / x.sat[0], a[2] / x.sat[2], a[4] / x.sat[4]]
    share = np.array(plans[0]) / sum(plans[0])
    assert np.allclose(share, np.array(y) / sum(y), atol=0.02)


def test_zero_demand_keeps_plan_feasible():
    for name, fn in ALGORITHMS.items():
        obj = Objective(X, 2)
        plans, _ = fn(obj, obj.context([0] * 5, [0] * 5, SEMEX), np.random.default_rng(0))
        assert all(is_feasible(p, X) for p in plans)


def test_oversaturation_pushes_arterial_to_max_green():
    obj = Objective(X, 1, w_change=0.0)
    a = V.copy()
    a[0] *= 1.8
    plans, _ = branch_and_bound(obj, obj.context([200, 0, 0, 0, 0], a, SEMEX))
    assert plans[0][0] == X.gmax[0]
