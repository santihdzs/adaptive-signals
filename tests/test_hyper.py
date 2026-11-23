import numpy as np

from atsc import data, hyper
from atsc.model import SEMEX, Intersection
from atsc.objective import Objective

X = Intersection()


def test_tree_recovers_a_planted_rule():
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(400):
        f = {"dos": rng.uniform(0, 2), "change": rng.uniform(0, 1), "imbalance": rng.uniform(0, 30)}
        best = "Greedy" if f["dos"] <= 0.8 else "BB"
        rows.append((f, {a: (0.0 if a == best else 1.0) for a in hyper.ORDER}))
    tree = hyper.fit_tree(rows)
    assert tree["feature"] == "dos" and abs(tree["threshold"] - 0.8) < 0.15
    assert hyper.predict(tree, {"dos": 0.2, "change": 0, "imbalance": 0}) == "Greedy"
    assert hyper.predict(tree, {"dos": 1.5, "change": 0, "imbalance": 0}) == "BB"


def test_simplify_keeps_every_prediction():
    t = {"feature": "dos", "threshold": 0.44, "n": 3,
         "le": {"feature": "dos", "threshold": 0.38, "n": 2, "le": {"leaf": "SA", "n": 1, "cost": 1},
                "gt": {"leaf": "HC", "n": 1, "cost": 1}},
         "gt": {"leaf": "HC", "n": 1, "cost": 1}}
    s = hyper.simplify(t)
    for x in np.linspace(0, 1, 21):
        f = {"dos": x, "change": 0, "imbalance": 0}
        assert hyper.predict(t, f) == hyper.predict(s, f)
    assert s["threshold"] == 0.38


def test_costs_are_deterministic_and_priced_by_effort():
    J = {"Greedy": 11.0, "HC": 10.0, "SA": 10.0, "BB": 10.0}
    E = {"Greedy": 1, "HC": 50, "SA": 700, "BB": 300000}
    c = hyper.costs(J, E, kappa=1.0)
    assert c["Greedy"] > c["HC"] and c["HC"] < c["SA"] < c["BB"]
    assert hyper.costs(J, E, kappa=0.0)["BB"] == 0.0


def test_features_are_finite_and_bounded():
    obj = Objective(X, 2)
    V = np.array([g[4] for g in data.LANE_GROUPS]) / 3600
    ctx = obj.context([10, 2, 3, 1, 2], V, SEMEX)
    f = hyper.features(obj, ctx, V * X.cycle, V, X)
    assert set(f) == set(hyper.FEATURES)
    assert 0 < f["dos"] < 3 and f["change"] >= 0 and f["imbalance"] >= 0
