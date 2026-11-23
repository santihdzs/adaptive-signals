"""selection hyper-heuristic: read three traffic features, pick one low-level algorithm for this cycle.

the rules are a depth-2 decision tree fitted on training scenarios only. per state and algorithm the
cost is   100 * (J_a - J_best) / J_best  +  KAPPA * effort_a / 1e4,   with effort the number of objective
evaluations (bound computations for branch and bound). effort is deterministic and machine independent,
so the learned rule is reproducible; at KAPPA = 1, 10 000 evaluations (about 150 ms here) cost one
percent of objective. the oracle picks the cheapest-cost algorithm at each step in hindsight.
"""
import json

import numpy as np

from . import data
from .algorithms import stage_demand
from .simulate import Adaptive

FEATURES = ["dos", "change", "imbalance"]
FEATURE_LABELS = {"dos": "degree of saturation", "change": "demand change rate", "imbalance": "queue imbalance [veh/lane]"}
ORDER = ["Greedy", "HC", "SA", "BB"]
KAPPA = 1.0
KAPPA_SWEEP = [0.0, 0.1, 1.0, 10.0, 100.0]


def features(obj, ctx, counts, a_prev, x):
    y = stage_demand(obj, ctx)
    dos = sum(y) * x.cycle / x.green_budget
    if a_prev is None:
        change = 0.0
    else:
        exp = np.asarray(a_prev) * x.cycle
        change = float(np.abs(np.asarray(counts) - exp).sum() / max(exp.sum(), 1.0))
    per_lane = []
    for A in data.APPROACHES:
        idx = [i for i in range(len(x.names)) if x.approach[i] == A]
        per_lane.append(sum(ctx.q0[i] for i in idx) / sum(x.lanes[i] for i in idx))
    return {"dos": float(dos), "change": change, "imbalance": float(max(per_lane) - min(per_lane))}


def effort(row, a):
    """objective evaluations of algorithm a in an audit row (nodes for branch and bound)"""
    return max(row[f"evals_{a}"], row[f"nodes_{a}"])


def costs(J, E, kappa=None):
    """J, E: dicts algorithm -> objective, effort. returns dict algorithm -> cost"""
    kappa = KAPPA if kappa is None else kappa
    best = min(J.values())
    return {a: 100 * (J[a] - best) / max(best, 1e-9) + kappa * E[a] / 1e4 for a in J}


def label_rows(df, kappa=None):
    return [({f: r[f] for f in FEATURES},
             costs({a: r[f"J_{a}"] for a in ORDER}, {a: effort(r, a) for a in ORDER}, kappa))
            for _, r in df.iterrows()]


class Audited(Adaptive):
    """runs every low-level algorithm on the same state, applies the one chosen by `pick`.
    used to label training states and to audit the hyper-heuristic against the oracle."""

    def __init__(self, pick, name, audit=True, **kw):
        super().__init__("HC", name=name, **kw)
        self.pick, self.audit = pick, audit

    def decide(self, obs):
        if obs["counts"] is None:
            return tuple(obs["plan"]), {"time": 0.0, "evals": 0}
        a_prev = None if self.a_hat is None else self.a_hat.copy()
        self.cycle = obs["cycle"]
        self.observe(obs)
        ctx = self.context(obs)
        f = features(self.obj, ctx, obs["counts"], a_prev, self.x)
        choice = self.pick(f)
        runs = {}
        for a in (ORDER if self.audit else [choice]):
            plans, info = self.run_algorithm(a, ctx)
            runs[a] = (plans, info)
        plans, info = runs[choice]
        out = dict(info, algo=choice, features=f)
        if self.audit:
            out["audit"] = {a: (r[1]["J"], r[1]["time"], r[1]["evals"], r[1].get("nodes", 0)) for a, r in runs.items()}
            out["state"] = (list(ctx.q0), list(ctx.a), list(ctx.prev))
        return plans[0], out


def fit_tree(rows, depth=2, min_leaf=20):
    """rows: list of (features dict, cost dict). exhaustive search over decile thresholds."""
    def leaf(rs):
        tot = {a: sum(r[1][a] for r in rs) for a in ORDER}
        a = min(ORDER, key=lambda k: (tot[k], ORDER.index(k)))
        return {"leaf": a, "n": len(rs), "cost": tot[a]}

    def grow(rs, d):
        node = leaf(rs)
        if d == 0 or len(rs) < 2 * min_leaf:
            return node
        best = None
        for f in FEATURES:
            vals = np.array([r[0][f] for r in rs])
            for th in np.unique(np.quantile(vals, np.linspace(0.1, 0.9, 9))):
                L = [r for r in rs if r[0][f] <= th]
                R = [r for r in rs if r[0][f] > th]
                if len(L) < min_leaf or len(R) < min_leaf:
                    continue
                c = leaf(L)["cost"] + leaf(R)["cost"]
                if best is None or c < best[0]:
                    best = (c, f, float(th), L, R)
        if best is None or best[0] >= node["cost"] - 1e-9:
            return node
        _, f, th, L, R = best
        return {"feature": f, "threshold": th, "n": len(rs), "le": grow(L, d - 1), "gt": grow(R, d - 1)}

    return simplify(grow(rows, depth))


def simplify(tree):
    """merge splits that do not change the decision, e.g. x<=a: (x<=b: A; else B); else B  ->  x<=b: A; else B"""
    if "leaf" in tree:
        return tree
    t = dict(tree, le=simplify(tree["le"]), gt=simplify(tree["gt"]))
    le, gt = t["le"], t["gt"]
    if "leaf" in le and "leaf" in gt and le["leaf"] == gt["leaf"]:
        return {"leaf": le["leaf"], "n": t["n"], "cost": le["cost"] + gt["cost"]}
    if "leaf" in gt and "feature" in le and le["feature"] == t["feature"] and "leaf" in le["gt"] and le["gt"]["leaf"] == gt["leaf"]:
        return dict(le, n=t["n"], gt=dict(gt, n=le["gt"]["n"] + gt["n"]))
    if "leaf" in le and "feature" in gt and gt["feature"] == t["feature"] and "leaf" in gt["le"] and gt["le"]["leaf"] == le["leaf"]:
        return dict(gt, n=t["n"], le=dict(le, n=gt["le"]["n"] + le["n"]))
    return t


def predict(tree, f):
    while "leaf" not in tree:
        tree = tree["le"] if f[tree["feature"]] <= tree["threshold"] else tree["gt"]
    return tree["leaf"]


def rules_text(tree, indent=""):
    if "leaf" in tree:
        return [f"{indent}use {tree['leaf']}  (n={tree['n']})"]
    f, th = tree["feature"], tree["threshold"]
    return ([f"{indent}if {f} <= {th:.3g}:"] + rules_text(tree["le"], indent + "  ")
            + [f"{indent}else:"] + rules_text(tree["gt"], indent + "  "))


def save_tree(tree, path):
    path.write_text(json.dumps(tree, indent=1))


def load_tree(path):
    return json.loads(path.read_text())
