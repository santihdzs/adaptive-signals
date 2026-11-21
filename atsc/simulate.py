"""closed-loop, cycle-by-cycle simulation. every controller sees the same arrivals and the same rules."""
import time

import numpy as np

from . import data
from .algorithms import ALGORITHMS
from .model import SEMEX, Intersection, assert_feasible
from .objective import Objective


class Fixed:
    def __init__(self, plan, name="Fixed"):
        self.plan, self.name = tuple(plan), name

    def reset(self, x, seed):
        pass

    def decide(self, obs):
        return self.plan, {"time": 0.0, "evals": 0}


class Adaptive:
    """measures arrivals with detectors, smooths them, and asks one algorithm for a plan every cycle"""

    def __init__(self, algorithm, name=None, horizon=2, step=1, alpha=data.SMOOTHING_ALPHA, **weights):
        self.algorithm = algorithm
        self.name = name or algorithm
        self.H, self.step, self.alpha, self.weights = horizon, step, alpha, weights

    def reset(self, x, seed):
        self.x = x
        self.obj = Objective(x, self.H, **self.weights)
        self.seed = seed
        self.a_hat = None

    def observe(self, obs):
        rate = obs["counts"] / self.x.cycle
        self.a_hat = rate if self.a_hat is None else self.alpha * rate + (1 - self.alpha) * self.a_hat

    def context(self, obs):
        return self.obj.context(obs["queue"], self.a_hat, obs["plan"])

    def run_algorithm(self, name, ctx):
        # fresh generator per decision: a stochastic algorithm's draws never depend on what ran before
        rng = np.random.default_rng((self.seed, self.cycle))
        return ALGORITHMS[name](self.obj, ctx, rng, step=self.step)

    def decide(self, obs):
        if obs["counts"] is None:
            return tuple(obs["plan"]), {"time": 0.0, "evals": 0}
        self.cycle = obs["cycle"]
        self.observe(obs)
        ctx = self.context(obs)
        plans, info = self.run_algorithm(self.algorithm, ctx)
        return plans[0], info


def simulate(controller, scenario, seed, x=None, initial_plan=SEMEX, record=True):
    """per-second store-and-forward simulation over the scenario window.

    the first cycle runs the documented SEMEX plan for every controller (no detector data yet).
    returns per-cycle records and totals.
    """
    x = x or Intersection()
    arr = scenario.arrivals(seed, x.cycle)
    m, C = len(x.names), x.cycle
    n_cycles = arr.shape[0] // C
    sat = np.array(x.sat)
    stage = np.array(x.stage)
    controller.reset(x, seed)
    q = np.zeros(m)
    plan = tuple(initial_plan)
    counts = None
    rows = []
    tot_area = np.zeros(m)
    tot_arr = np.zeros(m)
    tot_dep = np.zeros(m)
    qmax = 0.0
    qsum = 0.0
    overflow_sum = 0.0
    for k in range(n_cycles):
        obs = {"queue": q.copy(), "counts": counts, "plan": plan, "cycle": k}
        t0 = time.perf_counter()
        new_plan, info = controller.decide(obs)
        wall = time.perf_counter() - t0
        new_plan = tuple(int(g) for g in new_plan)
        assert_feasible(new_plan, x)
        moved = 0.5 * sum(abs(a - b) for a, b in zip(new_plan, plan))
        plan = new_plan
        wins = x.windows(plan)
        green = np.zeros((C, m), bool)
        for i in range(m):
            st, en = wins[stage[i]]
            green[st:en, i] = True
        a = arr[k * C:(k + 1) * C]
        q_start = q.copy()
        area = np.zeros(m)
        dep = np.zeros(m)
        resid = np.zeros(m)
        for t in range(C):
            q += a[t]
            d = np.where(green[t], np.minimum(q, sat), 0.0)
            q -= d
            dep += d
            area += q
            for i in range(m):
                if t == wins[stage[i]][1] - 1:
                    resid[i] = q[i]
            tq = q.sum()
            qsum += tq
            qmax = max(qmax, tq)
        counts = a.sum(0).astype(float)
        tot_area += area
        tot_arr += counts
        tot_dep += dep
        if record:
            rows.append({
                "cycle": k, "plan": plan, "moved": moved, "q_start": q_start, "q_end": q.copy(),
                "resid": resid, "arrivals": counts, "departures": dep, "area": area,
                "time": info.get("time", wall), "evals": info.get("evals", 0), "nodes": info.get("nodes", 0),
                "J": info.get("J", np.nan), "algo": info.get("algo", controller.name),
                "features": info.get("features"),
                **{key: info[key] for key in ("audit", "state") if key in info},
            })
        overflow_sum += resid.sum()
    T = n_cycles * C
    apps = {}
    for A in data.APPROACHES:
        idx = [i for i in range(m) if x.approach[i] == A]
        n = tot_arr[idx].sum()
        apps[A] = tot_area[idx].sum() / n if n else 0.0
    summary = {
        "delay": tot_area.sum() / tot_arr.sum() if tot_arr.sum() else 0.0,
        "delay_app": apps,
        "worst_app": max(apps.values()),
        "queue_mean": qsum / T,
        "queue_max": qmax,
        "queue_resid": overflow_sum / n_cycles,
        "queue_final": float(q.sum()),
        "throughput": tot_dep.sum() / (T / 3600),
        "served": tot_dep.sum() / tot_arr.sum() if tot_arr.sum() else 1.0,
        "arrived": tot_arr.sum(),
    }
    return rows, summary
