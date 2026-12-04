"""extended experiments for the full report. they reuse the evaluation scenarios, seeds and weights and
change one thing at a time: a design-hour stress test (vistro analysis volumes held for an hour), the
forecast, the horizon, the maximum-green envelope, detector noise and the balance weight.

`python -m atsc.extended` writes results/extended/; `python -m atsc.extended --report` turns them into
the full report's figures, tables and numbers."""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import data, scenarios
from .experiments import EVAL_SEEDS, HORIZON, RESULTS, WORKERS
from .model import SEMEX, VISTRO_EFFECTIVE, Intersection, violations
from .simulate import Adaptive, Fixed, simulate

OUT = RESULTS / "extended"
DESIGN_CTRLS = ["Fixed-P", "Fixed-V", "Fixed-T", "Fixed-D", "Greedy", "HC", "SA", "BB"]


class Perfect(Adaptive):
    """forecast = the true expected arrival rate over the horizon, a ceiling on what better prediction can buy"""

    def __init__(self, algorithm, rates, **kw):
        super().__init__(algorithm, **kw)
        self.lam = np.repeat(rates / 3600.0, scenarios.INTERVAL, axis=0)

    def observe(self, obs):
        k, C = obs["cycle"], self.x.cycle
        self.a_hat = self.lam[k * C:(k + self.H) * C].mean(0)


class Noisy(Adaptive):
    """detector counts and queues read with multiplicative gaussian error of relative size sigma"""

    def __init__(self, algorithm, sigma, **kw):
        super().__init__(algorithm, **kw)
        self.sigma = sigma

    def decide(self, obs):
        if obs["counts"] is not None:
            rng = np.random.default_rng((self.seed, obs["cycle"], 99))

            def read(v):
                v = np.asarray(v, float)
                return np.maximum(0.0, v * (1 + self.sigma * rng.standard_normal(len(v))))
            obs = {**obs, "counts": read(obs["counts"]), "queue": read(obs["queue"])}
        return super().decide(obs)


def envelope(factor):
    return tuple(int(factor * g) for g in data.stage_greens())


def design_scenario(stats):
    """the peak scenario with its busiest hour replaced by vistro's analysis volumes (V/PHF). vistro applies
    that rate for a 15-minute analysis period; holding it for an hour is a deliberately harsher test."""
    peak = scenarios.evaluation_scenarios(stats)[1]
    rates = peak.rates.copy()
    tot = rates.sum(1)
    k = int(np.argmax([tot[j:j + 4].sum() for j in range(len(tot) - 3)]))
    rates[k:k + 4] = [data.VISTRO_ANALYSIS_VOLUME[g[0]] for g in data.LANE_GROUPS]
    return scenarios.Scenario("design", rates, "Design hour"), k


def pin_rmin(ctrl):
    """the envelope also sets r_min, the residual-queue weight of J; pin it to the evaluated envelope's so
    only the constraint changes"""
    x0 = Intersection()
    rmin = tuple(x0.min_red(x0.stage[i]) for i in range(len(x0.names)))
    reset = ctrl.reset

    def pinned(x, seed):
        reset(x, seed)
        ctrl.obj.rmin = rmin
    ctrl.reset = pinned
    return ctrl


def build(spec, scen):
    if spec["kind"] == "fixed":
        return Fixed(spec["plan"], spec["name"])
    kw = {"horizon": spec.get("horizon", HORIZON), "alpha": spec.get("alpha", data.SMOOTHING_ALPHA), **spec["weights"]}
    if spec.get("forecast") == "perfect":
        ctrl = Perfect(spec["algo"], scen.rates, **kw)
    elif spec.get("sigma"):
        ctrl = Noisy(spec["algo"], spec["sigma"], **kw)
    else:
        ctrl = Adaptive(spec["algo"], **kw)
    return pin_rmin(ctrl) if "gmax_factor" in spec else ctrl


def _job(args):
    spec, scen, seed = args
    x = Intersection(gmax=envelope(spec.get("gmax_factor", data.MAX_GREEN_FACTOR)))
    rows, s = simulate(build(spec, scen), scen, seed, x=x)
    out = {"group": spec.get("group", ""), "variant": spec["name"], "scenario": scen.name, "seed": seed,
           "delay": s["delay"], "worst_app": s["worst_app"], "queue_mean": s["queue_mean"], "queue_max": s["queue_max"],
           "queue_resid": s["queue_resid"], "served": s["served"],
           "moved": float(np.mean([r["moved"] for r in rows[1:]])),
           "time_ms": 1000 * float(np.mean([r["time"] for r in rows[1:]])),
           "violations": sum(len(violations(r["plan"], x)) for r in rows),
           "s1_at_max": float(np.mean([r["plan"][0] >= x.gmax[0] for r in rows[1:]]))}
    out.update({f"delay_{A}": v for A, v in s["delay_app"].items()})
    cyc = None
    if scen.name == "design":
        cyc = [{"variant": spec["name"], "seed": seed, "cycle": r["cycle"], "g1": r["plan"][0], "g2": r["plan"][1],
                "g3": r["plan"][2], "queue": r["area"].sum() / x.cycle} for r in rows]
    return out, cyc


def run(jobs):
    with ProcessPoolExecutor(WORKERS) as ex:
        return list(ex.map(_job, jobs, chunksize=1))


def variants(weights):
    """one change at a time from the evaluated hill-climbing controller"""
    base = {"kind": "adaptive", "algo": "HC", "weights": weights}
    out = [("base", "base", {})]
    out += [("forecast", f"alpha={a:g}", {"alpha": a}) for a in (0.25, 0.75, 1.0)]
    out += [("forecast", "perfect", {"forecast": "perfect"})]
    out += [("horizon", f"H={h}", {"horizon": h}) for h in (1, 3)]
    out += [("envelope", f"gmax={f:g}x", {"gmax_factor": f}) for f in (1.25, 2.0)]
    out += [("noise", f"sigma={s:g}", {"sigma": s}) for s in (0.1, 0.25)]
    out += [("balance", f"wB={w:g}", {"weights": {**weights, "w_balance": w}}) for w in (0.0, 0.25, 1.0, 2.0)]
    return [{**base, **kw, "group": g, "name": n} for g, n, kw in out]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stats = data.demand_statistics(data.load_distrito_tec())
    evals = scenarios.evaluation_scenarios(stats)
    design, k = design_scenario(stats)
    weights = json.loads((RESULTS / "weights.json").read_text())
    tuned = json.loads((RESULTS / "fixed_tuned.json").read_text())
    np.save(OUT / "design_rates.npy", design.rates)

    plans = {"Fixed-P": SEMEX, "Fixed-V": VISTRO_EFFECTIVE, "Fixed-T": tuple(tuned["plan"]),
             "Fixed-D": tuple(tuned["plan_delay_only"])}
    specs = [{"kind": "fixed", "plan": plans[c], "name": c} for c in DESIGN_CTRLS if c in plans]
    specs += [{"kind": "adaptive", "algo": c, "name": c, "weights": weights} for c in DESIGN_CTRLS if c not in plans]
    res = run([(sp, design, seed) for sp in specs for seed in EVAL_SEEDS])
    pd.DataFrame([r for r, _ in res]).to_csv(OUT / "design_runs.csv", index=False)
    pd.DataFrame([c for _, cyc in res for c in cyc]).to_csv(OUT / "design_cycles.csv", index=False)
    (OUT / "design_meta.json").write_text(json.dumps({"hour_start_interval": k}))
    print("design hour", round(time.time() - t0), "s", flush=True)

    res = run([(sp, s, seed) for sp in variants(weights) for s in evals for seed in EVAL_SEEDS])
    pd.DataFrame([r for r, _ in res]).to_csv(OUT / "sensitivity.csv", index=False)
    print("sensitivity", round(time.time() - t0), "s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    if "--report" in sys.argv:
        from .extended_report import main as report
        report()
    else:
        main()
