"""runs every experiment and writes results/. `python -m atsc.experiments` regenerates everything,
then atsc.report turns the results into the paper's figures, tables and numbers."""
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import data, hyper, scenarios
from .algorithms import ALGORITHMS, feasible_plans
from .model import SEMEX, VISTRO_EFFECTIVE, Intersection, fluid_cycle, violations
from .objective import W_BALANCE, W_CHANGE, Objective
from .simulate import Adaptive, Fixed, simulate

RESULTS = data.ROOT / "results"
# ATSC_QUICK=1 shrinks the run for development only; the reported results use the full settings
QUICK = os.environ.get("ATSC_QUICK") == "1"
EVAL_SEEDS = list(range(2 if QUICK else 10))
TRAIN_SEED0 = 1000
HORIZON = 2
WB_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
WC_GRID = [0.0, 0.02, 0.1, 0.5]
SCALING = [(1, 1), (2, 1), (3, 1), (1, 2), (2, 2), (3, 2), (1, 5), (2, 5), (3, 5), (4, 5)]
if QUICK:
    SCALING = [(1, 1), (2, 1), (1, 5), (2, 5), (3, 5)]
WORKERS = max(1, min(8, (os.cpu_count() or 2) - 1))
BB_NODE_CAP = 1_500_000   # scaling experiment only; a capped time is a lower bound
CONTROLLERS = ["Fixed-P", "Fixed-V", "Fixed-T", "Greedy", "HC", "SA", "BB", "HH"]


def make_controller(spec):
    kind = spec["kind"]
    if kind == "fixed":
        return Fixed(spec["plan"], spec["name"])
    w = spec.get("weights", {})
    if kind == "adaptive":
        return Adaptive(spec["algo"], horizon=HORIZON, **w)
    if kind == "train":
        return hyper.Audited(lambda f: "HC", "HC-audit", horizon=HORIZON, **w)
    if kind == "hh":
        tree = spec["tree"]
        return hyper.Audited(lambda f: hyper.predict(tree, f), "HH", audit=spec.get("audit", True), horizon=HORIZON, **w)
    raise ValueError(kind)


def _job(args):
    spec, scen, seed = args
    ctrl = make_controller(spec)
    t0 = time.perf_counter()
    rows, summary = simulate(ctrl, scen, seed)
    summary["wall"] = time.perf_counter() - t0
    return spec.get("name", spec.get("algo")), scen.name, seed, rows, summary


def run_many(jobs):
    with ProcessPoolExecutor(WORKERS) as ex:
        return list(ex.map(_job, jobs, chunksize=1))


def flatten(results):
    runs, cycles, audit = [], [], []
    x = Intersection()
    for ctrl, scen, seed, rows, s in results:
        r = {"controller": ctrl, "scenario": scen, "seed": seed}
        r.update({k: v for k, v in s.items() if k != "delay_app"})
        r.update({f"delay_{A}": v for A, v in s["delay_app"].items()})
        r["time_ms"] = 1000 * np.mean([z["time"] for z in rows[1:]])
        r["evals"] = np.mean([z["evals"] for z in rows[1:]])
        r["nodes"] = np.mean([z["nodes"] for z in rows[1:]])
        r["moved"] = np.mean([z["moved"] for z in rows[1:]])
        r["violations"] = sum(len(violations(z["plan"], x)) for z in rows)
        runs.append(r)
        for z in rows:
            c = {"controller": ctrl, "scenario": scen, "seed": seed, "cycle": z["cycle"],
                 "g1": z["plan"][0], "g2": z["plan"][1], "g3": z["plan"][2], "moved": z["moved"],
                 "time_ms": 1000 * z["time"], "evals": z["evals"], "nodes": z["nodes"], "J": z["J"], "algo": z["algo"],
                 "queue": z["area"].sum() / x.cycle, "overflow": z["resid"].sum()}
            for A in data.APPROACHES:
                idx = [i for i in range(len(x.names)) if x.approach[i] == A]
                c[f"queue_{A}"] = z["area"][idx].sum() / x.cycle
                c[f"arr_{A}"] = z["arrivals"][idx].sum()
            if z.get("features"):
                c.update(z["features"])
            cycles.append(c)
            if "audit" in z:
                a = {"controller": ctrl, "scenario": scen, "seed": seed, "cycle": z["cycle"], "chosen": z["algo"]}
                a.update(z["features"])
                for alg, (J, t, ev, nd) in z["audit"].items():
                    a.update({f"J_{alg}": J, f"t_{alg}": t, f"evals_{alg}": ev, f"nodes_{alg}": nd})
                a["state"] = json.dumps(z["state"])
                audit.append(a)
    return pd.DataFrame(runs), pd.DataFrame(cycles), pd.DataFrame(audit)


def validation():
    """fluid model vs vistro uniform delay d1, documented effective greens and 15-min analysis volumes"""
    x = Intersection()
    wins = x.windows(VISTRO_EFFECTIVE)
    rows = []
    for i, name in enumerate(x.names):
        v = data.VISTRO_ANALYSIS_VOLUME[name]
        s = x.sat[i] * 3600
        st, en = wins[x.stage[i]]
        g = en - st
        cap = s * g / x.cycle
        a = min(v, cap) / 3600          # hcm caps X at 1 inside d1
        # red first from an empty queue is the steady-state cycle that d1 describes
        _, area, _ = fluid_cycle(0.0, a, x.sat[i], x.cycle - g, x.cycle, x.cycle)
        rows.append({"group": name, "volume": x.volume[i], "analysis_volume": v, "sat": s, "green": g,
                     "X": v / cap, "d1_model": area / (a * x.cycle), "d1_vistro": data.VISTRO_D1[name]})
    return pd.DataFrame(rows)


def boundary_cases():
    x = Intersection()
    cases = {
        "zero demand": scenarios.constant_scenario("zero", 0.0),
        "oversaturated (1.6x)": scenarios.constant_scenario("over", 1.6),
        "no side-street demand": scenarios.constant_scenario("minbind", 1.0, [1, 1, 0, 0, 0]),
        "arterial 1.6x": scenarios.constant_scenario("maxbind", 1.0, [1.6, 1, 1, 1, 1]),
    }
    jobs = [({"kind": "adaptive", "algo": a, "name": a, "weights": WEIGHTS}, s, 0) for s in cases.values() for a in ALGORITHMS]
    out = []
    names = {s.name: k for k, s in cases.items()}
    for ctrl, scen, seed, rows, s in run_many(jobs):
        P = np.array([r["plan"] for r in rows[1:]])
        out.append({"case": names[scen], "algorithm": ctrl, "g_mean": P.mean(0).round(1).tolist(),
                    "g_min": P.min(0).tolist(), "g_max": P.max(0).tolist(),
                    "violations": sum(len(violations(r["plan"], x)) for r in rows), "delay": s["delay"],
                    "served": s["served"]})
    checks = [
        ("cycle 149 s", (65, 36, 37)), ("cycle 151 s", (67, 36, 37)), ("below min green", (80, 10, 49)),
        ("above max green", (100, 20, 19)), ("fractional green", (66.5, 35.5, 37)),
    ]
    for label, plan in checks:
        out.append({"case": "checker: " + label, "algorithm": "-", "violations": len(violations(plan, x))})
    try:
        Intersection(gmin=(60, 50, 40))
        ok = "accepted"
    except ValueError:
        ok = "rejected"
    out.append({"case": "checker: min greens exceed cycle", "algorithm": "-", "violations": ok})
    return pd.DataFrame(out)


def _fixed_job(args):
    plan, scen, seed = args
    _, s = simulate(Fixed(plan), scen, seed, record=False)
    return plan, scen.name, s["delay"], s["worst_app"]


def tune_fixed(train, w_balance):
    """best single fixed plans on the training scenarios: one scored like J without its dynamic terms
    (mean delay + w_B * worst-approach delay), one on mean delay alone. coarse 2 s grid, then 1 s
    refinement around each winner."""
    x = Intersection()

    def score(plans):
        jobs = [(p, s, TRAIN_SEED0 + j) for p in plans for j, s in enumerate(train)]
        with ProcessPoolExecutor(WORKERS) as ex:
            res = list(ex.map(_fixed_job, jobs, chunksize=16))
        df = pd.DataFrame(res, columns=["plan", "scenario", "delay", "worst"])
        g = df.groupby("plan")[["delay", "worst"]].mean()
        g["score"] = g.delay + w_balance * g.worst
        return g

    coarse = score(feasible_plans(x, 2))
    out = {}
    for crit in ("score", "delay"):
        b = coarse[crit].idxmin()
        near = [p for p in feasible_plans(x, 1) if all(abs(p[s] - b[s]) <= 2 for s in range(3))]
        fine = score(near)
        out[crit] = tuple(int(g) for g in fine[crit].idxmin())
        coarse = pd.concat([coarse, fine])
    return out["score"], out["delay"], coarse


def run_tuned_fixed():
    """adds the training-tuned fixed plans to the evaluation results already on disk"""
    dtec = data.load_distrito_tec()
    stats = data.demand_statistics(dtec)
    evals = scenarios.evaluation_scenarios(stats)
    train = scenarios.training_scenarios(dtec, stats)
    weights = json.loads((RESULTS / "weights.json").read_text())
    plan_t, plan_d, grid = tune_fixed(train, weights["w_balance"])
    grid.reset_index().to_csv(RESULTS / "fixed_tuning.csv", index=False)
    (RESULTS / "fixed_tuned.json").write_text(json.dumps({"plan": list(plan_t), "plan_delay_only": list(plan_d)}))
    specs = [{"kind": "fixed", "plan": plan_t, "name": "Fixed-T"}, {"kind": "fixed", "plan": plan_d, "name": "Fixed-D"}]
    runs, cyc, _ = flatten(run_many([(sp, s, seed) for sp in specs for s in evals for seed in EVAL_SEEDS]))
    for f, df in [("eval_runs.csv", runs), ("eval_cycles.csv.gz", cyc)]:
        old = pd.read_csv(RESULTS / f)
        old = old[~old.controller.isin(["Fixed-T", "Fixed-D"])]
        pd.concat([old, df]).to_csv(RESULTS / f, index=False)
    print("tuned fixed plans", plan_t, plan_d, flush=True)


def _scaling_job(args):
    state, H, step, weights = args
    x = Intersection()
    q0, a, prev = state
    out = []
    for name, fn in ALGORITHMS.items():
        obj = Objective(x, H, **weights)
        ctx = obj.context(q0, a, prev)
        kw = {"max_nodes": BB_NODE_CAP} if name == "BB" else {}
        t0 = time.perf_counter()
        plans, info = fn(obj, ctx, np.random.default_rng(0), step=step, **kw)
        out.append({"H": H, "step": step, "algorithm": name, "time": time.perf_counter() - t0,
                    "evals": info["evals"], "nodes": info.get("nodes", 0), "J": info["J"],
                    "capped": info.get("capped", False), "space": len(feasible_plans(x, step)) ** H})
    return out


FAIRNESS_TOL = 0.05     # mean delay we accept to give up to protect the worst-served approach
STABILITY_TOL = 0.01    # mean delay we accept to give up for steadier plans


def select_weights(train):
    """weights chosen on training scenarios only, with HC as the controller.
    w_B: the largest value whose mean delay stays within FAIRNESS_TOL of the delay without a balance term.
    w_C: then the largest value whose mean delay stays within STABILITY_TOL of the delay without a change penalty."""
    jobs = [({"kind": "fixed", "plan": VISTRO_EFFECTIVE, "name": "Fixed-V"}, s, TRAIN_SEED0 + j) for j, s in enumerate(train)]
    for wb, wc in itertools.product(WB_GRID, WC_GRID):
        jobs += [({"kind": "adaptive", "algo": "HC", "name": f"HC|{wb}|{wc}", "weights": {"w_balance": wb, "w_change": wc}},
                  s, TRAIN_SEED0 + j) for j, s in enumerate(train)]
    df, _, _ = flatten(run_many(jobs))
    rows = []
    for wb, wc in itertools.product(WB_GRID, WC_GRID):
        d = df[df.controller == f"HC|{wb}|{wc}"]
        rows.append({"w_balance": wb, "w_change": wc, "delay": d.delay.mean(), "worst_app": d.worst_app.mean(),
                     "moved": d.moved.mean()})
    sweep = pd.DataFrame(rows)
    D = sweep.set_index(["w_balance", "w_change"]).delay
    base = D[(0.0, 0.0)]
    wb = max(w for w in WB_GRID if D[(w, 0.0)] <= (1 + FAIRNESS_TOL) * base)
    wc = max(w for w in WC_GRID if D[(wb, w)] <= (1 + STABILITY_TOL) * D[(wb, 0.0)])
    sweep["selected"] = (sweep.w_balance == wb) & (sweep.w_change == wc)
    fv = df[df.controller == "Fixed-V"]
    sweep["ref_worst"] = fv.worst_app.mean()
    sweep["ref_delay"] = fv.delay.mean()
    return {"w_balance": float(wb), "w_change": float(wc)}, sweep


WEIGHTS = {"w_balance": W_BALANCE, "w_change": W_CHANGE}


def main():
    global WEIGHTS
    RESULTS.mkdir(exist_ok=True)
    t_start = time.time()
    dtec = data.load_distrito_tec()
    stats = data.demand_statistics(dtec)
    (RESULTS / "data_stats.json").write_text(json.dumps({k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in stats.items()}, indent=1))
    evals = scenarios.evaluation_scenarios(stats)
    train = scenarios.training_scenarios(dtec, stats)
    if QUICK:
        train = train[::4]
    pd.DataFrame({s.name: s.rates.sum(1) for s in evals + train}).to_csv(RESULTS / "scenario_totals.csv", index=False)
    np.savez(RESULTS / "scenario_rates.npz", **{s.name: s.rates for s in evals})
    validation().to_csv(RESULTS / "validation.csv", index=False)
    print("data and validation", round(time.time() - t_start), "s", flush=True)

    WEIGHTS, sweep = select_weights(train)
    sweep.to_csv(RESULTS / "weights_sweep.csv", index=False)
    (RESULTS / "weights.json").write_text(json.dumps(WEIGHTS))
    print("weights", WEIGHTS, round(time.time() - t_start), "s", flush=True)

    # hyper-heuristic: label training states along hc trajectories, fit the rules
    jobs = [({"kind": "train", "name": "HC-audit", "weights": WEIGHTS}, s, TRAIN_SEED0 + j) for j, s in enumerate(train)]
    _, _, tr = flatten(run_many(jobs))
    tr.to_csv(RESULTS / "hh_train.csv", index=False)
    rows = hyper.label_rows(tr)
    tree = hyper.fit_tree(rows)
    hyper.save_tree(tree, RESULTS / "hh_tree.json")
    single = {a: sum(c[a] for _, c in rows) for a in hyper.ORDER}
    (RESULTS / "hh_single.json").write_text(json.dumps(single))
    print("hh rules\n" + "\n".join(hyper.rules_text(tree)), round(time.time() - t_start), "s", flush=True)

    # evaluation: every controller, every scenario, every seed, same arrivals
    specs = [{"kind": "fixed", "plan": SEMEX, "name": "Fixed-P"}, {"kind": "fixed", "plan": VISTRO_EFFECTIVE, "name": "Fixed-V"}]
    specs += [{"kind": "adaptive", "algo": a, "name": a, "weights": WEIGHTS} for a in ["BB", "SA", "HC", "Greedy"]]
    specs.insert(2, {"kind": "hh", "tree": tree, "name": "HH", "weights": WEIGHTS})
    jobs = [(sp, s, seed) for sp in specs for s in evals for seed in EVAL_SEEDS]
    runs, cyc, aud = flatten(run_many(jobs))
    runs.to_csv(RESULTS / "eval_runs.csv", index=False)
    cyc.to_csv(RESULTS / "eval_cycles.csv.gz", index=False)
    aud.to_csv(RESULTS / "hh_audit.csv.gz", index=False)
    print("evaluation", round(time.time() - t_start), "s", flush=True)
    (RESULTS / "meta.json").write_text(json.dumps({"runtime_s": time.time() - t_start}))
    t_start = time.time()
    run_tuned_fixed()

    finish(aud, t_start)


def finish(aud=None, t_start=None):
    """complexity and boundary experiments; reads the evaluation audit from disk when called alone"""
    global WEIGHTS
    t_start = t_start or time.time()
    WEIGHTS = json.loads((RESULTS / "weights.json").read_text())
    if aud is None:
        aud = pd.read_csv(RESULTS / "hh_audit.csv.gz")
    # complexity: same decision states, growing horizon and finer grids
    pick = aud[(aud.scenario == "peak") & (aud.seed == 0)].iloc[::9].head(8)
    states = [json.loads(s) for s in pick.state]
    jobs = [(st, H, step, WEIGHTS) for H, step in SCALING for st in states]
    with ProcessPoolExecutor(WORKERS) as ex:
        sc = [r for chunk in ex.map(_scaling_job, jobs, chunksize=1) for r in chunk]
    pd.DataFrame(sc).to_csv(RESULTS / "scaling.csv", index=False)
    print("scaling", round(time.time() - t_start), "s", flush=True)

    boundary_cases().to_csv(RESULTS / "boundary.csv", index=False)
    meta = RESULTS / "meta.json"
    prev = json.loads(meta.read_text()) if meta.exists() else {}
    meta.write_text(json.dumps({"runtime_s": prev.get("runtime_s", 0) + time.time() - t_start, "workers": WORKERS,
                                "horizon": HORIZON, "seeds": EVAL_SEEDS}))
    print("done", round(time.time() - t_start), "s", flush=True)


if __name__ == "__main__":
    import sys
    if "--finish" in sys.argv:
        finish()
    elif "--tuned" in sys.argv:
        run_tuned_fixed()
    else:
        main()
