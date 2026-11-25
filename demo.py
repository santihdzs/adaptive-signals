"""live demo: one scenario, one adaptive controller against the actuated SEMEX plan, in a few seconds.

    python demo.py                      surge on Edison SB, hill climbing
    python demo.py --scenario peak --controller Greedy
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from atsc import data, hyper, scenarios
from atsc.experiments import HORIZON, RESULTS
from atsc.model import VISTRO_EFFECTIVE
from atsc.plotting import CTRL, EDGE, GRID, LABEL, setup
from atsc.simulate import Adaptive, Fixed, simulate


def controller(name, weights):
    if name == "HH":
        tree = hyper.load_tree(RESULTS / "hh_tree.json")
        return hyper.Audited(lambda f: hyper.predict(tree, f), "HH", audit=False, horizon=HORIZON, **weights)
    return Adaptive(name, horizon=HORIZON, **weights)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="surge", choices=["normal", "peak", "surge"])
    p.add_argument("--controller", default="HC", choices=["Greedy", "HC", "SA", "BB", "HH"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", default=str(RESULTS / "demo.png"))
    a = p.parse_args()
    wfile = RESULTS / "weights.json"
    weights = __import__("json").loads(wfile.read_text()) if wfile.exists() else {}
    sc = {s.name: s for s in scenarios.evaluation_scenarios(data.demand_statistics())}[a.scenario]

    base_rows, base = simulate(Fixed(VISTRO_EFFECTIVE, "Fixed-V"), sc, a.seed)
    rows, res = simulate(controller(a.controller, weights), sc, a.seed)

    print(f"{sc.label}, seed {a.seed}, controller {LABEL[a.controller]}\n")
    print(" cycle  clock   SB veh/cyc  plan S1/S2/S3   moved   J pred.   ms")
    for r in rows:
        if r["cycle"] % 3:
            continue
        m = 7 * 60 + r["cycle"] * 150 / 60
        sb = r["arrivals"][3] + r["arrivals"][4]
        g = "/".join(f"{v:2d}" for v in r["plan"])
        print(f" {r['cycle']:5d}  {int(m // 60):02d}:{int(m % 60):02d}  {sb:9.0f}   {g:>12}   {r['moved']:5.1f}  {r['J']:8.2f}  {1000 * r['time']:5.2f}")
    print(f"\nmean delay  {LABEL['Fixed-V']}: {base['delay']:.1f} s/veh   {LABEL[a.controller]}: {res['delay']:.1f} s/veh")
    print(f"worst app.  {base['worst_app']:.1f} vs {res['worst_app']:.1f} s/veh,  max queue {base['queue_max']:.0f} vs {res['queue_max']:.0f} veh")

    setup()
    t = (np.arange(len(rows)) + 0.5) * 150 / 60
    fig, ax = plt.subplots(2, 1, figsize=(7, 4.5), sharex=True)
    for s, ls in zip(range(3), ["-", "--", ":"]):
        ax[0].plot(t, [r["plan"][s] for r in rows], color=CTRL[a.controller]["color"], ls=ls, path_effects=EDGE,
                   label=data.STAGE_SHORT[s])
    ax[0].set_ylabel("green [s]")
    ax[0].legend(loc="upper left", ncol=3, fontsize=7)
    for name, rr in [("Fixed-V", base_rows), (a.controller, rows)]:
        ax[1].plot(t, [r["area"].sum() / 150 for r in rr], color=CTRL[name]["color"], ls=CTRL[name]["ls"],
                   path_effects=EDGE, label=LABEL[name])
    ax[1].set_ylabel("vehicles queued")
    ax[1].set_xlabel("minutes after 07:00")
    ax[1].legend(loc="upper left", fontsize=7)
    if a.scenario == "surge":
        for x in ax:
            x.axvspan(data.SURGE_START_MIN, data.SURGE_START_MIN + data.SURGE_LEN_MIN, color=GRID, alpha=0.25, lw=0)
    fig.tight_layout()
    fig.savefig(a.save, dpi=150)
    print(f"\nplot saved to {a.save}")
    if plt.get_backend().lower() not in ("agg", "pdf"):
        plt.show()


if __name__ == "__main__":
    main()
