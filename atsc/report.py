"""turns results/ into paper/figures, slides/figures, paper/tables and paper/generated/numbers.tex.
nothing in the paper or slides is typed by hand: `python -m atsc.report`."""
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

from . import data, hyper
from .model import SEMEX, VISTRO_EFFECTIVE, Intersection
from .plotting import APP, APP_MARK, CTRL, EDGE, GRID, INK, LABEL, STAGE, legend_below, line, save, setup

R = data.ROOT / "results"
TABLES = data.ROOT / "paper" / "tables"
GEN = data.ROOT / "paper" / "generated"
CTRLS = ["Fixed-P", "Fixed-V", "Fixed-T", "Greedy", "HC", "SA", "BB", "HH"]
TABLE_CTRLS = ["Fixed-P", "Fixed-V", "Fixed-T", "Fixed-D", "Greedy", "HC", "SA", "BB", "HH"]
ADAPT = ["Greedy", "HC", "SA", "BB", "HH"]
SCEN = ["normal", "peak", "surge"]
SCEN_LABEL = {"normal": "Normal", "peak": "Peak hour", "surge": "Surge (Edison SB)"}
X = Intersection()
C = X.cycle
CLOCK0 = 7 * 60  # scenarios start at 07:00


def clock(minutes):
    return [f"{int((CLOCK0 + m) // 60):02d}:{int((CLOCK0 + m) % 60):02d}" for m in minutes]


def time_axis(ax, max_min=180, every=30):
    t = np.arange(0, max_min + 1, every)
    ax.set_xticks(t)
    ax.set_xticklabels(clock(t))
    ax.set_xlim(0, max_min)


def load():
    runs = pd.read_csv(R / "eval_runs.csv")
    cyc = pd.read_csv(R / "eval_cycles.csv.gz")
    aud = pd.read_csv(R / "hh_audit.csv.gz")
    return runs, cyc, aud


# figures

def fig_intersection(cyc):
    fig = plt.figure(figsize=(6.27, 2.05))
    ax = fig.add_axes([0.0, 0.02, 0.30, 0.96])
    ax.set_xlim(-10, 10)
    ax.set_ylim(-10, 10)
    ax.set_aspect("equal")
    ax.axis("off")
    road = "#e9e8ea"
    ax.add_patch(Rectangle((-10, -3.2), 20, 6.4, color=road, lw=0))
    ax.add_patch(Rectangle((-2.6, -10), 5.2, 20, color=road, lw=0))
    ax.plot([-10, -2.6], [0, 0], color=INK, lw=0.6, ls="--")
    ax.plot([2.6, 10], [0, 0], color=INK, lw=0.6, ls="--")
    ax.plot([0, 0], [3.2, 10], color=INK, lw=0.6, ls="--")
    ax.plot([0, 0], [-10, -3.2], color=INK, lw=0.6, ls="--")
    vol = {g[1]: 0 for g in data.LANE_GROUPS}
    for g in data.LANE_GROUPS:
        vol[g[1]] += g[4]
    arrows = {"EB": ((-9.5, -1.6), (-3.2, -1.6), 0), "WB": ((9.5, 1.6), (3.2, 1.6), 0),
              "NB": ((1.3, -9.5), (1.3, -3.8), 1), "SB": ((-1.3, 9.5), (-1.3, 3.8), 2)}
    for A, (p0, p1, st) in arrows.items():
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, lw=2.2, color=STAGE[st],
                                     path_effects=EDGE))
    ax.text(-9.8, -3.8, f"EB {vol['EB']}", fontsize=7, va="top")
    ax.text(9.8, 3.8, f"WB {vol['WB']}", fontsize=7, ha="right", va="bottom")
    ax.text(3.0, -9.8, f"NB {vol['NB']}", fontsize=7, va="bottom")
    ax.text(-3.0, 9.8, f"SB {vol['SB']}", fontsize=7, ha="right", va="top")
    ax.text(-9.8, -9.8, "Av. Ruiz Cortines", fontsize=6.5, style="italic", va="bottom")
    ax.text(3.0, 9.8, "Av. Edison", fontsize=6.5, style="italic", va="top")

    ax2 = fig.add_axes([0.50, 0.2, 0.49, 0.66])
    peak = cyc[(cyc.scenario == "peak") & (cyc.controller == "HC") & (cyc.cycle > 0)]
    hc = tuple(int(round(v)) for v in peak[["g1", "g2", "g3"]].mean())
    plans = [("SEMEX programmed", SEMEX), ("VISTRO effective", VISTRO_EFFECTIVE), ("HC mean, peak", hc)]
    for r, (name, p) in enumerate(plans):
        t = 0
        for s in range(3):
            ax2.barh(r, p[s], left=t, color=STAGE[s], edgecolor=INK, lw=0.5, height=0.6)
            ax2.text(t + p[s] / 2, r, f"{p[s]}", ha="center", va="center", fontsize=7)
            t += p[s]
            ax2.barh(r, X.clearance[s], left=t, color="white", edgecolor=INK, lw=0.5, height=0.6, hatch="////")
            t += X.clearance[s]
    ax2.set_yticks(range(len(plans)))
    ax2.set_yticklabels([p[0] for p in plans], fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, C)
    ax2.set_xticks(range(0, C + 1, 25))
    ax2.set_xlabel("time in cycle [s]  (cycle $C$ = 150 s)")
    h = [Patch(facecolor=STAGE[s], edgecolor=INK, lw=0.5, label=data.STAGE_NAMES[s]) for s in range(3)]
    h.append(Patch(facecolor="white", edgecolor=INK, lw=0.5, hatch="////", label="amber + all-red"))
    ax2.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.3), ncol=4, fontsize=6.5, frameon=False,
               handlelength=1.2, columnspacing=0.8)
    save(fig, "fig_intersection")


def fig_demand():
    rates = np.load(R / "scenario_rates.npz")
    fig, axes = plt.subplots(1, 3, figsize=(6.27, 2.0), sharey=True)
    t = np.arange(0, 181, 15)
    for ax, s in zip(axes, SCEN):
        r = rates[s]
        for A in data.APPROACHES:
            idx = [i for i, g in enumerate(data.LANE_GROUPS) if g[1] == A]
            y = r[:, idx].sum(1)
            ax.step(t, np.append(y, y[-1]), where="post", color=APP[A], lw=1.5, path_effects=EDGE, label=A)
        ax.set_yscale("log")
        ax.set_title(SCEN_LABEL[s])
        time_axis(ax, every=60)
        if s == "surge":
            ax.axvspan(data.SURGE_START_MIN, data.SURGE_START_MIN + data.SURGE_LEN_MIN, color=GRID, alpha=0.25, lw=0)
    axes[0].set_ylabel("arrival rate [veh/h]")
    axes[0].set_ylim(150, 4000)
    axes[0].set_yticks([200, 500, 1000, 2000])
    axes[0].set_yticklabels(["200", "500", "1000", "2000"])
    axes[0].minorticks_off()
    h, lab = axes[0].get_legend_handles_labels()
    legend_below(fig, h, lab, 4)
    fig.tight_layout()
    save(fig, "fig_demand")


def fig_kpi(runs):
    fig, axes = plt.subplots(1, 2, figsize=(6.27, 2.15))
    w = 0.1
    for ax, col, lab in zip(axes, ["delay", "worst_app"], ["mean delay [s/veh]", "worst-approach delay [s/veh]"]):
        for j, c in enumerate(CTRLS):
            d = runs[runs.controller == c].groupby("scenario")[col]
            m, sd = d.mean().reindex(SCEN), d.std().reindex(SCEN)
            xs = np.arange(3) + (j - 3.5) * w
            ax.bar(xs, m, w, yerr=sd, color=CTRL[c]["color"], edgecolor=INK, lw=0.4, label=LABEL[c],
                   error_kw={"lw": 0.6, "capsize": 1.5, "ecolor": INK})
        ax.set_xticks(range(3))
        ax.set_xticklabels(["Normal", "Peak", "Surge"], fontsize=8)
        ax.set_yscale("log")
        ax.set_ylabel(lab)
    axes[0].set_ylim(10, 400)
    axes[1].set_ylim(10, 600)
    h, lab = axes[0].get_legend_handles_labels()
    legend_below(fig, h, lab, 4)
    fig.tight_layout()
    save(fig, "fig_kpi")


def _mean_by_cycle(cyc, scen, col, ctrls=CTRLS):
    d = cyc[cyc.scenario == scen]
    return {c: d[d.controller == c].groupby("cycle")[col].mean() for c in ctrls}


def fig_surge(cyc):
    fig, axes = plt.subplots(3, 1, figsize=(6.27, 3.0), sharex=True)
    t0, t1 = data.SURGE_START_MIN, data.SURGE_START_MIN + data.SURGE_LEN_MIN
    cols = [("g3", "S3 green [s]"), ("g1", "S1 green [s]"), ("queue_SB", "SB queue [veh]")]
    for ax, (col, lab) in zip(axes, cols):
        ax.axvspan(t0, t1, color=GRID, alpha=0.25, lw=0)
        for c, s in _mean_by_cycle(cyc, "surge", col).items():
            line(ax, (s.index + 0.5) * C / 60, s.values, c)
        ax.set_ylabel(lab, fontsize=8)
    axes[0].axhline(X.gmin[2], color=INK, lw=0.6, ls=":", zorder=0)
    axes[1].axhline(X.gmax[0], color=INK, lw=0.6, ls=":", zorder=0)
    axes[0].text((t0 + t1) / 2, axes[0].get_ylim()[1], "SB demand x2", ha="center", va="bottom", fontsize=7)
    time_axis(axes[-1])
    h, lab = axes[0].get_legend_handles_labels()
    legend_below(fig, h, lab, 4)
    fig.tight_layout()
    save(fig, "fig_surge")


def fig_queue(cyc):
    fig, axes = plt.subplots(1, 2, figsize=(6.27, 2.0), sharey=True)
    for ax, s in zip(axes, ["peak", "surge"]):
        for c, v in _mean_by_cycle(cyc, s, "queue").items():
            line(ax, (v.index + 0.5) * C / 60, v.values, c)
        ax.set_yscale("log")
        ax.set_title(SCEN_LABEL[s])
        time_axis(ax, every=60)
    axes[0].set_ylabel("vehicles queued, all approaches")
    axes[0].set_yticks([10, 30, 100, 300])
    axes[0].set_yticklabels(["10", "30", "100", "300"])
    axes[0].set_ylim(8, 700)
    axes[0].minorticks_off()
    h, lab = axes[0].get_legend_handles_labels()
    legend_below(fig, h, lab, 4)
    fig.tight_layout()
    save(fig, "fig_queue")


def fig_runtime(sc):
    fig, axes = plt.subplots(1, 2, figsize=(6.27, 2.1))
    g = sc.groupby(["algorithm", "space"]).agg(time=("time", "median"), evals=("evals", "median"),
                                                nodes=("nodes", "median"), capped=("capped", "any")).reset_index()
    for a in ["Greedy", "HC", "SA", "BB"]:
        d = g[g.algorithm == a].sort_values("space")
        st = CTRL[a]
        kw = dict(color=st["color"], marker=st["marker"], ms=4, ls=st["ls"], lw=1.3, label=LABEL[a],
                  path_effects=EDGE, markeredgecolor=INK, markeredgewidth=0.4)
        axes[0].plot(d.space, d.time * 1000, **kw)
        axes[1].plot(d.space, d.nodes if a == "BB" else d.evals, **kw)
        cap = d[d.capped]
        if len(cap):
            # node cap reached: the point is a lower bound
            for ax, yv in ((axes[0], cap.time * 1000), (axes[1], cap.nodes)):
                ax.plot(cap.space, yv, ls="", marker=st["marker"], ms=7, mfc="white", mec=INK, mew=0.8, zorder=5)
                for xv, y in zip(cap.space, yv):
                    ax.annotate("cap", (xv, y), textcoords="offset points", xytext=(-4, 6), fontsize=6.5, ha="right")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"plans in search space $|\mathcal{X}|$")
    axes[0].set_ylabel("time per decision [ms]")
    axes[1].set_ylabel("evaluations (B\\&B: nodes)" if plt.rcParams["text.usetex"] else "evaluations (B&B: nodes)")
    h, lab = axes[0].get_legend_handles_labels()
    legend_below(fig, h, lab, 4)
    fig.tight_layout()
    save(fig, "fig_runtime")


def fig_hh(aud):
    d = aud[(aud.scenario == "surge") & (aud.seed == 0)].sort_values("cycle")
    J = d[[f"J_{a}" for a in hyper.ORDER]].to_numpy()
    E = np.array([[hyper.effort(r, a) for a in hyper.ORDER] for _, r in d.iterrows()])
    best = J.min(1, keepdims=True)
    cost = 100 * (J - best) / best + hyper.KAPPA * E / 1e4
    oracle = cost.argmin(1)
    chosen = d.chosen.map(hyper.ORDER.index).to_numpy()
    tm = (d.cycle.to_numpy() + 0.5) * C / 60
    fig, axes = plt.subplots(4, 1, figsize=(6.27, 2.6), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 1, 1.3]})
    for ax, f in zip(axes[:3], hyper.FEATURES):
        ax.plot(tm, d[f], color=INK, lw=1.0)
        ax.set_ylabel({"dos": "$X_c$", "change": "$\\nu$", "imbalance": "$u$"}[f], fontsize=9, rotation=0, labelpad=10, va="center")
        ax.axvspan(data.SURGE_START_MIN, data.SURGE_START_MIN + data.SURGE_LEN_MIN, color=GRID, alpha=0.25, lw=0)
        ax.set_ylim(bottom=0)
    ax = axes[3]
    ax.axvspan(data.SURGE_START_MIN, data.SURGE_START_MIN + data.SURGE_LEN_MIN, color=GRID, alpha=0.25, lw=0)
    for k, a in enumerate(hyper.ORDER):
        m = oracle == k
        ax.scatter(tm[m], np.full(m.sum(), k + 0.15), s=14, color=CTRL[a]["color"], edgecolor=INK, lw=0.4,
                   marker="o")
        m2 = chosen == k
        ax.scatter(tm[m2], np.full(m2.sum(), k - 0.15), s=18, color=CTRL["HH"]["color"], edgecolor=INK, lw=0.4,
                   marker="*")
    ax.set_yticks(range(4))
    ax.set_yticklabels(hyper.ORDER, fontsize=7)
    ax.set_ylim(-0.6, 3.6)
    ax.set_ylabel("algorithm", fontsize=7)
    time_axis(ax)
    h = [Line2D([], [], marker="*", ls="", color=CTRL["HH"]["color"], markeredgecolor=INK, label="hyper-heuristic choice"),
         Line2D([], [], marker="o", ls="", color="#d9d9d9", markeredgecolor=INK, label="oracle (best in hindsight)")]
    legend_below(fig, h, [x.get_label() for x in h], 2)
    fig.tight_layout()
    save(fig, "fig_hh")


# tables

def sig2(x):
    """two significant digits for prose, e.g. 0.139 -> 0.14, 13.48 -> 13"""
    return np.format_float_positional(float(f"{x:.2g}"), trim="-")


def tex_escape(s):
    return str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def write_table(name, header, rows, colspec, size="footnotesize", note=None):
    lines = [rf"\begin{{{size}}}", rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(r"\midrule" if r == "MID" else " & ".join(str(v) for v in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\end{{{size}}}"]
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")


def table_provenance(stats):
    cls = {"direct": "available", "estimated": "estimated", "assumption": "assumption"}
    rows = []
    for var, val, c, src in data.PROVENANCE:
        if var == "Off-peak demand level":
            val = f"{stats['offpeak_ratio']:.3f} of peak"
        rows.append([var, tex_escape(val).replace("$", "$"), cls[c], tex_escape(src)])
    write_table("provenance", ["Variable", "Value", "Class", "Source or justification"], rows,
                r">{\raggedright\arraybackslash}p{3.2cm}>{\raggedright\arraybackslash}p{3.9cm}p{1.5cm}>{\raggedright\arraybackslash}p{6.1cm}", size="scriptsize")


def table_intersection(val):
    rows = []
    for s in range(3):
        rows.append([data.STAGE_NAMES[s], SEMEX[s] + X.clearance[s], SEMEX[s], VISTRO_EFFECTIVE[s],
                     X.clearance[s], X.gmin[s], X.gmax[s]])
    write_table("stages", ["Stage", "Split", "Green", "VISTRO eff.", "Y+AR", "Min", "Max"], rows, "lrrrrrr")
    rows = []
    for _, r in val.iterrows():
        rows.append([r.group, int(r.volume), int(round(r.sat)), f"{r.volume / r.sat:.3f}", f"{r.X:.2f}",
                     f"{r.d1_model:.1f}", f"{r.d1_vistro:.1f}"])
    write_table("lanegroups", ["Lane group", "$V$ [veh/h]", "$s$ [veh/h]", "$V/s$", "$X$", "$d_1$ model", "$d_1$ VISTRO"],
                rows, "lrrrrrr")


def table_weights(sweep):
    wbs = sorted(sweep.w_balance.unique())
    wcs = sorted(sweep.w_change.unique())
    rows = []
    for wb in wbs:
        row = [f"{wb:g}"]
        for wc in wcs:
            r = sweep[(sweep.w_balance == wb) & (sweep.w_change == wc)].iloc[0]
            cell = f"{r.delay:.1f} / {r.worst_app:.1f} / {r.moved:.1f}"
            row.append(rf"\textbf{{{cell}}}" if r.selected else cell)
        rows.append(row)
    write_table("weights", [r"$w_B \backslash w_C$"] + [f"{w:g}" for w in wcs], rows, "l" + "c" * len(wcs))


def table_kpi(runs):
    """one row per controller, scenarios as column groups"""
    cols = [("delay", "{:.1f}"), ("worst_app", "{:.1f}"), ("queue_mean", "{:.1f}"), ("queue_max", "{:.0f}"),
            ("queue_resid", "{:.1f}"), ("moved", "{:.1f}")]
    rows = []
    short = {"BB": "B\\&B"}
    for c in TABLE_CTRLS:
        row = [short.get(c, c)]
        for s_ in SCEN:
            g = runs[(runs.scenario == s_) & (runs.controller == c)]
            row += [fmt.format(g[col].mean()) for col, fmt in cols]
        t = runs[runs.controller == c]
        row.append("--" if c.startswith("Fixed") else f"{t.time_ms.mean():.2f}")
        rows.append(row)
    sub = ["$d$", "$d_w$", "$\\bar Q$", "$Q_{\\max}$", "Ovf.", "$\\Delta g$"]
    head = ["", r"\multicolumn{6}{c}{Normal}", r"\multicolumn{6}{c}{Peak hour}", r"\multicolumn{6}{c}{Surge}", ""]
    TABLES.mkdir(parents=True, exist_ok=True)
    lines = [r"\begin{scriptsize}", r"\setlength{\tabcolsep}{2.1pt}", r"\begin{tabular}{l" + "rrrrrr" * 3 + "r}", r"\toprule",
             " & ".join(head) + r" \\", r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}\cmidrule(lr){14-19}",
             " & ".join(["Controller"] + sub * 3 + ["ms"]) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{scriptsize}"]
    (TABLES / "kpi.tex").write_text("\n".join(lines) + "\n")


def optimality(aud):
    J = aud[[f"J_{a}" for a in hyper.ORDER]].to_numpy()
    best = J.min(1, keepdims=True)
    gap = 100 * (J - best) / best
    out = {}
    for k, a in enumerate(hyper.ORDER):
        out[a] = {"gap_mean": gap[:, k].mean(), "gap_p95": np.percentile(gap[:, k], 95), "gap_max": gap[:, k].max(),
                  "opt": 100 * np.mean(gap[:, k] < 1e-6), "time": 1000 * aud[f"t_{a}"].mean(),
                  "effort": aud[f"nodes_{a}" if a == "BB" else f"evals_{a}"].mean()}
    return out, len(aud)


def table_effort(aud):
    opt, n = optimality(aud)
    rows = [[LABEL[a], f"{o['gap_mean']:.3f}", f"{o['gap_p95']:.3f}", f"{o['gap_max']:.2f}", f"{o['opt']:.1f}",
             f"{o['time']:.2f}", f"{o['effort']:.0f}"] for a, o in opt.items()]
    write_table("effort", ["Algorithm", "Mean gap [\\%]", "P95 gap", "Max gap", "Optimal [\\%]", "ms/decision",
                           "Evals / nodes"], rows, "lrrrrrr")
    return opt, n


def response(cyc):
    k0 = data.SURGE_START_MIN * 60 // C
    k1 = (data.SURGE_START_MIN + data.SURGE_LEN_MIN) * 60 // C
    out = {}
    d = cyc[cyc.scenario == "surge"]
    for c in CTRLS:
        g = d[d.controller == c].groupby("cycle")[["g1", "g2", "g3", "queue_SB"]].mean()
        pre = g.loc[k0 - 12:k0 - 1].mean()
        dur = g.loc[k0 + 2:k1 - 1].mean()
        post = g.loc[k1 + 8:k1 + 20].mean()
        delta = dur.g3 - pre.g3
        react = recover = None
        if delta > 2:
            half = pre.g3 + 0.5 * delta
            react = int(next((k for k in range(k0, k1) if g.g3[k] >= half), k1) - k0 + 1)
            recover = int(next((k for k in range(k1, len(g)) if g.g3[k] <= half), len(g)) - k1 + 1)
        out[c] = {"pre": pre, "dur": dur, "post": post, "delta": delta, "react": react, "recover": recover,
                  "sbq_dur": dur.queue_SB, "sbq_pre": pre.queue_SB}
    return out


def table_response(resp):
    rows = []
    for c in CTRLS:
        r = resp[c]
        if r["delta"] > 2:
            verdict = "increase S3, take from S1" if r["dur"].g1 < r["pre"].g1 - 2 else "increase S3"
        elif r["delta"] < -2:
            verdict = "decrease S3"
        else:
            verdict = "preserve"
        f = lambda p: f"{p.g1:.0f}/{p.g2:.0f}/{p.g3:.0f}"
        rows.append([c if c.startswith("Fixed") else LABEL[c], f(r["pre"]), f(r["dur"]), f(r["post"]),
                     "--" if r["react"] is None else r["react"], "--" if r["recover"] is None else r["recover"],
                     f"{r['sbq_dur']:.1f}", verdict])
    write_table("response", ["Controller", "Before", "During", "After", "React", "Recover", "SB $Q$", "Behaviour"],
                rows, "lccccccl", size="scriptsize")


def complexity(sc):
    out = {}
    for a in ["Greedy", "HC", "SA", "BB"]:
        d = sc[sc.algorithm == a].groupby("space").median(numeric_only=True).reset_index()
        d = d[d.space > d.space.min()] if a == "BB" else d
        slope = np.polyfit(np.log10(d.space), np.log10(d.time), 1)[0]
        out[a] = {"slope": slope, "t_min": 1000 * d.time.min(), "t_max": 1000 * d.time.max()}
    return out


def table_complexity(cx, sc):
    theory = {
        "Greedy": (r"$O(\tfrac{G}{\Delta}\log n + Hm)$", r"$O(n)$"),
        "HC": (r"$O(I\,H^2 n^2 m)$", r"$O(Hn)$"),
        "SA": (r"$O(B\,Hm)$, $B = 250\,H(n-1)$", r"$O(Hn)$"),
        "BB": (r"$O(|\mathcal{X}_1|^H H m)$ worst case", r"$O(Hn\,\tfrac{G}{\Delta})$"),
    }
    rows = [[LABEL[a], theory[a][0], theory[a][1], f"{cx[a]['slope']:.2f}", f"{cx[a]['t_min']:.2f}",
             f"{cx[a]['t_max']:.1f}"] for a in cx]
    write_table("complexity", ["Algorithm", "Time per decision", "Space", "Slope", "min ms", "max ms"], rows,
                "llcrrr", size="scriptsize")


def table_boundary(b):
    rows = []
    for case, g in b[~b.case.str.startswith("checker")].groupby("case", sort=False):
        cells = []
        for a in ["Greedy", "HC", "SA", "BB"]:
            r = g[g.algorithm == a].iloc[0]
            gm = json.loads(r.g_mean) if isinstance(r.g_mean, str) else r.g_mean
            cells.append("/".join(f"{v:.0f}" for v in gm))
        rng = lambda col: [json.loads(v) if isinstance(v, str) else v for v in g[col]]
        lo = np.min(rng("g_min"), axis=0)
        hi = np.max(rng("g_max"), axis=0)
        rows.append([re.sub(r"(\d)x", r"\1$\\times$", case)] + cells + ["/".join(str(int(v)) for v in lo) + " to " + "/".join(str(int(v)) for v in hi),
                     int(g.violations.astype(float).sum()), f"{g.delay.min():.1f}--{g.delay.max():.1f}"])
    write_table("boundary", ["Case", "Greedy", "HC", "SA", "B\\&B", "Range (all)", "Viol.", "Delay"], rows,
                "lccccccc", size="scriptsize")


def kappa_sweep(tr, aud):
    """rules learned at several effort prices, scored on the evaluation states the rules never saw"""
    rows = []
    J = aud[[f"J_{a}" for a in hyper.ORDER]].to_numpy()
    T = aud[[f"t_{a}" for a in hyper.ORDER]].to_numpy()
    E = np.array([[hyper.effort(r, a) for a in hyper.ORDER] for _, r in aud.iterrows()])
    best = J.min(1)
    idx = np.arange(len(aud))
    feats = [{f: r[f] for f in hyper.FEATURES} for _, r in aud.iterrows()]
    for kappa in hyper.KAPPA_SWEEP:
        train_rows = hyper.label_rows(tr, kappa)
        tree = hyper.fit_tree(train_rows)
        single = min(hyper.ORDER, key=lambda a: sum(c[a] for _, c in train_rows))
        cost = 100 * (J - best[:, None]) / best[:, None] + kappa * E / 1e4
        pick = np.array([hyper.ORDER.index(hyper.predict(tree, f)) for f in feats])
        orc = cost.argmin(1)
        res = {}
        for name, ch in [("HH", pick), ("single", np.full(len(aud), hyper.ORDER.index(single))), ("oracle", orc)]:
            res[name] = {"gap": (100 * (J[idx, ch] - best) / best).mean(), "time": 1000 * T[idx, ch].mean(),
                         "effort": E[idx, ch].mean(), "cost": cost[idx, ch].mean()}
        rows.append({"kappa": kappa, "rule": compact_rule(tree), "single": single, "agree": 100 * np.mean(pick == orc),
                     **{f"{k}_{m}": v[m] for k, v in res.items() for m in v}})
    return pd.DataFrame(rows)


def compact_rule(tree, top=True):
    if "leaf" in tree:
        return f"always {tree['leaf']}" if top else tree["leaf"]
    f = {"dos": "$X_c$", "change": "$\\nu$", "imbalance": "$u$"}[tree["feature"]]
    return f"{f}$\\le${tree['threshold']:.2f}: {compact_rule(tree['le'], False)}, else {compact_rule(tree['gt'], False)}"


def table_hh(ks):
    rows = [[f"{r.kappa:g}", r.rule, r.single, f"{r.HH_gap:.3f} / {r.HH_time:.2f}",
             f"{r.single_gap:.3f} / {r.single_time:.2f}", f"{r.oracle_gap:.3f} / {r.oracle_time:.2f}", f"{r.agree:.0f}"]
            for _, r in ks.iterrows()]
    write_table("hh", [r"$\kappa$", "Learned rule", "Best single", "HH gap/ms", "Single gap/ms", "Oracle gap/ms",
                       r"Agree [\%]"], rows, r"rlllccr", size="scriptsize")


# numbers shared by paper and slides

def macro_name(*parts):
    s = "".join(p.replace("-", "").replace("_", "").replace(" ", "") for p in parts)
    digits = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven",
              "8": "Eight", "9": "Nine"}
    return "".join(digits.get(ch, ch) for ch in s)


def write_numbers(stats, runs, val, sweep, weights, opt, n_states, cx, resp, ks, tr, meta, tree, sc):
    N = {}
    cap = {"normal": "Normal", "peak": "Peak", "surge": "Surge"}
    for s in SCEN:
        d = runs[runs.scenario == s].groupby("controller")
        for c in TABLE_CTRLS:
            g = d.get_group(c)
            key = c.replace("-", "")
            N[macro_name("Delay", cap[s], key)] = f"{g.delay.mean():.1f}"
            N[macro_name("DelaySd", cap[s], key)] = f"{g.delay.std():.1f}"
            N[macro_name("Worst", cap[s], key)] = f"{g.worst_app.mean():.1f}"
            N[macro_name("Qmax", cap[s], key)] = f"{g.queue_max.mean():.0f}"
            N[macro_name("Qmean", cap[s], key)] = f"{g.queue_mean.mean():.1f}"
            N[macro_name("Ms", cap[s], key)] = f"{g.time_ms.mean():.2f}"
            N[macro_name("Moved", cap[s], key)] = f"{g.moved.mean():.1f}"
            for A in data.APPROACHES:
                N[macro_name("Delay", cap[s], key, A)] = f"{g[f'delay_{A}'].mean():.1f}"
        for c in ADAPT:
            g = d.get_group(c).delay.mean()
            for ref in ["Fixed-V", "Fixed-P"]:
                r = d.get_group(ref).delay.mean()
                N[macro_name("Imp", cap[s], c, "vs", ref)] = f"{100 * (r - g) / r:.0f}"
    sd = runs.groupby(["scenario", "controller"]).delay.std()
    N["SdMaxAdaptive"] = f"{sd[sd.index.get_level_values(1).isin(ADAPT)].max():.1f}"
    fx = sd[~sd.index.get_level_values(1).isin(ADAPT)]
    N["SdMaxFixed"] = f"{fx.max():.1f}"
    N["SdMaxFixedWhere"] = f"{fx.idxmax()[1]}, {fx.idxmax()[0]}"
    thr = runs.groupby(["scenario", "controller"]).throughput.mean()
    for s_ in SCEN:
        t_ = thr[s_].drop("Fixed-P") if s_ == "peak" else thr[s_]
        N[macro_name("Thr", cap[s_])] = f"{t_.min():.0f} to {t_.max():.0f}"
    N["ThrPeakFixedP"] = f"{thr['peak']['Fixed-P']:.0f}"
    N["OffpeakRatio"] = f"{stats['offpeak_ratio']:.2f}"
    N["SurgePninetyfive"] = f"{stats['surge_p95']:.2f}"
    N["JumpPninety"] = f"{stats['jump_p90']:.2f}"
    N["NApproachWindows"] = str(stats["n_approach_windows"])
    N["PeakShapeMax"] = f"{max(stats['shape_am']):.2f}"
    N["DoneMaxDiff"] = f"{(val.d1_model - val.d1_vistro).abs().max():.1f}"
    N["WBalance"] = f"{weights['w_balance']:g}"
    N["WChange"] = f"{weights['w_change']:g}"
    sel = sweep[sweep.selected].iloc[0]
    N["TrainDelaySel"] = f"{sel.delay:.1f}"
    N["TrainWorstSel"] = f"{sel.worst_app:.1f}"
    N["TrainDelayNoBal"] = f"{sweep[(sweep.w_balance == 0) & (sweep.w_change == 0)].delay.iloc[0]:.1f}"
    N["TrainWorstNoBal"] = f"{sweep[(sweep.w_balance == 0) & (sweep.w_change == 0)].worst_app.iloc[0]:.1f}"
    N["NStates"] = str(n_states)
    N["NTrainStates"] = str(len(tr))
    for a, o in opt.items():
        N[macro_name("Gap", a)] = sig2(o["gap_mean"])
        N[macro_name("GapMax", a)] = sig2(o["gap_max"])
        N[macro_name("Opt", a)] = f"{o['opt']:.0f}"
        N[macro_name("Ms", a)] = f"{o['time']:.2f}"
        N[macro_name("Effort", a)] = f"{o['effort']:.0f}"
    for a, o in cx.items():
        N[macro_name("Slope", a)] = f"{o['slope']:.2f}"
    bb = sc[(sc.algorithm == "BB")].groupby(["H", "step"]).time.median()
    N["BBmsHOne"] = f"{1000 * bb[(1, 1)]:.0f}"
    N["BBmsHTwo"] = f"{1000 * bb[(2, 1)]:.0f}"
    N["BBsHThree"] = f"{bb[(3, 1)]:.1f}" if (3, 1) in bb else "n/a"
    N["BBCappedHThree"] = "yes" if sc[(sc.algorithm == "BB") & (sc.H == 3) & (sc.step == 1)].capped.any() else "no"
    N["BBNodeCap"] = "1.5 million"
    N["SAoverHC"] = f"{opt['SA']['time'] / opt['HC']['time']:.0f}"
    N["BBoverHC"] = f"{opt['BB']['time'] / opt['HC']['time']:.0f}"
    hcm = sc[(sc.algorithm == "HC")].groupby(["H", "step"]).time.median()
    N["HCmsHThree"] = f"{1000 * hcm[(3, 1)]:.1f}" if (3, 1) in hcm else "n/a"
    for c in CTRLS:
        r = resp[c]
        N[macro_name("React", c)] = "-" if r["react"] is None else str(r["react"])
        N[macro_name("Recover", c)] = "-" if r["recover"] is None else str(r["recover"])
        N[macro_name("SBpre", c)] = f"{r['pre'].g3:.0f}"
        N[macro_name("SBdur", c)] = f"{r['dur'].g3:.0f}"
        N[macro_name("Apre", c)] = f"{r['pre'].g1:.0f}"
        N[macro_name("Adur", c)] = f"{r['dur'].g1:.0f}"
    pk = pd.read_csv(R / "eval_cycles.csv.gz")
    pk = pk[(pk.scenario == "peak") & (pk.controller == "HC") & (pk.cycle > 0)]
    N["PeakSOneHC"] = f"{pk.g1.mean():.0f}"
    allc = pd.read_csv(R / "eval_cycles.csv.gz")
    ad = allc[allc.controller.isin(ADAPT) & (allc.cycle > 0)]
    over = (ad.g2 > data.VISTRO_MAX_GREEN[1]) | (ad.g3 > data.VISTRO_MAX_GREEN[2])
    N["ExceedDocMax"] = f"{100 * over.mean():.1f}"
    N["ExceedDocMaxSurge"] = f"{100 * over[ad.scenario == 'surge'].mean():.1f}"
    N["MaxSideGreen"] = f"{max(ad.g2.max(), ad.g3.max()):.0f}"
    sh = np.array(stats["shape_am"])
    N["PeakHourShare"] = f"{100 * np.convolve(sh, np.ones(4), 'valid').max() / 4:.1f}"
    ft = json.loads((R / "fixed_tuned.json").read_text())["plan"]
    N["FixedTPlan"] = "/".join(str(g) for g in ft)
    N["FixedDPlan"] = "/".join(str(g) for g in json.loads((R / "fixed_tuned.json").read_text())["plan_delay_only"])
    for s_ in SCEN:
        d_ = runs[runs.scenario == s_].groupby("controller").delay.mean()
        N[macro_name("Imp", cap[s_], "BB", "vs", "Fixed-T")] = f"{100 * (d_['Fixed-T'] - d_['BB']) / d_['Fixed-T']:.0f}"
        N[macro_name("Imp", cap[s_], "HC", "vs", "Fixed-T")] = f"{100 * (d_['Fixed-T'] - d_['HC']) / d_['Fixed-T']:.0f}"
    sg = pd.read_csv(R / "eval_cycles.csv.gz")
    sg = sg[sg.scenario == "surge"]
    for c in ["HC", "BB"]:
        g1 = sg[sg.controller == c].groupby("cycle").g1.mean()
        target = resp[c]["pre"].g1 - 2
        N[macro_name("Ramp", c)] = f"{next(k for k in g1.index if g1[k] >= target) * C / 60:.0f}"
    N["PeakSOneHCpct"] = f"{100 * (pk.g1 == X.gmax[0]).mean():.0f}"
    k = ks[ks.kappa == hyper.KAPPA].iloc[0]
    N["HHRule"] = k.rule
    N["HHGap"] = sig2(k.HH_gap)
    N["HHms"] = f"{k.HH_time:.2f}"
    N["OracleGap"] = sig2(k.oracle_gap)
    N["Oraclems"] = f"{k.oracle_time:.2f}"
    N["HHAgree"] = f"{k.agree:.0f}"
    N["Kappa"] = f"{hyper.KAPPA:g}"
    both = pd.concat([tr, pd.read_csv(R / "hh_audit.csv.gz")])
    Jb = both[[f"J_{a}" for a in hyper.ORDER]].to_numpy()
    gaps = pd.DataFrame(100 * (Jb - Jb.min(1, keepdims=True)) / Jb.min(1, keepdims=True), columns=hyper.ORDER)
    rho = {f: pd.Series(both[f].to_numpy()).corr(gaps[a], method="spearman") for f in hyper.FEATURES for a in ["HC"]}
    N["RhoMaxFeature"] = f"{max(abs(v) for v in rho.values()):.2f}"
    N["HHSingle"] = k.single
    N["HHSingleName"] = LABEL[k.single].lower()
    au = pd.read_csv(R / "hh_audit.csv.gz")
    per_eval = np.median(np.concatenate([au[f"t_{a}"] / au.apply(lambda r: hyper.effort(r, a), axis=1)
                                         for a in ["HC", "SA", "BB"]]))
    N["MsPerTenThousand"] = f"{1e4 * per_eval * 1000:.0f}"
    assert compact_rule(tree) == k.rule, "deployed hyper-heuristic differs from the rule learned at the default price"
    N["HHEffort"] = f"{k.HH_effort:.0f}"
    N["NSeeds"] = str(len(meta["seeds"]))
    N["Horizon"] = str(meta["horizon"])
    N["RunMinutes"] = f"{meta['runtime_s'] / 60:.0f}"
    N["NPlansOne"] = str(int(sc[(sc.H == 1) & (sc.step == 1)].space.iloc[0]))
    import subprocess
    import sys
    col = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", str(data.ROOT / "tests")],
                         capture_output=True, text=True, cwd=data.ROOT).stdout
    N["NTests"] = str(sum(1 for ln in col.splitlines() if "::" in ln))
    GEN.mkdir(parents=True, exist_ok=True)
    lines = ["% generated by atsc.report from results/, do not edit"]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in N.items()]
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n")
    return N


def main():
    setup()
    stats = json.loads((R / "data_stats.json").read_text())
    runs, cyc, aud = load()
    val = pd.read_csv(R / "validation.csv")
    sweep = pd.read_csv(R / "weights_sweep.csv")
    weights = json.loads((R / "weights.json").read_text())
    sc = pd.read_csv(R / "scaling.csv")
    tr = pd.read_csv(R / "hh_train.csv")
    b = pd.read_csv(R / "boundary.csv")
    meta = json.loads((R / "meta.json").read_text())
    tree = hyper.simplify(hyper.load_tree(R / "hh_tree.json"))
    assert runs.violations.sum() == 0, "an infeasible plan was applied"

    fig_intersection(cyc)
    fig_demand()
    fig_kpi(runs)
    fig_surge(cyc)
    fig_queue(cyc)
    fig_runtime(sc)
    fig_hh(aud)

    table_provenance(stats)
    table_intersection(val)
    table_weights(sweep)
    table_kpi(runs)
    opt, n = table_effort(aud)
    resp = response(cyc)
    table_response(resp)
    cx = complexity(sc)
    table_complexity(cx, sc)
    table_boundary(b)
    ks = kappa_sweep(tr, aud)
    ks.to_csv(R / "hh_kappa.csv", index=False)
    table_hh(ks)
    write_numbers(stats, runs, val, sweep, weights, opt, n, cx, resp, ks, tr, meta, tree, sc)
    print("report written")


if __name__ == "__main__":
    main()
