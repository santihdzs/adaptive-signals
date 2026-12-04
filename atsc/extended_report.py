"""figures, tables and numbers of the extended experiments. reads results/ and results/extended/, writes
paper-full/figures, paper-full/tables and paper/generated/extended.tex (the submission report and the
slides use a few of its numbers and the trade-off figure)."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data, hyper
from .plotting import CTRL, EDGE, GRID, INK, LABEL, SLIDE_FIG, PAPER_FIG, legend_below, line, setup
from .report import C, SCEN, SCEN_LABEL, X, macro_name, time_axis

R = data.ROOT / "results"
E = R / "extended"
FULL = data.ROOT / "paper-full"
FIG = FULL / "figures"
TAB = FULL / "tables"
GEN = data.ROOT / "paper" / "generated"
DESIGN = ["Fixed-P", "Fixed-V", "Fixed-T", "Fixed-D", "Greedy", "HC", "SA", "BB"]
KEY = {"base": "Base", "alpha=0.25": "AlphaLow", "alpha=0.75": "AlphaHigh", "alpha=1": "AlphaOne", "perfect": "Perfect",
       "H=1": "HOne", "H=3": "HThree", "gmax=1.25x": "EnvLow", "gmax=2x": "EnvHigh", "sigma=0.1": "NoiseLow",
       "sigma=0.25": "NoiseHigh", "wB=0": "WbZero", "wB=0.25": "WbQuarter", "wB=1": "WbOne", "wB=2": "WbTwo"}
VLABEL = {"base": r"evaluated ($\alpha=0.5$, $H=2$, $1.5\times$, $w_B=0.5$)", "alpha=0.25": r"smoothing $\alpha=0.25$",
          "alpha=0.75": r"smoothing $\alpha=0.75$", "alpha=1": r"last count only ($\alpha=1$)", "perfect": "perfect forecast",
          "H=1": "horizon $H=1$", "H=3": "horizon $H=3$", "gmax=1.25x": r"max green $1.25\times$ SEMEX",
          "gmax=2x": r"max green $2\times$ SEMEX", "sigma=0.1": r"detector error $\sigma=0.1$",
          "sigma=0.25": r"detector error $\sigma=0.25$", "wB=0": "$w_B=0$", "wB=0.25": "$w_B=0.25$", "wB=1": "$w_B=1$",
          "wB=2": "$w_B=2$"}
WB_ORDER = ["wB=0", "wB=0.25", "base", "wB=1", "wB=2"]
WB_VALUE = {"wB=0": 0, "wB=0.25": 0.25, "base": 0.5, "wB=1": 1, "wB=2": 2}
# scenario markers for figures where only hill climbing appears; loom colours not used by any controller
SCEN_STYLE = {"normal": ("o", "#bebada"), "peak": ("s", "#fccde5"), "surge": ("^", "#d9d9d9")}


def save(fig, name, submission=False):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    if submission:
        fig.savefig(PAPER_FIG / f"{name}.pdf")
        fig.savefig(SLIDE_FIG / f"{name}.png", dpi=300)
    plt.close(fig)


def write_table(name, header, rows, colspec, size="footnotesize"):
    lines = [rf"\begin{{{size}}}", rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(r"\midrule" if r == "MID" else " & ".join(str(v) for v in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\end{{{size}}}"]
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")


def load():
    sens = pd.read_csv(E / "sensitivity.csv")
    drun = pd.read_csv(E / "design_runs.csv")
    dcyc = pd.read_csv(E / "design_cycles.csv")
    meta = json.loads((E / "design_meta.json").read_text())
    runs = pd.read_csv(R / "eval_runs.csv")
    aud = pd.read_csv(R / "hh_audit.csv.gz")
    for df in (sens, drun):
        assert df.violations.sum() == 0, "an infeasible plan was applied"
    return sens, drun, dcyc, meta, runs, aud


def means(sens):
    return sens.groupby(["variant", "scenario"])[["delay", "worst_app", "moved", "time_ms"]].mean()


# figures

def fig_tradeoff(sens, runs):
    """the balance weight traces a front between mean and worst-approach delay; one fixed rule is one point"""
    m = means(sens)
    fig, axes = plt.subplots(1, 3, figsize=(6.27, 2.35))
    others = ["Fixed-V", "Fixed-T", "Fixed-D", "Greedy", "SA", "BB"]
    for ax, s in zip(axes, SCEN):
        pts = np.array([[m.loc[(v, s), "delay"], m.loc[(v, s), "worst_app"]] for v in WB_ORDER])
        ax.plot(pts[:, 0], pts[:, 1], color=CTRL["HC"]["color"], lw=1.4, marker=CTRL["HC"]["marker"], ms=4,
                mec=INK, mew=0.5, path_effects=EDGE, label=LABEL["HC"] + r", $w_B$ varied", zorder=3)
        for v, (xx, yy) in zip(WB_ORDER, pts):
            if v == "wB=0.25":
                continue
            off = (-9, 3) if v == "wB=0" else (4, 2)
            ax.annotate(f"{WB_VALUE[v]:g}", (xx, yy), textcoords="offset points", xytext=off, fontsize=6, color=INK)
        ymax = 95
        g = runs[runs.scenario == s].groupby("controller")[["delay", "worst_app"]].mean()
        for c in others:
            xx, yy = g.loc[c, "delay"], g.loc[c, "worst_app"]
            st = CTRL[c]
            clipped = yy > ymax
            ax.plot(xx, min(yy, ymax - 2), ls="none", marker="^" if clipped else st["marker"], ms=5,
                    color=st["color"], mec=INK, mew=0.5, label=LABEL[c], zorder=4)
            if clipped:
                ax.annotate(f"{yy:.0f}", (xx, ymax - 2), textcoords="offset points", xytext=(4, -3), fontsize=6, color=INK)
        ax.set_title(SCEN_LABEL[s])
        ax.set_xlabel("mean delay [s/veh]")
        ax.set_ylim(40, ymax)
    axes[0].set_ylabel("worst-approach delay [s/veh]")
    h, lab = axes[0].get_legend_handles_labels()
    legend_below(fig, h, lab, 4)
    fig.tight_layout()
    save(fig, "fig_tradeoff", submission=True)


def fig_sensitivity(sens):
    m = means(sens)
    vs = [v for v in KEY if not v.startswith("wB") and v != "base"]
    fig, axes = plt.subplots(1, 2, figsize=(6.27, 2.9), sharey=True)
    y = np.arange(len(vs))[::-1]
    for ax, col, lab in zip(axes, ["delay", "worst_app"], ["mean delay, change [\\%]", "worst-approach delay, change [\\%]"]):
        ax.axvline(0, color=INK, lw=0.6, zorder=0)
        for s in SCEN:
            base = m.loc[("base", s), col]
            ch = [100 * (m.loc[(v, s), col] / base - 1) for v in vs]
            mk, colr = SCEN_STYLE[s]
            ax.plot(ch, y, ls="none", marker=mk, ms=4.5, color=colr, mec=INK, mew=0.6, label=SCEN_LABEL[s], zorder=3)
        ax.set_xlabel(lab)
        ax.grid(axis="y", color=GRID, lw=0.3, alpha=0.5)
    axes[0].set_ylim(-0.6, len(vs) - 0.4)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([VLABEL[v] for v in vs], fontsize=7)
    h, lab = axes[0].get_legend_handles_labels()
    legend_below(fig, h, lab, 3)
    fig.tight_layout()
    save(fig, "fig_sensitivity")


def fig_design(dcyc, meta):
    k = meta["hour_start_interval"]
    t0, t1 = 15 * k, 15 * (k + 4)
    fig, axes = plt.subplots(2, 1, figsize=(6.27, 3.1), sharex=True)
    for c in DESIGN:
        d = dcyc[dcyc.variant == c].groupby("cycle")
        tq = (d.queue.mean().index + 0.5) * C / 60
        line(axes[0], tq, d.queue.mean().values, c)
        if c in ("Greedy", "HC", "BB"):
            line(axes[1], tq, d.g1.mean().values, c)
    for ax in axes:
        ax.axvspan(t0, t1, color=GRID, alpha=0.25, lw=0)
    axes[0].set_yscale("log")
    axes[0].set_ylim(10, 2500)
    axes[0].set_ylabel("vehicles queued", fontsize=8)
    axes[1].axhline(X.gmax[0], color=INK, lw=0.6, ls=":", zorder=0)
    axes[1].set_ylabel("S1 green [s]", fontsize=8)
    axes[0].text((t0 + t1) / 2, axes[0].get_ylim()[1], r"$V/\mathrm{PHF}$ held for one hour", ha="center", va="bottom", fontsize=7)
    time_axis(axes[-1])
    h, lab = axes[0].get_legend_handles_labels()
    legend_below(fig, h, lab, 4)
    fig.tight_layout()
    save(fig, "fig_design")


def fig_gaps(aud):
    J = aud[[f"J_{a}" for a in hyper.ORDER]].to_numpy()
    best = J.min(1, keepdims=True)
    gap = 100 * (J - best) / best
    fig, ax = plt.subplots(figsize=(6.27, 2.1))
    xs = np.logspace(-4, 1.3, 400)
    for k, a in enumerate(hyper.ORDER[:3]):
        g = np.sort(gap[:, k])
        st = CTRL[a]
        ax.plot(xs, [(g <= v).mean() for v in xs], color=st["color"], ls=st["ls"], lw=1.6, path_effects=EDGE, label=LABEL[a])
    ax.set_xscale("log")
    ax.set_xlabel("optimality gap against branch and bound [\\% of $J$]")
    ax.set_ylabel("share of decisions")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(1e-4, 20)
    h, lab = ax.get_legend_handles_labels()
    legend_below(fig, h, lab, 3)
    fig.tight_layout()
    save(fig, "fig_gaps")


# tables

def table_design(drun):
    g = drun.groupby("variant").mean(numeric_only=True)
    short = {"BB": "B\\&B", "Greedy": "Greedy (prop.)"}
    rows = []
    for c in DESIGN:
        r = g.loc[c]
        rows.append([short.get(c, c), f"{r.delay:.1f}", f"{r.worst_app:.1f}", f"{r.delay_EB:.1f}", f"{r.delay_WB:.1f}",
                     f"{r.delay_NB:.1f}", f"{r.delay_SB:.1f}", f"{r.queue_max:.0f}", f"{r.queue_resid:.1f}",
                     f"{r.moved:.1f}", f"{100 * r.s1_at_max:.0f}"])
    write_table("design", ["Controller", "$d$", "$d_w$", "EB", "WB", "NB", "SB", "$Q_{\\max}$", "Ovf.", "$\\Delta g$",
                           "S1 at max [\\%]"], rows, "lrrrrrrrrrr")


def table_sensitivity(sens):
    m = means(sens)
    groups = [["base"], ["alpha=0.25", "alpha=0.75", "alpha=1", "perfect"], ["H=1", "H=3"], ["gmax=1.25x", "gmax=2x"],
              ["sigma=0.1", "sigma=0.25"], ["wB=0", "wB=0.25", "wB=1", "wB=2"]]
    rows = []
    for gi, grp in enumerate(groups):
        if gi:
            rows.append("MID")
        for v in grp:
            row = [VLABEL[v]]
            row += [f"{m.loc[(v, s), 'delay']:.1f}" for s in SCEN]
            row += [f"{m.loc[(v, s), 'worst_app']:.1f}" for s in SCEN]
            row += [f"{np.mean([m.loc[(v, s), 'moved'] for s in SCEN]):.1f}",
                    f"{np.mean([m.loc[(v, s), 'time_ms'] for s in SCEN]):.2f}"]
            rows.append(row)
    head = ["Hill climbing variant", r"\multicolumn{3}{c}{Mean delay $d$}", r"\multicolumn{3}{c}{Worst approach $d_w$}",
            r"$\Delta g$", "ms"]
    lines = [r"\begin{scriptsize}", r"\begin{tabular}{lrrrrrrrr}", r"\toprule", " & ".join(head) + r" \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             " & ".join(["", "Normal", "Peak", "Surge", "Normal", "Peak", "Surge", "", ""]) + r" \\", r"\midrule"]
    lines += [r"\midrule" if r == "MID" else " & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{scriptsize}"]
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "sensitivity.tex").write_text("\n".join(lines) + "\n")


def table_approach(runs):
    """mean delay per approach: where the gains and the losses fall"""
    ctrls = ["Fixed-P", "Fixed-V", "Fixed-T", "Fixed-D", "Greedy", "HC", "SA", "BB", "HH"]
    short = {"BB": "B\\&B", "Greedy": "Greedy (prop.)"}
    g = runs.groupby(["scenario", "controller"]).mean(numeric_only=True)
    rows = []
    for c in ctrls:
        row = [short.get(c, c)]
        for s in SCEN:
            row += [f"{g.loc[(s, c), f'delay_{A}']:.1f}" for A in data.APPROACHES]
        rows.append(row)
    head = ["", r"\multicolumn{4}{c}{Normal}", r"\multicolumn{4}{c}{Peak hour}", r"\multicolumn{4}{c}{Surge}"]
    lines = [r"\begin{scriptsize}", r"\begin{tabular}{l" + "rrrr" * 3 + "}", r"\toprule", " & ".join(head) + r" \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}",
             " & ".join(["Controller"] + list(data.APPROACHES) * 3) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{scriptsize}"]
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "approach.tex").write_text("\n".join(lines) + "\n")


# numbers

def write_numbers(sens, drun, dcyc, meta, aud):
    N = {}
    m = means(sens)
    cap = {"normal": "Normal", "peak": "Peak", "surge": "Surge"}
    chg = {}
    for v, key in KEY.items():
        for s in SCEN:
            d, w = m.loc[(v, s), "delay"], m.loc[(v, s), "worst_app"]
            N[f"Sens{key}Delay{cap[s]}"] = f"{d:.1f}"
            N[f"Sens{key}Worst{cap[s]}"] = f"{w:.1f}"
            chg[(v, s)] = 100 * (d / m.loc[("base", s), "delay"] - 1)
            chg[(v, s, "w")] = 100 * (w / m.loc[("base", s), "worst_app"] - 1)
            N[f"Sens{key}Chg{cap[s]}"] = f"{chg[(v, s)]:+.1f}"
            N[f"Sens{key}WorstChg{cap[s]}"] = f"{chg[(v, s, 'w')]:+.1f}"
        N[f"Sens{key}Moved"] = f"{np.mean([m.loc[(v, s), 'moved'] for s in SCEN]):.1f}"

    def rng(vs, fn=lambda x: x, w=False):
        vals = [fn(chg[(v, s, "w") if w else (v, s)]) for v in vs for s in SCEN]
        return min(vals), max(vals)
    N["PerfectGainMax"] = f"{-rng(['perfect'])[0]:.1f}"
    N["AlphaMaxAbs"] = f"{rng(['alpha=0.25', 'alpha=0.75', 'alpha=1'], abs)[1]:.1f}"
    N["NoiseMaxAbs"] = f"{rng(['sigma=0.1', 'sigma=0.25'], abs)[1]:.1f}"
    N["EnvLowCostMin"], N["EnvLowCostMax"] = (f"{v:.0f}" for v in rng(["gmax=1.25x"]))
    N["EnvHighMaxAbs"] = f"{rng(['gmax=2x'], abs)[1]:.1f}"
    N["HOneCostMin"], N["HOneCostMax"] = (f"{v:.0f}" for v in rng(["H=1"]))
    N["HThreeCostMin"], N["HThreeCostMax"] = (f"{v:.0f}" for v in rng(["H=3"]))
    N["HThreeWorstMin"], N["HThreeWorstMax"] = (f"{-v:.0f}" for v in rng(["H=3"], w=True)[::-1])
    N["SOneMaxEnvLow"] = f"{100 * sens[sens.variant == 'gmax=1.25x'].s1_at_max.mean():.0f}"
    N["SensMaxSd"] = f"{sens.groupby(['variant', 'scenario']).delay.std().max():.1f}"

    g = drun.groupby("variant").mean(numeric_only=True)
    for c in DESIGN:
        key = c.replace("-", "")
        r = g.loc[c]
        N[f"Design{key}Delay"] = f"{r.delay:.1f}"
        N[f"Design{key}Worst"] = f"{r.worst_app:.1f}"
        N[f"Design{key}Qmax"] = f"{r.queue_max:.0f}"
        N[f"Design{key}SOneMax"] = f"{100 * r.s1_at_max:.0f}"
    N["DesignBBvsFixedV"] = f"{100 * (1 - g.loc['BB'].delay / g.loc['Fixed-V'].delay):.0f}"
    N["DesignGreedyvsBB"] = f"{100 * (1 - g.loc['Greedy'].delay / g.loc['BB'].delay):.0f}"
    k = meta["hour_start_interval"]
    start = 7 * 60 + 15 * k
    N["DesignHour"] = f"{start // 60:02d}:{start % 60:02d} to {(start + 60) // 60:02d}:{(start + 60) % 60:02d}"
    N["DesignSeeds"] = str(drun.seed.nunique())
    # mean greens in the hour before and during the design hour
    c0, c1 = 15 * k * 60 // C, 15 * (k + 4) * 60 // C
    for c in ("Greedy", "HC", "BB"):
        x = dcyc[dcyc.variant == c]
        before = x[(x.cycle >= c0 - (c1 - c0) // 2) & (x.cycle < c0)]
        during = x[(x.cycle >= c0) & (x.cycle < c1)]
        for g, lab in (("g1", "GOne"), ("g3", "GThree")):
            N[f"Design{c}{lab}Before"] = f"{before[g].mean():.0f}"
            N[f"Design{c}{lab}During"] = f"{during[g].mean():.0f}"
    N["DesignEBNeed"] = f"{data.VISTRO_ANALYSIS_VOLUME['EB'] / X.sat[0] / 3600 * C:.0f}"

    J = aud[[f"J_{a}" for a in hyper.ORDER]].to_numpy()
    gap = 100 * (J - J.min(1, keepdims=True)) / J.min(1, keepdims=True)
    for k_, a in enumerate(hyper.ORDER[:3]):
        N[f"GapBelowTenth{a}"] = f"{100 * (gap[:, k_] < 0.1).mean():.0f}"
        N[f"GapBelowOne{a}"] = f"{100 * (gap[:, k_] < 1.0).mean():.0f}"
    GEN.mkdir(parents=True, exist_ok=True)
    lines = ["% generated by atsc.extended_report from results/extended/, do not edit"]
    lines += [rf"\newcommand{{\{macro_name(k_)}}}{{{v}}}" for k_, v in N.items()]
    (GEN / "extended.tex").write_text("\n".join(lines) + "\n")
    return N


def main():
    setup()
    sens, drun, dcyc, meta, runs, aud = load()
    fig_tradeoff(sens, runs)
    fig_sensitivity(sens)
    fig_design(dcyc, meta)
    fig_gaps(aud)
    table_design(drun)
    table_sensitivity(sens)
    table_approach(runs)
    write_numbers(sens, drun, dcyc, meta, aud)
    print("extended report written")


if __name__ == "__main__":
    main()
