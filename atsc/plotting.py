"""the one place figure style lives: loom.mplstyle plus fixed colours and markers per controller."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from . import data  # noqa: E402

STYLE = data.ROOT / "notebooks" / "loom.mplstyle"
PAPER_FIG = data.ROOT / "paper" / "figures"
SLIDE_FIG = data.ROOT / "slides" / "figures"

INK = "#323034"
GRID = "#b1afb5"
# loom prop_cycle colours, fixed per controller in every figure
CTRL = {
    "Fixed-P": {"color": "#bebada", "marker": "s", "ls": "-"},
    "Fixed-V": {"color": "#d9d9d9", "marker": "x", "ls": "--"},
    "Fixed-T": {"color": "#8dd3c7", "marker": "P", "ls": (0, (5, 1))},
    "Fixed-D": {"color": "#ffed6f", "marker": "p", "ls": (0, (1, 1))},
    "Greedy": {"color": "#fdb462", "marker": "o", "ls": "-"},
    "HC": {"color": "#80b1d3", "marker": "^", "ls": "-"},
    "SA": {"color": "#fb8072", "marker": "v", "ls": ":"},
    "BB": {"color": "#b3de69", "marker": "D", "ls": "-."},
    "HH": {"color": "#bc80bd", "marker": "*", "ls": "-"},
}
LABEL = {"Fixed-P": "Fixed (SEMEX programmed)", "Fixed-V": "Fixed (VISTRO effective)", "Fixed-T": "Fixed (tuned on training)", "Fixed-D": "Fixed (tuned for delay only)", "Greedy": "Greedy (proportional)",
         "HC": "Hill climbing", "SA": "Simulated annealing", "BB": "Branch and bound", "HH": "Hyper-heuristic"}
# approaches and stages use the remaining loom colours
APP = {"EB": "#8dd3c7", "WB": "#bebada", "NB": "#fdb462", "SB": "#fccde5"}
APP_MARK = {"EB": "o", "WB": "s", "NB": "^", "SB": "D"}
STAGE = ["#8dd3c7", "#ffed6f", "#fccde5"]
# pastel loom colours sit below 3:1 contrast on white; a faint ink edge keeps thin lines legible
EDGE = [pe.Stroke(linewidth=2.6, foreground=INK, alpha=0.35), pe.Normal()]


def setup():
    plt.style.use(str(STYLE))
    try:
        f = plt.figure()
        f.text(0.5, 0.5, r"$x$")
        f.canvas.draw()
    except Exception:
        plt.rcParams["text.usetex"] = False
    finally:
        plt.close("all")
    plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}\usepackage{amssymb}"
    PAPER_FIG.mkdir(parents=True, exist_ok=True)
    SLIDE_FIG.mkdir(parents=True, exist_ok=True)


# coinciding controllers are drawn as nested layers: wide ones underneath, thin ones on top
LAYER = {"HH": (3.0, 1), "BB": (2.3, 2), "HC": (1.6, 3), "SA": (1.3, 4), "Fixed-V": (1.4, 5), "Fixed-P": (1.4, 5), "Fixed-T": (1.4, 5), "Fixed-D": (1.4, 5),
         "Greedy": (1.3, 6)}


def line(ax, x, y, ctrl, **kw):
    st = CTRL[ctrl]
    lw, z = LAYER[ctrl]
    kw.setdefault("lw", lw)
    kw.setdefault("zorder", z)
    return ax.plot(x, y, color=st["color"], ls=st["ls"], label=LABEL[ctrl], path_effects=EDGE, **kw)


def save(fig, name):
    fig.savefig(PAPER_FIG / f"{name}.pdf")
    fig.savefig(SLIDE_FIG / f"{name}.png", dpi=300)
    plt.close(fig)


def legend_below(fig, handles, labels, ncol, y=-0.02):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False)
