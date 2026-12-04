"""writes notebooks/adaptive_signals.ipynb, the run-all driver for the project."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Adaptive traffic signal decisions, intersection 1010 (Ruiz Cortines y Edison)\n"
       "TC2038 situation problem 3, with SEMEX. Run all cells top to bottom: the notebook regenerates every result, "
       "table and figure used in the submission report (`paper/`), the full report (`paper-full/`) and the slides (`slides/`).\n\n"
       "Requirements: `pip install -r requirements.txt` and a LaTeX install for figure text "
       "(the style falls back to plain text if LaTeX is missing). The full run takes several minutes "
       "because branch and bound is evaluated in closed loop."),
    code("import os, sys, json, subprocess\n"
         "from pathlib import Path\n"
         "root = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
         "os.chdir(root)\n"
         "sys.path.insert(0, str(root))\n"
         "import pandas as pd\n"
         "from IPython.display import Image, display, Markdown\n"
         "from atsc import data, experiments, extended, extended_report, report\n"
         "pd.set_option('display.width', 160)"),
    md("## 1. Data: what is available, estimated or assumed\n"
       "Intersection 1010 comes from the SINTRAM/VISTRO report of the Lincoln C150 corridor (tramo 3) and the SEMEX plan CC 1010. "
       "Time-of-day shapes, the off-peak level and the surge size come from the Distrito Tec volume study (18 counts)."),
    code("pd.DataFrame(data.PROVENANCE, columns=['variable', 'value', 'class', 'source'])"),
    code("stats = data.demand_statistics()\n"
         "{k: (round(v, 3) if isinstance(v, float) else v) for k, v in stats.items() if not k.startswith('shape')}"),
    md("## 2. Run every experiment\n"
       "Weights are chosen and hyper-heuristic rules are learned on training scenarios; then all controllers run the "
       "three evaluation scenarios on identical arrivals (10 seeds), followed by the complexity and boundary experiments."),
    code("experiments.main()"),
    md("## 3. Figures, tables and numbers for the paper and slides"),
    code("report.main()"),
    code("for f in ['fig_intersection', 'fig_demand', 'fig_kpi', 'fig_surge', 'fig_queue', 'fig_runtime', 'fig_hh']:\n"
         "    display(Markdown(f'**{f}**'))\n"
         "    display(Image(filename=f'slides/figures/{f}.png', width=800))"),
    md("## 4. Key results"),
    code("runs = pd.read_csv('results/eval_runs.csv')\n"
         "runs.groupby(['scenario', 'controller'])[['delay', 'worst_app', 'queue_mean', 'queue_max', 'queue_resid', 'throughput', 'moved', 'time_ms']].mean().round(2)"),
    code("print('selected weights', json.loads(Path('results/weights.json').read_text()))\n"
         "pd.read_csv('results/weights_sweep.csv').round(2)"),
    code("pd.read_csv('results/validation.csv').round(2)"),
    code("pd.read_csv('results/hh_kappa.csv').round(3)"),
    code("pd.read_csv('results/boundary.csv')"),
    md("## 5. Extended experiments (full report)\n"
       "A design-hour stress test (VISTRO's analysis volumes held for one hour) and a one-at-a-time sensitivity study "
       "of hill climbing: forecast, horizon, maximum-green envelope, detector noise and the balance weight."),
    code("extended.main()\n"
         "extended_report.main()\n"
         "display(Image(filename='slides/figures/fig_tradeoff.png', width=800))"),
    code("pd.read_csv('results/extended/design_runs.csv').groupby('variant')[['delay', 'worst_app', 'queue_max', 'moved']].mean().round(1)"),
    code("sens = pd.read_csv('results/extended/sensitivity.csv')\n"
         "sens.pivot_table(index='variant', columns='scenario', values=['delay', 'worst_app']).round(1)"),
    md("## 6. Tests and live demo"),
    code("print(subprocess.run([sys.executable, '-m', 'pytest', '-q', '--color=no', 'tests'], capture_output=True, text=True).stdout[-400:])"),
    code("print(subprocess.run([sys.executable, 'demo.py', '--scenario', 'surge', '--controller', 'HC'], capture_output=True, text=True).stdout)\n"
         "display(Image(filename='results/demo.png', width=800))"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, Path(__file__).with_name("adaptive_signals.ipynb"))
