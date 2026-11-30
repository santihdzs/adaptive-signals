# Adaptive traffic signal decisions at intersection 1010 (TC2038, Situation Problem 3)

Python prototype, paper and slides for TC2038 Situation Problem 3 (with SEMEX). The intersection is SINTRAM 1010,
Eco. Av. Ruiz Cortines y Av. T. A. Edison (Monterrey), taken from the SINTRAM/VISTRO report of the Lincoln C150
corridor and the SEMEX plan CC 1010. Demand profiles come from the Distrito Tec volume study.

## run

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m atsc.experiments   # every experiment -> results/  (about 40 min on 8 cores)
.venv/bin/python -m atsc.report        # figures, tables, numbers -> paper/, slides/
.venv/bin/python -m pytest -q tests    # feasibility checker, simulator, algorithms
.venv/bin/python demo.py               # live demo, a few seconds
cd paper && latexmk -pdf main.tex
cd slides && latexmk -pdf main.tex
```

`notebooks/adaptive_signals.ipynb` does the same top to bottom (Run All). Seeds are fixed and the
hyper-heuristic prices computation in objective evaluations, not seconds, so a rerun reproduces every traffic
result and every learned rule exactly; only the reported milliseconds vary with the machine and its load.

## layout

| path | content |
|---|---|
| `atsc/data.py` | documented inputs (VISTRO, CC 1010), Distrito Tec reader, provenance of every variable |
| `atsc/model.py` | intersection, shared feasibility checker, fluid queue model |
| `atsc/scenarios.py` | normal, peak and surge scenarios; separate training scenarios |
| `atsc/objective.py` | objective J over a rolling horizon |
| `atsc/algorithms.py` | greedy, hill climbing, simulated annealing, branch and bound |
| `atsc/hyper.py` | selection hyper-heuristic: features, oracle labels, decision-tree rules |
| `atsc/simulate.py` | closed-loop cycle-by-cycle simulator and controllers |
| `atsc/experiments.py` | all experiments, writes `results/` |
| `atsc/report.py`, `atsc/plotting.py` | figures (loom style), LaTeX tables, `paper/generated/numbers.tex` |
| `data/distrito_tec/` | the 18 Distrito Tec count workbooks |
| `paper/`, `slides/` | manuscript and deck; both read the generated figures, tables and numbers |

`ATSC_QUICK=1` shrinks the experiment run for development only; reported results use the full settings.
