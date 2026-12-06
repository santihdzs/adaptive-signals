# Usage

Adaptive green-split control for SINTRAM intersection 1010 (Ruiz Cortines y Edison, Monterrey), built from SEMEX's VISTRO report, plan CC 1010 and the Distrito Tec counts.

## Setup

Python 3.12. LaTeX is optional; without it the figures fall back to plain text labels.

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

| Command | What it does |
|---|---|
| `.venv/bin/python demo.py` | live demo: one controller under the southbound surge, a few seconds |
| `.venv/bin/python -m pytest -q tests` | unit tests |
| `.venv/bin/python -m atsc.experiments` | every core experiment into `results/` (about 35 min on 8 cores) |
| `.venv/bin/python -m atsc.report` | figures, tables and numbers for `paper/` and `slides/` |
| `.venv/bin/python -m atsc.extended` | design-hour stress test and sensitivity study into `results/extended/` (a few minutes) |
| `.venv/bin/python -m atsc.extended --report` | their figures, tables and numbers |
| `cd proofs && lean Bound.lean` | machine-checks the branch-and-bound bound (Lean 4, core library only; install with `brew install elan-init`) |

`notebooks/adaptive_signals.ipynb` runs all of the above top to bottom. Options for the demo: `--scenario normal|peak|surge` and `--controller Greedy|HC|SA|BB|HH`.

Seeds are fixed, so a rerun reproduces every traffic result; only the reported milliseconds depend on the machine.

## Build the documents

```
cd paper && latexmk -pdf main.tex
cd paper-full && latexmk -pdf main.tex
cd slides && latexmk -pdf main.tex
```

Every computed number in the documents is a macro from `paper/generated/`, written by the report scripts. `paper-full` builds its bibliography from `../paper/references.bib` (run `bibtex main` there if latexmk picks up the wrong `.bbl`) and reads the shared figures and tables from `paper/`.

## Layout

| Path | Content |
|---|---|
| `atsc/data.py` | documented inputs, Distrito Tec reader, provenance of every variable |
| `atsc/model.py` | intersection, shared feasibility checker, fluid queue model |
| `atsc/objective.py` | objective function over a rolling horizon |
| `atsc/algorithms.py` | greedy, hill climbing, simulated annealing, branch and bound |
| `atsc/hyper.py` | selection hyper-heuristic |
| `atsc/scenarios.py`, `atsc/simulate.py` | demand scenarios and the closed-loop simulator |
| `atsc/experiments.py`, `atsc/extended.py` | experiments |
| `atsc/report.py`, `atsc/extended_report.py`, `atsc/plotting.py` | figures, tables and numbers |
| `data/distrito_tec/` | the 18 Distrito Tec count workbooks |
| `proofs/Bound.lean` | Lean proof of the queue comparison lemma and the branch-and-bound bound |
| `paper/` | submission report |
| `paper-full/` | full report |
| `slides/` | presentation |
