"""documented inputs for intersection 1010 and the distrito tec volume study.

every number here is either read from a source document or marked as an assumption
in PROVENANCE, which is also what the paper's data table is generated from.
"""
import datetime as dt
import re
from pathlib import Path

import numpy as np
import openpyxl

ROOT = Path(__file__).resolve().parent.parent
DISTRITO_TEC_DIR = ROOT / "data" / "distrito_tec"

VISTRO = "VISTRO"
CC1010 = "CC 1010"
DTEC = "Distrito Tec"

# lane groups of intersection 1010 (Eco. Av. Ruiz Cortines y Av. T. A. Edison).
# sat flow = sum of the vistro lane-group saturation flows of the approach [veh/h].
# hourly volume = vistro "total hourly volume" summed over the movements of the group [veh/h].
LANE_GROUPS = [
    # name, approach, stage, sat flow, hourly volume, lanes
    ("EB", "EB", 0, 3478 + 1750, 2488 + 245, 3),
    ("WB", "WB", 0, 3478 + 1656, 555 + 145, 3),
    ("NB", "NB", 1, 1774 + 1854 + 1671, 180 + 210 + 95, 3),
    ("SB-L", "SB", 2, 1774, 136, 1),
    ("SB-TR", "SB", 2, 1724, 125 + 98, 1),
]
APPROACHES = ["EB", "WB", "NB", "SB"]
STAGE_NAMES = ["Ruiz Cortines (EB+WB)", "Edison NB", "Edison SB"]
STAGE_SHORT = ["S1 arterial", "S2 NB", "S3 SB"]

CYCLE = 150                      # vistro cycle length, shared by 1008-1010 (coordinated pattern)
SEMEX_SPLITS = (70, 40, 40)      # cc 1010 fase 1/2/3 and vistro "dividir"
AMBER = (3, 3, 3)                # vistro phases 1, 3, 4
ALL_RED = (1, 1, 0)
LOST = (2 + 2, 2 + 2, 2 + 1)     # l1 + l2 per stage (vistro)
VISTRO_MIN_GREEN = (10, 10, 4)   # phases 1, 3, 4
WALK = (5, 5, 5)
PED_CLEAR = (11, 10, 11)         # stage 1 takes the larger of phases 1 (10) and 2 (11)
MAX_GREEN_FACTOR = 1.5           # assumption, see PROVENANCE

# vistro hcm 2010 results for the documented plan, used only as a sanity check
VISTRO_EFFECTIVE_GREEN = (81, 21, 37)
VISTRO_MAX_GREEN = (66, 36, 37)  # phases 1, 3, 4: equal to split minus clearance in the coordinated pattern
# vistro "total analysis volume" (hourly / per-movement PHF), summed per lane group
VISTRO_ANALYSIS_VOLUME = {"EB": 2927 + 266, "WB": 653 + 158, "NB": 225 + 263 + 127, "SB-L": 181, "SB-TR": 156 + 131}
VISTRO_PHF = {"EB": 0.85, "WB": 0.85, "NB": 0.80, "SB": 0.80}
VISTRO_D1 = {"EB": 34.73, "WB": 18.50, "NB": 62.31, "SB-L": 47.40, "SB-TR": 51.06}
VISTRO_INTERSECTION_DELAY = 81.39
VISTRO_INTERSECTION_VC = 1.002

STORAGE_M_PER_VEH = 382.65 / 50.22   # vistro EB 50th pct queue, metres per vehicle
QUEUE_DETECTOR_M = 130               # cc 1010, queue detector Lq e5

SURGE_FACTOR = 2.0
SURGE_APPROACH = "SB"
SURGE_START_MIN, SURGE_LEN_MIN = 60, 45
SMOOTHING_ALPHA = 0.5

# (variable, value, class, source/justification). class is one of
# "direct" (read from a document), "estimated" (computed from documented data), "assumption".
PROVENANCE = [
    ("Stages and stage order", "3 stages: Ruiz Cortines, Edison NB, Edison SB", "direct", f"{CC1010}; {VISTRO} ring sequence 1-3-4"),
    ("Cycle length $C$", "150 s", "direct", VISTRO),
    ("SEMEX splits", "70 / 40 / 40 s", "direct", f"{CC1010}; {VISTRO}"),
    ("Amber, all-red", "3+1, 3+1, 3+0 s", "direct", VISTRO),
    ("Lost time $l_1+l_2$", "4, 4, 3 s", "direct", VISTRO),
    ("Hourly volumes per movement", "EB 2733, WB 700, NB 485, SB 359 veh/h", "direct", f"{VISTRO}, AM peak model"),
    ("Saturation flows", "5228, 5134, 5299, 1774, 1724 veh/h", "direct", f"{VISTRO}, HCM 2010 adjusted"),
    ("Peak-hour factors", "0.75--0.92", "direct", VISTRO),
    ("Minimum green", "16, 15, 16 s", "estimated", "max(VISTRO min green, walk + pedestrian clearance)"),
    ("Documented max green", "66, 36, 37 s", "direct", f"{VISTRO}: equals split minus clearance; actuated EB already runs 81 s"),
    ("Adaptive max green", "99, 54, 55 s", "assumption", "1.5 $\\times$ the SEMEX programmed green, the envelope for split adaptation"),
    ("Time-of-day shape", "15-min profile, 07:00--10:00", "estimated", f"{DTEC}: mean of the 6 AM (peak) or midday (normal) counts"),
    ("Off-peak demand level", "", "estimated", f"{DTEC}: mean ratio lowest hour / peak hour, 18 counts"),
    ("Surge factor and duration", "2.0 $\\times$ on Edison SB for 45 min", "estimated", f"factor from {DTEC}: 95th pct of approach peak-15-min / mean; duration assumed"),
    ("Arrival process", "Poisson, 1 s steps", "assumption", "standard for isolated arrivals; no platoon data available"),
    ("Queue / delay measurement", "point queue, delay = queue integral", "assumption", "store-and-forward model; no occupancy or delay measurements supplied"),
    ("Detector information", "per-cycle counts and queues", "assumption", f"{CC1010} shows Adp and Lq detectors on every approach"),
    ("Occupancy, pedestrians, buses", "not modelled", "assumption", "not in the data; counts alone do not give occupancy"),
]


def stage_greens(splits=SEMEX_SPLITS):
    return tuple(s - a - r for s, a, r in zip(splits, AMBER, ALL_RED))


def min_green():
    return tuple(max(m, w + p) for m, w, p in zip(VISTRO_MIN_GREEN, WALK, PED_CLEAR))


def max_green():
    return tuple(int(MAX_GREEN_FACTOR * g) for g in stage_greens())


def _times_rows(ws):
    for r in ws.iter_rows(values_only=True):
        if r and isinstance(r[0], dt.time) and isinstance(r[1], dt.time):
            yield r


def _total_series(ws):
    out = []
    for r in _times_rows(ws):
        nums = [x for x in r[2:] if isinstance(x, (int, float))]
        out.append(nums[0] if nums else 0)
    return np.array(out[:12], float)


def _movement_series(ws):
    tcol, out = None, []
    for r in ws.iter_rows(values_only=True):
        if r and tcol is None and "TOTAL" in r:
            tcol = list(r).index("TOTAL")
        if r and isinstance(r[0], dt.time) and isinstance(r[1], dt.time):
            v = r[tcol] if tcol is not None and tcol < len(r) else None
            out.append(v if isinstance(v, (int, float)) else 0)
    return np.array(out[:12], float)


def _approach_groups(ws):
    groups, on = [], False
    for r in ws.iter_rows(values_only=True):
        vals = [x for x in (r or ()) if x is not None]
        if any(str(x).strip() == "ENTRAN" for x in vals):
            on = True
            continue
        if on:
            if any(str(x).startswith("SALEN") for x in vals):
                break
            if vals:
                groups.append([int(s) for s in re.findall(r"\d+", str(vals[0]))])
    return groups


def load_distrito_tec():
    """returns {(site, period): dict(total=12 x 15-min totals, approaches=[12-vectors])}"""
    out = {}
    for f in sorted(DISTRITO_TEC_DIR.glob("int0*_*.xlsx")):
        site, period = f.stem.split("_")
        wb = openpyxl.load_workbook(f, data_only=True)
        movs = {int(n): _movement_series(wb[n]) for n in wb.sheetnames if n.strip().isdigit()}
        apps = []
        for g in _approach_groups(wb["Vol. Dir."]):
            parts = [movs[m] for m in g if m in movs]
            if parts:
                apps.append(np.sum(parts, axis=0))
        out[(site, period)] = {"total": _total_series(wb["Hora Máx."]), "approaches": apps}
    return out


def peak_normalised(v):
    """15-min series divided by the mean 15-min volume of its peak hour"""
    hour = np.convolve(v, np.ones(4), "valid")
    return v / (hour.max() / 4)


def demand_statistics(dtec=None):
    dtec = dtec or load_distrito_tec()
    shapes = {p: np.mean([peak_normalised(d["total"]) for (s, q), d in dtec.items() if q == p], axis=0)
              for p in ("manana", "mediodia", "tarde")}
    low_ratio = [np.convolve(d["total"], np.ones(4), "valid").min() / np.convolve(d["total"], np.ones(4), "valid").max()
                 for d in dtec.values()]
    surge_ratio = [a.max() / a.mean() for d in dtec.values() for a in d["approaches"] if a.sum() >= 200]
    jump_ratio = [(a[1:] / np.maximum(a[:-1], 1)).max() for d in dtec.values() for a in d["approaches"] if a.sum() >= 200]
    phf = []
    for d in dtec.values():
        v = d["total"]
        h = np.convolve(v, np.ones(4), "valid")
        k = h.argmax()
        phf.append(h[k] / (4 * v[k:k + 4].max()))
    return {
        "shape_am": shapes["manana"], "shape_md": shapes["mediodia"], "shape_pm": shapes["tarde"],
        "offpeak_ratio": float(np.mean(low_ratio)),
        "surge_p95": float(np.percentile(surge_ratio, 95)), "surge_median": float(np.median(surge_ratio)),
        "jump_p90": float(np.percentile(jump_ratio, 90)), "n_approach_windows": len(surge_ratio),
        "phf_mean": float(np.mean(phf)), "n_counts": len(dtec),
    }
