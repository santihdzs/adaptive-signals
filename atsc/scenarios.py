"""time-varying demand scenarios built from the vistro volumes and distrito tec profiles."""
from dataclasses import dataclass

import numpy as np

from . import data

INTERVAL = 900          # 15-min resolution of the distrito tec counts
N_INTERVALS = 12        # 3-hour window, as in the study (07:00-10:00)
DURATION = INTERVAL * N_INTERVALS


@dataclass
class Scenario:
    name: str
    rates: np.ndarray       # (N_INTERVALS, lane groups) veh/h
    label: str = ""

    def arrivals(self, seed, cycle=data.CYCLE):
        """poisson arrivals per second and lane group, same array for every controller (common random numbers)"""
        rng = np.random.default_rng(seed)
        lam = np.repeat(self.rates / 3600.0, INTERVAL, axis=0)
        n = (DURATION // cycle) * cycle
        return rng.poisson(lam[:n])


def _volumes():
    return np.array([g[4] for g in data.LANE_GROUPS], float)


def _approach_mask(app):
    return np.array([g[1] == app for g in data.LANE_GROUPS])


def evaluation_scenarios(stats):
    V = _volumes()
    normal = stats["offpeak_ratio"] * np.outer(stats["shape_md"], V)
    peak = np.outer(stats["shape_am"], V)
    surge = normal.copy()
    k0 = data.SURGE_START_MIN // 15
    k1 = k0 + data.SURGE_LEN_MIN // 15
    surge[k0:k1, _approach_mask(data.SURGE_APPROACH)] *= data.SURGE_FACTOR
    return [
        Scenario("normal", normal, "Normal (off-peak)"),
        Scenario("peak", peak, "Peak hour"),
        Scenario("surge", surge, "Surge on Edison SB"),
    ]


def training_scenarios(dtec, stats):
    """separate from evaluation: single-site profiles (not the 6-site means), other demand levels,
    surges on other approaches and other times. seeds are disjoint as well."""
    V = _volumes()
    rng = np.random.default_rng(2038)
    out = []
    keys = sorted(dtec)
    for j, key in enumerate(keys):
        shape = data.peak_normalised(dtec[key]["total"])
        level = [0.6, 0.7, 0.8, 0.9, 1.0][j % 5]
        rates = level * np.outer(shape, V)
        if j % 2 == 0:
            app = data.APPROACHES[(j // 2) % 4]
            k0 = int(rng.integers(1, 8))
            f = float(rng.uniform(1.5, 2.5))
            rates[k0:k0 + int(rng.integers(2, 5)), _approach_mask(app)] *= f
        out.append(Scenario(f"train_{key[0]}_{key[1]}", rates))
    return out


def constant_scenario(name, scale=1.0, by_group=None):
    rates = np.tile(_volumes() * scale, (N_INTERVALS, 1))
    if by_group is not None:
        rates = rates * np.asarray(by_group, float)
    return Scenario(name, rates)
