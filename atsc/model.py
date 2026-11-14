"""intersection model: timing constraints, the shared feasibility checker and the fluid queue model."""
from dataclasses import dataclass, field

from . import data


@dataclass(frozen=True)
class Intersection:
    cycle: int = data.CYCLE
    clearance: tuple = tuple(a + r for a, r in zip(data.AMBER, data.ALL_RED))
    gmin: tuple = field(default_factory=data.min_green)
    gmax: tuple = field(default_factory=data.max_green)
    # lane groups
    names: tuple = tuple(g[0] for g in data.LANE_GROUPS)
    approach: tuple = tuple(g[1] for g in data.LANE_GROUPS)
    stage: tuple = tuple(g[2] for g in data.LANE_GROUPS)
    sat: tuple = tuple(g[3] / 3600 for g in data.LANE_GROUPS)       # veh/s
    volume: tuple = tuple(g[4] for g in data.LANE_GROUPS)           # veh/h
    lanes: tuple = tuple(g[5] for g in data.LANE_GROUPS)

    def __post_init__(self):
        if sum(self.gmin) > self.green_budget:
            raise ValueError("minimum greens do not fit in the cycle")
        if sum(self.gmax) < self.green_budget:
            raise ValueError("maximum greens cannot fill the cycle")

    @property
    def n_stages(self):
        return len(self.clearance)

    @property
    def green_budget(self):
        return self.cycle - sum(self.clearance)

    def windows(self, greens):
        """start and end of each stage's effective green within the cycle (effective = displayed, see LOST)"""
        t, out = 0, []
        for g, c in zip(greens, self.clearance):
            out.append((t, t + g))
            t += g + c
        return out

    def min_red(self, stage):
        """shortest red a stage can get under the bounds; residual vehicles wait at least this long"""
        return self.cycle - self.gmax[stage] - self.clearance[stage]


SEMEX = data.stage_greens()                      # 66 / 36 / 37 s, documented fixed plan
VISTRO_EFFECTIVE = data.VISTRO_EFFECTIVE_GREEN   # 81 / 21 / 37 s, vistro actuated estimate


def violations(plan, x: Intersection):
    """every rule a timing plan can break. empty list means feasible."""
    out = []
    if len(plan) != x.n_stages:
        return [f"plan has {len(plan)} stages, expected {x.n_stages}"]
    for s, g in enumerate(plan):
        if int(g) != g:
            out.append(f"stage {s} green {g} is not a whole second")
        if g < x.gmin[s]:
            out.append(f"stage {s} green {g} < min {x.gmin[s]}")
        if g > x.gmax[s]:
            out.append(f"stage {s} green {g} > max {x.gmax[s]}")
    total = sum(plan) + sum(x.clearance)
    if total != x.cycle:
        out.append(f"greens + clearance = {total} s, cycle is {x.cycle} s")
    return out


def is_feasible(plan, x: Intersection):
    return not violations(plan, x)


def assert_feasible(plan, x: Intersection):
    v = violations(plan, x)
    if v:
        raise AssertionError("infeasible plan " + str(tuple(plan)) + ": " + "; ".join(v))


def fluid_cycle(q0, a, s, start, end, cycle):
    """deterministic point queue over one cycle with a single green window [start, end).

    q0 initial queue [veh], a arrival rate, s saturation flow [veh/s].
    returns (queue at end of cycle, queue integral [veh s], queue at end of green).
    """
    q1 = q0 + a * start
    area = q0 * start + 0.5 * a * start * start
    g = end - start
    net = s - a
    if net <= 0:
        q2 = q1 - net * g
        area += q1 * g - 0.5 * net * g * g
    else:
        tau = q1 / net
        if tau >= g:
            q2 = q1 - net * g
            area += q1 * g - 0.5 * net * g * g
        else:
            q2 = 0.0
            area += 0.5 * q1 * tau
    r = cycle - end
    q3 = q2 + a * r
    area += q2 * r + 0.5 * a * r * r
    return q3, area, q2
