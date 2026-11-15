"""objective J over a rolling horizon of H cycles, evaluated with the fluid queue model.

J = mean delay + residual-queue term + w_B * worst-approach delay + w_C * green moved

  mean delay      predicted queue integral / vehicles in horizon                 [s/veh]
  residual queue  sum_i q_i(end) * r_i^min / vehicles in horizon                  [s/veh]
                  (each vehicle left over waits at least the shortest red of its stage)
  worst approach  max over approaches of predicted delay per vehicle              [s/veh]
  green moved     0.5 * sum_k sum_s |g_ks - g_(k-1)s|, starting from the plan in force [s]
"""
from dataclasses import dataclass

from .model import Intersection, fluid_cycle

W_BALANCE = 0.25
W_CHANGE = 0.02


@dataclass
class Context:
    q0: tuple
    a: tuple
    prev: tuple
    n_total: float
    n_app: dict


class Objective:
    def __init__(self, x: Intersection, horizon=2, w_balance=W_BALANCE, w_change=W_CHANGE):
        self.x = x
        self.H = horizon
        self.wb = w_balance
        self.wc = w_change
        self.evals = 0
        m = len(x.names)
        self.m = m
        self.rmin = tuple(x.min_red(x.stage[i]) for i in range(m))
        self.apps = sorted(set(x.approach), key=x.approach.index)
        self.app_idx = {A: [i for i in range(m) if x.approach[i] == A] for A in self.apps}

    def context(self, q0, a, prev):
        T = self.H * self.x.cycle
        dem = [q0[i] + a[i] * T for i in range(self.m)]
        n_app = {A: sum(dem[i] for i in idx) for A, idx in self.app_idx.items()}
        return Context(tuple(q0), tuple(a), tuple(prev), sum(dem), n_app)

    def roll(self, ctx, q, windows_by_stage):
        """one cycle for every lane group. returns new queues and per-group queue integrals."""
        x = self.x
        nq, ar = [], []
        for i in range(self.m):
            st, en = windows_by_stage[x.stage[i]]
            q3, area, _ = fluid_cycle(q[i], ctx.a[i], x.sat[i], st, en, x.cycle)
            nq.append(q3)
            ar.append(area)
        return nq, ar

    def assemble(self, ctx, areas, q_end, moved):
        n = ctx.n_total
        if n <= 0:
            return self.wc * moved, (0.0, 0.0, 0.0, moved)
        mean_delay = sum(areas) / n
        resid = sum(q_end[i] * self.rmin[i] for i in range(self.m)) / n
        worst = 0.0
        for A, idx in self.app_idx.items():
            na = ctx.n_app[A]
            if na > 0:
                worst = max(worst, sum(areas[i] for i in idx) / na)
        return mean_delay + resid + self.wb * worst + self.wc * moved, (mean_delay, resid, worst, moved)

    def evaluate(self, ctx, plans, parts=False):
        self.evals += 1
        q = list(ctx.q0)
        tot = [0.0] * self.m
        moved, prev = 0.0, ctx.prev
        for p in plans:
            q, ar = self.roll(ctx, q, self.x.windows(p))
            for i in range(self.m):
                tot[i] += ar[i]
            moved += 0.5 * sum(abs(p[s] - prev[s]) for s in range(len(p)))
            prev = p
        J, comp = self.assemble(ctx, tot, q, moved)
        return (J, comp) if parts else J
