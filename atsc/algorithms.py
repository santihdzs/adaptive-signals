"""low-level algorithms. each takes (objective, context, rng, step) and returns (plans, info).

plans is a tuple of H feasible per-cycle plans on the integer grid; only plans[0] is applied.
"""
import heapq
import math
import time

from .model import is_feasible


def _info(obj, t0, e0, **kw):
    return {"time": time.perf_counter() - t0, "evals": obj.evals - e0, **kw}


def stage_demand(obj, ctx):
    """critical flow ratio per stage: max over its groups of (arrival rate + queue to clear) / sat flow"""
    x, T = obj.x, obj.H * obj.x.cycle
    y = [0.0] * x.n_stages
    for i in range(obj.m):
        s = x.stage[i]
        y[s] = max(y[s], (ctx.a[i] + ctx.q0[i] / T) / x.sat[i])
    return y


def greedy(obj, ctx, rng=None, step=1):
    """start at minimum greens, then hand out green one step at a time to the stage with the highest
    degree of saturation y_s * C / g_s. ends with saturation equalised, i.e. demand-proportional splits."""
    t0, e0 = time.perf_counter(), obj.evals
    x = obj.x
    y = stage_demand(obj, ctx)
    ref = ctx.prev
    g = list(x.gmin)
    left = x.green_budget - sum(g)
    # ties (e.g. zero demand) fall back to the shares of the plan in force
    heap = [(-y[s] * x.cycle / g[s], g[s] / ref[s], s) for s in range(x.n_stages)]
    heapq.heapify(heap)
    while left > 0 and heap:
        _, _, s = heapq.heappop(heap)
        d = min(step, left, x.gmax[s] - g[s])
        if d <= 0:
            continue
        g[s] += d
        left -= d
        heapq.heappush(heap, (-y[s] * x.cycle / g[s], g[s] / ref[s], s))
    plan = tuple(g)
    plans = (plan,) * obj.H
    J = obj.evaluate(ctx, plans)
    return plans, _info(obj, t0, e0, J=J)


def _moves(obj, plans, delta):
    """all transfers of `delta` seconds from one stage to another in one cycle of the horizon"""
    x = obj.x
    n = x.n_stages
    for k in range(len(plans)):
        p = plans[k]
        for a in range(n):
            if p[a] - delta < x.gmin[a]:
                continue
            for b in range(n):
                if b == a or p[b] + delta > x.gmax[b]:
                    continue
                q = list(p)
                q[a] -= delta
                q[b] += delta
                yield plans[:k] + (tuple(q),) + plans[k + 1:]


def hill_climb(obj, ctx, rng=None, step=1, init=None, deltas=(5, 1)):
    """steepest descent from the plan in force, coarse moves first then fine moves."""
    t0, e0 = time.perf_counter(), obj.evals
    cur = init or (tuple(ctx.prev),) * obj.H
    J = obj.evaluate(ctx, cur)
    iters = 0
    for d in sorted({max(step, (dd // step) * step) for dd in deltas}, reverse=True):
        while True:
            best, bestJ = None, J
            for cand in _moves(obj, cur, d):
                c = obj.evaluate(ctx, cand)
                if c < bestJ - 1e-12:
                    best, bestJ = cand, c
            if best is None:
                break
            cur, J = best, bestJ
            iters += 1
    return cur, _info(obj, t0, e0, J=J, iters=iters)


def simulated_annealing(obj, ctx, rng, step=1, init=None, iters_per_dim=250, t0_frac=0.02, tend_frac=1e-4):
    """random single transfers, metropolis acceptance, geometric cooling, returns the best plan seen."""
    t0, e0 = time.perf_counter(), obj.evals
    x = obj.x
    n = x.n_stages
    cur = init or (tuple(ctx.prev),) * obj.H
    J = obj.evaluate(ctx, cur)
    best, bestJ = cur, J
    budget = iters_per_dim * obj.H * (n - 1)
    T = max(t0_frac * J, 1e-9)
    alpha = (tend_frac / t0_frac) ** (1.0 / max(budget - 1, 1))
    accepted = 0
    for _ in range(budget):
        k = rng.integers(obj.H)
        a, b = rng.choice(n, 2, replace=False)
        d = step * int(rng.integers(1, 6))
        p = list(cur[k])
        p[a] -= d
        p[b] += d
        if p[a] >= x.gmin[a] and p[b] <= x.gmax[b]:
            cand = cur[:k] + (tuple(p),) + cur[k + 1:]
            c = obj.evaluate(ctx, cand)
            if c <= J or rng.random() < math.exp(-(c - J) / T):
                cur, J = cand, c
                accepted += 1
                if J < bestJ:
                    best, bestJ = cur, J
        T *= alpha
    return best, _info(obj, t0, e0, J=bestJ, accepted=accepted)


def _range(x, s, budget_left, step):
    """grid values for stage s given the green still to share among stages 0..s"""
    lo_rest = sum(x.gmin[:s])
    hi_rest = sum(x.gmax[:s])
    lo = max(x.gmin[s], budget_left - hi_rest)
    hi = min(x.gmax[s], budget_left - lo_rest)
    first = x.gmin[s] + -(-(lo - x.gmin[s]) // step) * step
    return range(first, hi + 1, step)


def feasible_plans(x, step=1):
    """every feasible single-cycle plan on the grid (stage 0 takes the remainder)"""
    out = []

    def rec(s, left, tail):
        if s == 0:
            p = (left,) + tail
            if is_feasible(p, x):
                out.append(p)
            return
        for g in _range(x, s, left, step):
            rec(s - 1, left - g, (g,) + tail)

    rec(x.n_stages - 1, x.green_budget, ())
    return out


def _hull(x, free, P):
    """windows that contain every feasible green of the free stages 0..free-1, which share [0, P)"""
    w = []
    for s in range(free):
        st = sum(x.gmin[j] + x.clearance[j] for j in range(s))
        st = max(st, P - x.clearance[s] - x.gmax[s] - sum(x.gmax[j] + x.clearance[j] for j in range(s + 1, free)))
        en = P - x.clearance[s] - sum(x.gmin[j] + x.clearance[j] for j in range(s + 1, free))
        en = min(en, sum(x.gmax[j] + x.clearance[j] for j in range(s)) + x.gmax[s])
        w.append((max(st, 0), max(en, st)))
    return w


def branch_and_bound(obj, ctx, rng=None, step=1, incumbent=None, max_nodes=None):
    """exact minimum of J over the discretised plan space (up to the grid step).

    branching: cycle by cycle, stages from last to first (stage 0 takes the remainder).
    bound: assigned stages use their exact windows; free stages get the hull of every window they could
    still occupy. a longer green window never increases a fluid queue, so every cost term is bounded below;
    the change cost of a partly fixed cycle is bounded by the triangle inequality.
    """
    t0, e0 = time.perf_counter(), obj.evals
    x = obj.x
    n, H, C = x.n_stages, obj.H, x.cycle
    if incumbent is None:
        incumbent, _ = greedy(obj, ctx, step=step)
    best = [obj.evaluate(ctx, incumbent), incumbent]
    free_cycle = _hull(x, n, C)
    nodes = [0]
    capped = [False]

    def suffix_windows(tail):
        w, t = [], C
        for s in range(n - 1, n - 1 - len(tail), -1):
            g = tail[s - (n - len(tail))]
            t -= x.clearance[s]
            w.append((t - g, t))
            t -= g
        return list(reversed(w)), t

    def bound(q, tot, moved, k, tail, prev):
        fixed, P = suffix_windows(tail)
        if tail:
            # change already forced in this cycle: fixed stages exactly, free stages by the triangle inequality
            free = n - len(tail)
            left = x.green_budget - sum(tail)
            moved = moved + 0.5 * (sum(abs(g - prev[free + j]) for j, g in enumerate(tail))
                                   + abs(left - sum(prev[:free])))
        wins = _hull(x, n - len(tail), P) + fixed
        q2, ar = obj.roll(ctx, q, wins)
        tt = [tot[i] + ar[i] for i in range(obj.m)]
        for _ in range(k + 1, H):
            q2, ar = obj.roll(ctx, q2, free_cycle)
            for i in range(obj.m):
                tt[i] += ar[i]
        return obj.assemble(ctx, tt, q2, moved)[0]

    def finish_cycle(q, tot, moved, prev, plan):
        q2, ar = obj.roll(ctx, q, x.windows(plan))
        tt = [tot[i] + ar[i] for i in range(obj.m)]
        mv = moved + 0.5 * sum(abs(plan[s] - prev[s]) for s in range(n))
        return q2, tt, mv

    def dfs(k, q, tot, moved, prev, done, tail):
        if max_nodes and nodes[0] >= max_nodes:
            capped[0] = True
            return
        s = n - 1 - len(tail)
        left = x.green_budget - sum(tail)
        children = []
        for g in _range(x, s, left, step):
            nodes[0] += 1
            t2 = (g,) + tail
            if s == 1:
                plan = (left - g,) + t2
                q2, tt, mv = finish_cycle(q, tot, moved, prev, plan)
                if k == H - 1:
                    obj.evals += 1
                    J = obj.assemble(ctx, tt, q2, mv)[0]
                    if J < best[0] - 1e-12:
                        best[0], best[1] = J, done + (plan,)
                    continue
                lb = bound(q2, tt, mv, k + 1, (), plan)
                children.append((lb, plan, q2, tt, mv))
            else:
                children.append((bound(q, tot, moved, k, t2, prev), t2))
        children.sort(key=lambda c: c[0])
        for c in children:
            if c[0] >= best[0] - 1e-12:
                break
            if s == 1:
                _, plan, q2, tt, mv = c
                dfs(k + 1, q2, tt, mv, plan, done + (plan,), ())
            else:
                dfs(k, q, tot, moved, prev, done, c[1])

    dfs(0, list(ctx.q0), [0.0] * obj.m, 0.0, tuple(ctx.prev), (), ())
    return best[1], _info(obj, t0, e0, J=best[0], nodes=nodes[0], capped=capped[0])


ALGORITHMS = {
    "Greedy": greedy,
    "HC": hill_climb,
    "SA": simulated_annealing,
    "BB": branch_and_bound,
}
