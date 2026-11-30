"""Simple Temporal Network solver (§6.5.3). No AI, no "or" constraints.

Every constraint has the form  v - u in [lo, hi]  (seconds). Recorder clock offsets are
variables like any other (true time = reading + offset), so solving the network both places the
events and estimates the offsets. Bellman-Ford gives feasibility and each variable's range; a
negative cycle is a contradiction, shrunk by deletion filtering to a minimal clashing set.
Disjunctive checks (two places at once, expected order) run on the solved ranges afterwards.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

Z = "Z"
BIG = 1e7          # bounds every variable: |x - Z| <= BIG keeps the graph connected
INF = float("inf")


@dataclass(frozen=True)
class TConstraint:
    cid: str
    u: str
    v: str
    lo: float
    hi: float
    soft: bool = False          # may be dropped if it clashes (declared offsets)
    tags: Tuple[str, ...] = ()  # card ids, link ids, ... for explaining clashes


@dataclass
class SolveResult:
    feasible: bool
    bounds: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    clash: List[TConstraint] = field(default_factory=list)
    dropped_soft: List[TConstraint] = field(default_factory=list)


def _edges(constraints: Sequence[TConstraint]) -> List[Tuple[str, str, float, int]]:
    out = []
    for i, c in enumerate(constraints):
        if c.hi < INF:
            out.append((c.u, c.v, c.hi, i))       # v - u <= hi
        if c.lo > -INF:
            out.append((c.v, c.u, -c.lo, i))      # u - v <= -lo
    return out


def _nodes(constraints: Sequence[TConstraint]) -> List[str]:
    ns: Set[str] = {Z}
    for c in constraints:
        ns.add(c.u)
        ns.add(c.v)
    return sorted(ns)


def _bellman_ford(nodes: List[str], edges, source: str):
    """Shortest paths from source. Returns (dist, None) or (None, cycle edge indices)."""
    dist = {n: INF for n in nodes}
    pred: Dict[str, Optional[Tuple[str, int]]] = {n: None for n in nodes}
    dist[source] = 0.0
    for _ in range(len(nodes) - 1):
        changed = False
        for a, b, w, i in edges:
            if dist[a] + w < dist[b] - 1e-9:
                dist[b] = dist[a] + w
                pred[b] = (a, i)
                changed = True
        if not changed:
            return dist, None
    for a, b, w, i in edges:
        if dist[a] + w < dist[b] - 1e-9:
            pred[b] = (a, i)
            x = b
            for _ in range(len(nodes)):           # step back into the cycle
                x = pred[x][0]
            cycle, y = [], x
            while True:
                p = pred[y]
                cycle.append(p[1])
                y = p[0]
                if y == x:
                    break
            return None, sorted(set(cycle))
    return dist, None


def _anchored(constraints: Sequence[TConstraint]) -> List[TConstraint]:
    extra = [TConstraint(f"bound:{n}", Z, n, -BIG, BIG) for n in _nodes(constraints) if n != Z]
    return list(constraints) + extra


def feasible(constraints: Sequence[TConstraint]) -> bool:
    cons = _anchored(constraints)
    dist, cyc = _bellman_ford(_nodes(cons), _edges(cons), Z)
    return cyc is None


def _minimal_clash(constraints: Sequence[TConstraint], idxs: List[int]) -> List[TConstraint]:
    core = [constraints[i] for i in idxs if i < len(constraints)]
    core = [c for c in core if not c.cid.startswith("bound:")]
    i = 0
    while i < len(core):
        trial = core[:i] + core[i + 1:]
        if trial and not feasible(trial):
            core = trial                          # not needed for the clash
        else:
            i += 1
    return core


def solve(constraints: Sequence[TConstraint]) -> SolveResult:
    """Feasibility, ranges for every variable, or a minimal clashing set."""
    active = list(constraints)
    dropped: List[TConstraint] = []
    while True:
        cons = _anchored(active)
        nodes = _nodes(cons)
        edges = _edges(cons)
        dist, cyc = _bellman_ford(nodes, edges, Z)
        if cyc is not None:
            clash = _minimal_clash(cons, cyc)
            softs = [c for c in clash if c.soft]
            if softs:                              # a measured constraint outranks a declared one
                dropped += softs
                active = [c for c in active if c not in softs]
                continue
            return SolveResult(False, clash=clash, dropped_soft=dropped)
        rev = [(b, a, w, i) for a, b, w, i in edges]
        rdist, _ = _bellman_ford(nodes, rev, Z)
        bounds = {n: (-rdist[n], dist[n]) for n in nodes}
        return SolveResult(True, bounds=bounds, dropped_soft=dropped)


def fix_zero_if_allowed(constraints: List[TConstraint], order: Sequence[str]) -> Tuple[List[TConstraint], SolveResult, Dict[str, bool]]:
    """§6.5.3 'choosing offset values': in the given order, fix each offset variable at 0 if 0 is
    inside its current range, recomputing after each fix. Returns the augmented constraints, the
    final solution and which variables were fixed."""
    cons = list(constraints)
    fixed: Dict[str, bool] = {}
    res = solve(cons)
    if not res.feasible:
        return cons, res, fixed
    for var in order:
        lo, hi = res.bounds.get(var, (-BIG, BIG))
        if lo - 1e-9 <= 0 <= hi + 1e-9:
            cons.append(TConstraint(f"zero:{var}", Z, var, 0.0, 0.0))
            res = solve(cons)
            fixed[var] = True
        else:
            fixed[var] = False
    return cons, res, fixed
