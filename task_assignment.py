"""Maximin (bottleneck) Generalized Assignment for the CouncilAgent roster.

Given the column-normalized capability matrix (agents x skills) and a breakdown
of the research problem into jobs (each a skill-requirement vector), assign every
job to one agent so that:

  * each job is covered by exactly one agent          (coverage)
  * no agent takes more than its load cap L_i jobs    (capacity)
  * the WORST-served job's affinity is maximized       (maximin objective)
  * ties are broken by maximizing total weighted fit   (lexicographic)
  * optionally, no agent is given a job below a floor   (competency floor tau)

This is the Generalized Assignment Problem with a bottleneck objective. It is
solved EXACTLY and with no extra dependencies (numpy only) via:

  z* = largest affinity threshold t for which a capacity-feasible full
       assignment exists, found by binary search where each feasibility test is
       a max-flow on the bipartite agent->job graph restricted to edges a>=t.

Then a min-cost max-flow realizes the maximin assignment while also maximizing
total fit. Problem sizes here are tiny (a handful of agents/jobs), so the flow
routines are written for clarity, not asymptotic speed.

  affinity:  A = C_norm @ R.T          # a[i,j] = how well agent i fits job j
"""
from collections import deque

import numpy as np


# --------------------------------------------------------------------------- #
# Min-cost max-flow (also used as plain max-flow for feasibility tests)        #
# --------------------------------------------------------------------------- #
def _mcmf(A, loads, w, floor, scale=10 ** 6):
    """Push max flow (= cover as many jobs as possible) at minimum cost, where
    cost is -scaled weighted affinity. Only edges with a[i,j] >= floor are used.

    Returns (flow, assignment {job_idx: agent_idx}, total_fit).
    """
    m, n = A.shape
    S, T = 0, 1 + m + n                 # source, sink
    ag = lambda i: 1 + i                # agent node
    jb = lambda j: 1 + m + j            # job node
    graph = [[] for _ in range(T + 1)]

    def add(u, v, cap, cost):
        graph[u].append([v, cap, cost, len(graph[v])])
        graph[v].append([u, 0, -cost, len(graph[u]) - 1])

    for i in range(m):
        if loads[i] > 0:
            add(S, ag(i), int(loads[i]), 0)         # agent capacity
    for i in range(m):
        for j in range(n):
            if A[i, j] >= floor:
                add(ag(i), jb(j), 1, -int(round(scale * w[j] * A[i, j])))
    for j in range(n):
        add(jb(j), T, 1, 0)                          # each job needs 1

    flow, cost_total, INF = 0, 0, float("inf")
    while True:                                      # SPFA shortest (cheapest) path
        dist = [INF] * (T + 1)
        prevv = [-1] * (T + 1)
        preve = [-1] * (T + 1)
        inq = [False] * (T + 1)
        dist[S] = 0
        dq = deque([S])
        inq[S] = True
        while dq:
            u = dq.popleft()
            inq[u] = False
            for ei, (v, cap, cost, _rev) in enumerate(graph[u]):
                if cap > 0 and dist[u] + cost < dist[v]:
                    dist[v] = dist[u] + cost
                    prevv[v], preve[v] = u, ei
                    if not inq[v]:
                        dq.append(v)
                        inq[v] = True
        if dist[T] == INF:
            break
        d, v = INF, T                               # min residual along the path
        while v != S:
            u = prevv[v]
            d = min(d, graph[u][preve[v]][1])
            v = u
        v = T
        while v != S:
            u = prevv[v]
            e = graph[u][preve[v]]
            e[1] -= d
            graph[v][e[3]][1] += d
            v = u
        flow += d
        cost_total += d * dist[T]

    assign = {}
    for i in range(m):
        for v, cap, _cost, _rev in graph[ag(i)]:
            if 1 + m <= v < 1 + m + n and cap == 0:  # forward agent->job edge, used
                assign[v - (1 + m)] = i
    return flow, assign, -cost_total / scale


# --------------------------------------------------------------------------- #
# The public solver                                                            #
# --------------------------------------------------------------------------- #
def optimize_assignment(C_norm, models, R, job_names, loads, w=None, tau=0.0):
    """Maximin-GAP assignment of jobs to agents.

    C_norm     (m x S) column-normalized capability matrix (see build_matrix).
    models     list of m agent ids,        aligned with C_norm rows.
    R          (n x S) job requirement matrix.
    job_names  list of n job names,        aligned with R rows.
    loads      length-m caps: max jobs per agent (e.g. [2,2,2,2]).
    w          length-n job weights/importance (default all 1).
    tau        competency floor: forbid any assignment with affinity < tau.

    Returns a dict: assignment {job: model}, bottleneck z*, total_fit, per-agent
    load, and the raw affinity matrix.
    """
    C_norm = np.asarray(C_norm, float)
    R = np.asarray(R, float)
    A = C_norm @ R.T                                 # (m agents x n jobs)
    m, n = A.shape
    loads = np.asarray(loads, int)
    w = np.ones(n) if w is None else np.asarray(w, float)

    if loads.sum() < n:
        raise ValueError(f"total capacity {loads.sum()} < {n} jobs: infeasible")
    if _mcmf(A, loads, w, floor=tau)[0] < n:
        raise ValueError("infeasible at competency floor tau: lower tau, raise "
                         "loads, or check that every job has a capable agent")

    # Binary-search the largest threshold t that still covers all jobs.
    vals = sorted({float(v) for v in A.ravel() if v >= tau})
    lo, hi, zstar = 0, len(vals) - 1, tau
    while lo <= hi:
        mid = (lo + hi) // 2
        if _mcmf(A, loads, w, floor=vals[mid])[0] == n:
            zstar = vals[mid]
            lo = mid + 1
        else:
            hi = mid - 1

    # Realize the maximin assignment, maximizing total fit among ties.
    _flow, assign, total = _mcmf(A, loads, w, floor=zstar)
    load = {}
    for j in assign.values():
        load[models[j]] = load.get(models[j], 0) + 1
    return {
        "assignment": {job_names[j]: models[i] for j, i in sorted(assign.items())},
        "fit": {job_names[j]: float(A[i, j]) for j, i in sorted(assign.items())},
        "bottleneck": float(zstar),          # the maximin value (worst job's fit)
        "total_fit": float(total),
        "load": load,
        "affinity": A,
    }


# --------------------------------------------------------------------------- #
# Demo with the council's roster + an example problem breakdown                #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    # skills order: coding, math, ml_science, data, debugging
    CAPABILITY = {
        "google/gemini-3.1-pro":                        [0.85, 0.92, 0.95, 0.88, 0.84],
        "deepseek-ai/deepseek-v3.2-maas":               [0.93, 0.90, 0.80, 0.78, 0.88],
        "meta/llama-4-maverick-17b-128e-instruct-maas": [0.82, 0.80, 0.84, 0.82, 0.92],
        "google/gemini-3-flash":                        [0.88, 0.78, 0.82, 0.84, 0.86],
    }
    models = list(CAPABILITY)
    M = np.array([CAPABILITY[m] for m in models], float)
    M = M / np.where(M.max(0, keepdims=True) == 0, 1, M.max(0, keepdims=True))

    # One row per subtask of the research problem (weights = importance).
    JOBS = {                                          # coding math mlsci data debug
        "method_design":      ([0.0, 0.6, 0.9, 0.2, 0.0], 1.5),
        "data_pipeline":      ([0.3, 0.0, 0.2, 0.9, 0.1], 1.0),
        "model_impl":         ([0.9, 0.1, 0.3, 0.1, 0.3], 1.2),
        "training_loop":      ([0.8, 0.2, 0.2, 0.2, 0.6], 1.0),
        "eval_metrics":       ([0.3, 0.4, 0.6, 0.7, 0.1], 1.0),
        "debug_and_fix":      ([0.5, 0.0, 0.0, 0.1, 0.95], 1.3),
    }
    job_names = list(JOBS)
    R = np.array([JOBS[j][0] for j in job_names], float)
    w = np.array([JOBS[j][1] for j in job_names], float)

    res = optimize_assignment(M, models, R, job_names, loads=[2, 2, 2, 2], w=w, tau=0.0)
    print(f"bottleneck (worst job fit) = {res['bottleneck']:.4f}   "
          f"total_fit = {res['total_fit']:.4f}\n")
    for job, model in res["assignment"].items():
        print(f"  {job:<16} -> {model:<46} fit={res['fit'][job]:.3f}")
    print("\n  per-agent load:", res["load"])
