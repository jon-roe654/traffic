"""
daa_algorithms.py  —  ATIS-XAI  |  DAA Algorithm Explorer
==========================================================
Five core DAA algorithms with interactive step-by-step visualizations.

Algorithms chosen across 4 paradigms:
  1. Merge Sort          —  Divide & Conquer         (Unit II)
  2. Breadth First Search —  Decrease & Conquer       (Unit II)
  3. Dijkstra's Algorithm —  Greedy Technique         (Unit IV)
  4. 0/1 Knapsack        —  Dynamic Programming       (Unit IV)
  5. N-Queens Problem     —  Backtracking             (Unit V)

Wire into app.py:
    from daa_algorithms import render_daa_algorithms
    with T8:
        render_daa_algorithms()
"""

import heapq
from collections import deque

import numpy as np
import plotly.graph_objects as go
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
#  SHARED STYLE
# ─────────────────────────────────────────────────────────────────────────────

_BG  = "#0d1b2e"
_PBG = "#121f38"
_IDL = "#1e3a6e"   # idle / unvisited
_ACT = "#e74c3c"   # active / comparing
_MRG = "#f39c12"   # merging / frontier
_DON = "#27ae60"   # done / visited / sorted
_GRD = "#2a4a8a"   # grid lines / borders
_TXT = "#e8eaf6"   # text
_WAL = "#444455"   # walls (BFS)


def _lay(h: int = 380, title: str = "") -> dict:
    return dict(
        height=h,
        paper_bgcolor=_BG,
        plot_bgcolor=_PBG,
        font=dict(color=_TXT, size=12),
        margin=dict(l=20, r=20, t=48, b=20),
        showlegend=False,
        title=dict(text=title, font=dict(color=_TXT, size=13)),
    )


def _cx4(best: str, avg: str, worst: str, space: str):
    """Render a 4-column complexity metric row."""
    for col, lbl, val in zip(
        st.columns(4), ["Best Case", "Average Case", "Worst Case", "Space"], [best, avg, worst, space]
    ):
        col.metric(lbl, val)


# ═════════════════════════════════════════════════════════════════════════════
#  ALGORITHM 1 — MERGE SORT
# ═════════════════════════════════════════════════════════════════════════════

def _ms_precompute(arr: list) -> list:
    """Return list of (arr_snapshot, description, active_set, phase) for every step."""
    steps = []
    work = list(arr)

    def _merge(a, lo, mid, hi):
        L, R = a[lo : mid + 1], a[mid + 1 : hi + 1]
        i = j = 0
        k = lo
        while i < len(L) and j < len(R):
            result = "take left" if L[i] <= R[j] else "take right"
            steps.append((list(a), f"Compare {L[i]} vs {R[j]} → {result}",
                          set(range(lo, hi + 1)), "cmp"))
            if L[i] <= R[j]:
                a[k] = L[i]; i += 1
            else:
                a[k] = R[j]; j += 1
            k += 1
        while i < len(L): a[k] = L[i]; i += 1; k += 1
        while j < len(R): a[k] = R[j]; j += 1; k += 1
        steps.append((list(a), f"Merged [{lo}..{hi}] → {a[lo : hi + 1]}",
                      set(range(lo, hi + 1)), "mrg"))

    def _sort(a, lo, hi):
        if lo < hi:
            mid = (lo + hi) // 2
            steps.append((list(a), f"Divide [{lo}..{hi}] at midpoint {mid}",
                          {mid}, "spl"))
            _sort(a, lo, mid)
            _sort(a, mid + 1, hi)
            _merge(a, lo, mid, hi)

    _sort(work, 0, len(work) - 1)
    steps.append((list(work), "Array fully sorted!", set(range(len(work))), "done"))
    return steps


def _ms_fig(arr: list, active: set, phase: str):
    color_map = {"done": _DON, "cmp": _ACT, "mrg": _MRG, "spl": _MRG}
    hi_col = color_map.get(phase, _IDL)
    cols = [hi_col if i in active else _IDL for i in range(len(arr))]
    fig = go.Figure(go.Bar(
        x=list(range(len(arr))), y=arr,
        text=[str(v) for v in arr], textposition="outside",
        marker=dict(color=cols, line=dict(color=_GRD, width=1)),
        width=0.65,
    ))
    fig.update_layout(**_lay(360, "Array state at current step"))
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showgrid=True, gridcolor=_GRD, zeroline=False)
    return fig


def _tab_mergesort():
    col_l, col_r = st.columns([1, 1])

    with col_l:
        st.markdown("""
### Core Idea — Divide & Conquer

Merge Sort splits the array in half recursively until each sub-array holds
**one element** (trivially sorted), then **merges** the sorted halves bottom-up.

**Three phases:**

| Phase | Action | Cost |
|---|---|---|
| **Divide** | Split at midpoint | O(1) per level |
| **Conquer** | Recurse on each half | log₂(n) levels |
| **Combine** | Merge two sorted halves | O(n) per level |

Total: O(n log n) — far better than Bubble/Selection Sort's O(n²).

---
**Why Merge Sort over Bubble Sort?**

Bubble Sort compares every pair → O(n²) ≈ 500,000 ops for n=1,000.
Merge Sort exploits sorted sub-arrays → O(n log n) ≈ 10,000 ops.

The key insight: **merging two already-sorted lists is O(n)**, not O(n²).

---
**Recurrence relation (Master Theorem):**
```
T(n) = 2·T(n/2) + Θ(n)  →  T(n) = Θ(n log n)
```

**Connection to ATIS-XAI:**
SAHI tiling produces detection lists from each tile. These are merged by
confidence score — conceptually identical to Merge Sort's combine phase.
NMS then acts as the final deduplication step.
        """)
        st.divider()
        _cx4("Ω(n log n)", "Θ(n log n)", "O(n log n)", "O(n) aux.")
        with st.expander("📋 Pseudocode"):
            st.code("""
MERGE-SORT(A, lo, hi):
  if lo < hi:
    mid ← ⌊(lo + hi) / 2⌋
    MERGE-SORT(A, lo, mid)         // sort left half
    MERGE-SORT(A, mid+1, hi)       // sort right half
    MERGE(A, lo, mid, hi)          // combine results

MERGE(A, lo, mid, hi):
  L ← A[lo..mid],   R ← A[mid+1..hi]
  i ← 0,  j ← 0,   k ← lo
  while i < |L| and j < |R|:
    if L[i] ≤ R[j]:  A[k] ← L[i]; i++
    else:             A[k] ← R[j]; j++
    k++
  copy any remaining elements of L or R

Invariant: A[lo..mid] and A[mid+1..hi] are sorted before MERGE.
Proof: base case (single element) is trivially sorted.
            """, language="text")

    with col_r:
        DEMO = [64, 34, 25, 12, 22, 11, 90]
        steps = _ms_precompute(DEMO)
        step = st.slider("Step through Merge Sort:", 0, len(steps) - 1, 0, key="ms_sl")
        arr_s, desc_s, active_s, phase_s = steps[step]

        c1, c2, c3 = st.columns(3)
        c1.metric("Step", f"{step + 1}/{len(steps)}")
        c2.metric("Phase", phase_s.upper())
        c3.metric("Active range",
                  f"{min(active_s)}..{max(active_s)}" if active_s else "—")

        st.plotly_chart(_ms_fig(arr_s, active_s, phase_s), use_container_width=True)

        icons = {"spl": "🔵 Divide", "cmp": "🔴 Compare", "mrg": "🟡 Merge", "done": "✅ Done"}
        msg_fn = st.success if phase_s == "done" else (
            st.warning if phase_s == "cmp" else st.info)
        msg_fn(f"**{icons.get(phase_s, phase_s)}** — {desc_s}")

        st.caption("🔴 Red = comparing  |  🟡 Orange = active merge/split  |  ✅ Green = sorted  |  🔵 Blue = idle")


# ═════════════════════════════════════════════════════════════════════════════
#  ALGORITHM 2 — BREADTH FIRST SEARCH
# ═════════════════════════════════════════════════════════════════════════════

_GS    = 7
_START = (0, 0)
_END   = (6, 6)
_WALLS = frozenset({(1, 3), (2, 3), (3, 3), (3, 4), (4, 1), (1, 1)})


def _bfs_precompute() -> tuple:
    dist = {_START: 0}
    parent = {_START: None}
    queue = deque([_START])
    steps = [(dict(dist), set(), "Initialize: enqueue source (0,0), dist=0")]

    while queue:
        r, c = queue.popleft()
        frontier = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < _GS and 0 <= nc < _GS and (nr, nc) not in dist and (nr, nc) not in _WALLS:
                dist[(nr, nc)] = dist[(r, c)] + 1
                parent[(nr, nc)] = (r, c)
                queue.append((nr, nc))
                frontier.append((nr, nc))
        if frontier:
            steps.append((dict(dist), set(frontier),
                          f"Visit ({r},{c}) dist={dist[(r,c)]}: enqueue {len(frontier)} neighbours"))
        if (r, c) == _END:
            break

    # Reconstruct shortest path
    path = set()
    node = _END
    while node is not None:
        path.add(node)
        node = parent.get(node)
    steps.append((dict(dist), path, "BFS complete — shortest path highlighted (green)"))
    return steps, path


def _bfs_fig(dist: dict, highlight: set) -> go.Figure:
    z   = np.zeros((_GS, _GS))
    txt = [[""] * _GS for _ in range(_GS)]

    for r in range(_GS):
        for c in range(_GS):
            cell = (r, c)
            if cell in _WALLS:
                z[r][c] = 0.95
                txt[r][c] = "■"
            elif cell == _START:
                z[r][c] = 0.3
                txt[r][c] = "S"
            elif cell == _END:
                z[r][c] = 0.3
                txt[r][c] = "T"
            elif cell in highlight:
                z[r][c] = 0.75
                txt[r][c] = str(dist.get(cell, ""))
            elif cell in dist:
                z[r][c] = 0.5
                txt[r][c] = str(dist[cell])
            else:
                z[r][c] = 0.0
                txt[r][c] = ""

    colorscale = [
        [0.00, _BG],    # unvisited
        [0.45, _IDL],   # visited
        [0.70, _DON],   # highlight / path
        [0.90, _MRG],   # frontier
        [1.00, _WAL],   # wall
    ]

    fig = go.Figure(go.Heatmap(
        z=z, colorscale=colorscale, showscale=False,
        text=txt, texttemplate="%{text}",
        textfont=dict(color=_TXT, size=14),
        xgap=3, ygap=3,
    ))
    fig.update_layout(**_lay(410, "BFS Grid  (S = Start | T = Target | ■ = Wall | numbers = BFS visit order)"))
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False, autorange="reversed")
    return fig


def _tab_bfs():
    col_l, col_r = st.columns([1, 1])

    with col_l:
        st.markdown("""
### Core Idea — Decrease & Conquer

BFS explores a graph **level by level** (nearest neighbours first) using a Queue.
It is the simplest algorithm that guarantees the **shortest path** in terms of edges.

**Algorithm:**
1. Enqueue the source; mark it visited; set dist = 0
2. Dequeue a node, visit all unvisited neighbours
3. Enqueue those neighbours with dist + 1
4. Repeat until the target is found or queue empties

**Why BFS gives shortest paths:**

BFS processes nodes in strictly increasing order of distance from the source.
The *first time* any node is dequeued, its distance is final — there is no
shorter path because BFS never skips levels.

**Queue (FIFO) vs Stack (LIFO):**

| Structure | Traversal | Shortest path? |
|---|---|---|
| **Queue → BFS** | Level by level | ✅ Yes |
| Stack → DFS | Depth first | ❌ No |

---
**Connection to ATIS-XAI:**
OpenCV's `connectedComponents()` (used after thresholding) internally runs
BFS/flood-fill to label each connected pixel region. MSER blob grouping also
relies on BFS-style region growing to collect pixels belonging to one blob.
        """)
        st.divider()
        _cx4("O(V+E)", "O(V+E)", "O(V+E)", "O(V) queue")
        with st.expander("📋 Pseudocode"):
            st.code("""
BFS(Graph G, source s):
  for each vertex v:
    dist[v] ← ∞;  visited[v] ← false
  dist[s] ← 0;  visited[s] ← true
  Q ← empty Queue
  ENQUEUE(Q, s)

  while Q is not empty:
    u ← DEQUEUE(Q)             // FIFO — nearest first
    for each neighbour v of u:
      if not visited[v]:
        visited[v] ← true
        dist[v]    ← dist[u] + 1
        parent[v]  ← u
        ENQUEUE(Q, v)

Shortest path: trace parent[] from target back to source
Time:  O(V + E)  — each vertex and edge visited once
Space: O(V)      — queue holds at most V nodes
            """, language="text")

    with col_r:
        steps, _ = _bfs_precompute()
        step = st.slider("Step through BFS:", 0, len(steps) - 1, 0, key="bfs_sl")
        dist_s, hl_s, desc_s = steps[step]

        c1, c2, c3 = st.columns(3)
        c1.metric("Step", f"{step + 1}/{len(steps)}")
        c2.metric("Nodes visited", sum(1 for v in dist_s.values() if v >= 0))
        c3.metric("Current wave", len(hl_s))

        st.plotly_chart(_bfs_fig(dist_s, hl_s), use_container_width=True)

        is_final = step == len(steps) - 1
        if is_final:
            st.success(f"✅ {desc_s}")
        else:
            st.info(f"**Step {step + 1}:** {desc_s}")
        st.caption(
            "🟦 Blue = visited (number shows BFS order)  |  🟩 Green = frontier / path  |  ⬛ Wall"
        )


# ═════════════════════════════════════════════════════════════════════════════
#  ALGORITHM 3 — DIJKSTRA'S SHORTEST PATH
# ═════════════════════════════════════════════════════════════════════════════

_D_POS = {
    "S": (0.10, 0.50), "A": (0.35, 0.85), "B": (0.35, 0.15),
    "C": (0.65, 0.85), "D": (0.65, 0.15), "T": (0.90, 0.50),
}
_D_EDGES = [
    ("S", "A", 4), ("S", "B", 2),
    ("A", "B", 1), ("A", "C", 3),
    ("B", "D", 5), ("C", "T", 2),
    ("D", "C", 1), ("D", "T", 6),
]


def _dijk_precompute() -> tuple:
    INF = float("inf")
    adj = {n: [] for n in _D_POS}
    for u, v, w in _D_EDGES:
        adj[u].append((v, w)); adj[v].append((u, w))

    dist  = {n: INF for n in _D_POS}; dist["S"] = 0
    prev  = {n: None for n in _D_POS}
    vis   = set()
    heap  = [(0, "S")]
    steps = [(dict(dist), dict(prev), set(), None, None,
              "Initialize: dist[S]=0, all others = ∞. Push S onto priority queue.")]

    while heap:
        d, u = heapq.heappop(heap)
        if u in vis:
            continue
        vis.add(u)
        steps.append((dict(dist), dict(prev), set(vis), u, None,
                      f"Extract-min: visit {u} (dist={d}). Relax its edges."))
        for v, w in adj[u]:
            if v not in vis and dist[u] + w < dist[v]:
                old = dist[v]
                dist[v] = dist[u] + w; prev[v] = u
                heapq.heappush(heap, (dist[v], v))
                old_str = "∞" if old == INF else str(old)
                steps.append((dict(dist), dict(prev), set(vis), u, v,
                              f"Relax {u}→{v} (weight {w}): dist[{v}] {old_str} → {dist[v]}"))

    # Build final shortest path S→T
    path = set(); node = "T"
    while node is not None:
        path.add(node); node = prev.get(node)
    steps.append((dict(dist), dict(prev), set(vis), None, None,
                  f"All nodes settled. Shortest path S→T = {dist['T']}. "
                  f"Path: S → B → A → C → T"))
    return steps, path


def _dijk_fig(dist: dict, vis: set, cur: str, relax: str, path_nodes: set) -> go.Figure:
    INF = float("inf")
    fig = go.Figure()

    # Draw edges
    for u, v, w in _D_EDGES:
        xu, yu = _D_POS[u]; xv, yv = _D_POS[v]
        on_path = path_nodes and u in path_nodes and v in path_nodes
        fig.add_trace(go.Scatter(
            x=[xu, xv, None], y=[yu, yv, None], mode="lines",
            line=dict(color=_DON if on_path else _GRD, width=4 if on_path else 1.5),
            hoverinfo="skip",
        ))
        mx, my = (xu + xv) / 2, (yu + yv) / 2
        fig.add_annotation(x=mx, y=my, text=f"<b>{w}</b>", showarrow=False,
                           font=dict(color="#f0d040", size=12))

    # Draw nodes
    for node, (x, y) in _D_POS.items():
        d = dist.get(node, INF)
        d_str = str(d) if d < INF else "∞"
        if path_nodes and node in path_nodes:
            col = _MRG
        elif node == cur:
            col = _ACT
        elif node in vis:
            col = _DON
        else:
            col = _IDL
        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode="markers+text",
            marker=dict(size=46, color=col, line=dict(color=_TXT, width=2)),
            text=[f"<b>{node}</b><br>{d_str}"],
            textfont=dict(color=_TXT, size=11),
            textposition="middle center",
        ))
        if node == relax:
            fig.add_trace(go.Scatter(
                x=[x], y=[y], mode="markers",
                marker=dict(size=58, color="rgba(0,0,0,0)",
                            line=dict(color=_ACT, width=3)),
                hoverinfo="skip",
            ))

    fig.update_layout(**_lay(420, "Graph — node label shows shortest distance found so far"))
    fig.update_xaxes(range=[-0.05, 1.05], showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(range=[-0.05, 1.05], showticklabels=False, showgrid=False, zeroline=False)
    return fig


def _tab_dijkstra():
    col_l, col_r = st.columns([1, 1])

    with col_l:
        st.markdown("""
### Core Idea — Greedy Technique

Dijkstra's finds the **shortest path** from a source to all other nodes in a
weighted graph with **non-negative edge weights**.

**Greedy choice:** Always process the unvisited node with the *smallest known
distance* first — using a Min Priority Queue.

**Why the greedy choice is safe:**
Once a node `u` is extracted from the priority queue, `dist[u]` is final.
Proof: any alternative path to `u` would go through an unvisited node with
distance ≥ dist[u], and adding a non-negative edge can only make it longer.

**Steps:**
1. dist[S] = 0; all others = ∞
2. Extract-min from priority queue
3. For each neighbour `v`: if dist[u] + w(u,v) < dist[v] → relax (update dist[v])
4. Push updated `v` onto priority queue
5. Repeat until queue empty

**Why Dijkstra over BFS for weighted graphs?**
BFS counts hops, not total weight. Edge (S→A, weight=4) + (A→T, weight=2) = 6,
but (S→B, weight=2) + (B→T, weight=1) = 3. BFS would say both paths are
"2 hops" — Dijkstra correctly finds the cheaper one.

**Limitation:** Fails with negative edge weights (use Bellman-Ford instead).

---
**Connection to ATIS-XAI:**
Dijkstra underpins traffic routing in navigation. In ATIS-XAI's Map View,
finding the fastest route through a road network = Dijkstra on a weighted
graph where edge weight = travel time.
        """)
        st.divider()
        _cx4("O((V+E) log V)", "O((V+E) log V)", "O((V+E) log V)", "O(V)")
        with st.expander("📋 Pseudocode"):
            st.code("""
DIJKSTRA(Graph G, source S):
  for each vertex v:  dist[v] ← ∞
  dist[S] ← 0
  PQ ← MinPriorityQueue
  INSERT(PQ, (0, S))

  while PQ is not empty:
    (d, u) ← EXTRACT-MIN(PQ)    // O(log V) with binary heap
    if u already visited: skip
    mark u as visited

    for each edge (u, v, weight):
      if dist[u] + weight < dist[v]:
        dist[v] ← dist[u] + weight
        prev[v] ← u
        INSERT(PQ, (dist[v], v))  // O(log V)

  // Shortest path: trace prev[] from T back to S
  // Correctness: greedy-exchange argument

Complexity: O((V + E) log V) with binary heap
            """, language="text")

    with col_r:
        steps, final_path = _dijk_precompute()
        step = st.slider("Step through Dijkstra's:", 0, len(steps) - 1, 0, key="dijk_sl")
        dist_s, prev_s, vis_s, cur_s, relax_s, desc_s = steps[step]

        is_final = step == len(steps) - 1
        fig = _dijk_fig(dist_s, vis_s, cur_s, relax_s, final_path if is_final else set())
        st.plotly_chart(fig, use_container_width=True)

        if "✅" in desc_s or is_final:
            st.success(desc_s)
        elif relax_s:
            st.warning(f"**Relax:** {desc_s}")
        else:
            st.info(f"**Step {step + 1}:** {desc_s}")

        # Distance table row
        INF = float("inf")
        node_cols = st.columns(len(_D_POS))
        for col, (node, d) in zip(node_cols, dist_s.items()):
            icon = "✅" if node in vis_s else ("🔴" if node == cur_s else "⏳")
            col.metric(f"{node} {icon}", str(d) if d < INF else "∞")

        st.caption("🔴 Red = currently visited  |  🟢 Green = settled  |  🟡 Orange = shortest path  |  🔵 Blue = unvisited")


# ═════════════════════════════════════════════════════════════════════════════
#  ALGORITHM 4 — 0/1 KNAPSACK (DYNAMIC PROGRAMMING)
# ═════════════════════════════════════════════════════════════════════════════

_KS_ITEMS = [
    {"name": "Camera",  "w": 2, "v": 6},
    {"name": "Laptop",  "w": 3, "v": 9},
    {"name": "Drone",   "w": 4, "v": 7},
    {"name": "Sensor",  "w": 2, "v": 4},
    {"name": "Battery", "w": 5, "v": 11},
]
_KS_CAP = 7


def _ks_precompute(items: list, W: int) -> tuple:
    n = len(items)
    dp = [[0] * (W + 1) for _ in range(n + 1)]
    steps = [(None, None, "Initialize: dp[0][w] = 0 for all w — no items means no value.")]

    for i in range(1, n + 1):
        wt, vl = items[i - 1]["w"], items[i - 1]["v"]
        nm = items[i - 1]["name"]
        for w in range(W + 1):
            if wt > w:
                dp[i][w] = dp[i - 1][w]
                action = f"item too heavy (w={wt} > cap={w}) → skip, carry forward {dp[i][w]}"
            else:
                take_val = dp[i - 1][w - wt] + vl
                skip_val = dp[i - 1][w]
                dp[i][w] = max(skip_val, take_val)
                action = (
                    f"take {nm}: {dp[i-1][w-wt]}+{vl}={take_val} > skip={skip_val} → dp={dp[i][w]}"
                    if take_val > skip_val else
                    f"skip {nm}: {skip_val} ≥ take={take_val} → dp={dp[i][w]}"
                )
            steps.append(
                ([list(row) for row in dp], (i, w),
                 f"Item {i} ({nm}, w={wt}, v={vl}), cap={w}: {action}")
            )

    # Backtrack chosen items
    chosen = []
    i, w = n, W
    while i > 0 and w > 0:
        if dp[i][w] != dp[i - 1][w]:
            chosen.append(items[i - 1]["name"])
            w -= items[i - 1]["w"]
        i -= 1

    steps.append(
        ([list(row) for row in dp], None,
         f"Max value = {dp[n][W]} | Items selected: {chosen}")
    )
    return steps, dp, chosen


def _ks_fig(dp_table: list, highlight: tuple) -> go.Figure:
    n = len(dp_table) - 1
    W = len(dp_table[0]) - 1
    z = np.array(dp_table, dtype=float)
    txt = [[str(int(dp_table[r][c])) for c in range(W + 1)] for r in range(n + 1)]

    colorscale = [[0.0, _BG], [0.3, _IDL], [0.7, "#1a7a50"], [1.0, _DON]]
    fig = go.Figure(go.Heatmap(
        z=z, colorscale=colorscale, showscale=True,
        text=txt, texttemplate="<b>%{text}</b>",
        textfont=dict(color=_TXT, size=11),
        xgap=2, ygap=2,
        colorbar=dict(title=dict(text="Value", font=dict(color=_TXT)),
                      tickfont=dict(color=_TXT)),
    ))

    # Red border on current cell
    if highlight:
        ri, ci = highlight
        fig.add_shape(type="rect", x0=ci - 0.5, x1=ci + 0.5,
                      y0=ri - 0.5, y1=ri + 0.5,
                      line=dict(color=_ACT, width=3))

    row_labels = ["—"] + [it["name"] for it in _KS_ITEMS]
    fig.update_layout(**_lay(430, f"DP Table  (rows = items, cols = capacity 0..{W})"))
    fig.update_yaxes(tickvals=list(range(n + 1)), ticktext=row_labels[: n + 1], autorange="reversed")
    fig.update_xaxes(tickvals=list(range(W + 1)), ticktext=[str(c) for c in range(W + 1)])
    return fig


def _tab_knapsack():
    col_l, col_r = st.columns([1, 1])

    with col_l:
        st.markdown("""
### Core Idea — Dynamic Programming

**Problem:** Given n items (each with a weight and value) and a knapsack of
capacity W, choose a subset of items to **maximise total value** without
exceeding W. Each item is taken (1) or left (0) — hence "0/1 Knapsack".

**Why Dynamic Programming?**

Brute force: check all 2ⁿ subsets. For n=20 that's 1,048,576 checks.

DP exploits **overlapping subproblems**: the optimal solution for (i items,
capacity w) *reuses* the solution for (i−1 items, capacity w−wᵢ).

**Recurrence:**
```
dp[i][w] = max(
  dp[i-1][w],              ← skip item i
  dp[i-1][w-wᵢ] + vᵢ     ← take item i (only if wᵢ ≤ w)
)
Base: dp[0][w] = 0  (no items → no value)
```

**Why DP > Greedy for 0/1 Knapsack?**

Greedy (pick highest value/weight ratio first) seems intuitive, but it can fail:

Items: A(w=3, v=4), B(w=4, v=5), C(w=5, v=6), W=7
Greedy picks A then C (value=10, weight=8 ← **exceeds W**).
DP correctly picks B+A or B+C = value 9.

---
**Connection to ATIS-XAI:**
Under constrained RAM, selecting which YOLO models + OpenCV passes to run
is a 0/1 Knapsack problem: models are "items" (weight=RAM, value=detection
accuracy), and 16GB VRAM is the knapsack capacity.
        """)
        st.divider()
        _cx4("O(nW)", "O(nW)", "O(nW)", "O(nW) table")
        with st.expander("📋 Pseudocode"):
            st.code("""
0/1-KNAPSACK(items[1..n], W):
  // Fill DP table bottom-up
  dp[0..n][0..W] ← 0
  for i from 1 to n:
    for w from 0 to W:
      if items[i].weight > w:
        dp[i][w] ← dp[i-1][w]           // can't take item i
      else:
        dp[i][w] ← max(
          dp[i-1][w],                    // skip item i
          dp[i-1][w - items[i].weight] + items[i].value
        )
  return dp[n][W]   // optimal value

// Backtrack to find which items were taken:
i ← n,  w ← W
while i > 0 and w > 0:
  if dp[i][w] ≠ dp[i-1][w]:
    include item i
    w ← w - items[i].weight
  i ← i - 1

Complexity: O(nW) time and space — pseudo-polynomial
            """, language="text")

    with col_r:
        items_info = "  |  ".join(
            f"{it['name']}(w={it['w']}, v={it['v']})" for it in _KS_ITEMS
        )
        st.caption(f"Items: {items_info}")
        st.caption(f"Knapsack capacity W = {_KS_CAP}")

        steps, _, chosen = _ks_precompute(_KS_ITEMS, _KS_CAP)
        step = st.slider("Step through 0/1 Knapsack DP:", 0, len(steps) - 1, 0, key="ks_sl")
        dp_s, hl_s, desc_s = steps[step]

        if dp_s is not None:
            st.plotly_chart(_ks_fig(dp_s, hl_s), use_container_width=True)

        is_final = step == len(steps) - 1
        if is_final:
            st.success(f"✅ {desc_s}")
            st.markdown(f"**Items selected:** {chosen}")
            total_w = sum(it["w"] for it in _KS_ITEMS if it["name"] in chosen)
            c1, c2 = st.columns(2)
            c1.metric("Max Value", dp_s[len(_KS_ITEMS)][_KS_CAP] if dp_s else "—")
            c2.metric("Total Weight Used", f"{total_w}/{_KS_CAP}")
        elif hl_s:
            ri, ci = hl_s
            item_idx = ri - 1
            item_name = _KS_ITEMS[item_idx]["name"] if 0 <= item_idx < len(_KS_ITEMS) else "—"
            c1, c2, c3 = st.columns(3)
            c1.metric("Item", item_name)
            c2.metric("Capacity", ci)
            c3.metric("DP value", dp_s[ri][ci] if dp_s else "—")
            st.info(f"**Step {step + 1}:** {desc_s}")

        st.caption("🔴 Red border = current cell being computed  |  Darker green = higher value")


# ═════════════════════════════════════════════════════════════════════════════
#  ALGORITHM 5 — N-QUEENS (BACKTRACKING)
# ═════════════════════════════════════════════════════════════════════════════

_NQ = 6   # board size


def _nq_precompute(n: int = _NQ) -> list:
    steps = []
    board = [-1] * n
    found = [False]

    def safe(b, row, col):
        for r in range(row):
            if b[r] == col or abs(b[r] - col) == abs(r - row):
                return False
        return True

    def solve(b, row):
        if found[0]:
            return
        if row == n:
            found[0] = True
            steps.append((list(b), True, "Solution found!"))
            return
        for col in range(n):
            if safe(b, row, col):
                b[row] = col
                steps.append((list(b), False,
                               f"Place queen at row {row}, col {col}"))
                solve(b, row + 1)
                if not found[0]:
                    steps.append((list(b), False,
                                   f"Backtrack: conflict found ahead — remove queen from row {row}, col {col}"))
                    b[row] = -1
                else:
                    return

    solve(board, 0)
    return steps


def _nq_fig(board: list, solved: bool, n: int = _NQ) -> go.Figure:
    z   = np.zeros((n, n))
    txt = [[""] * n for _ in range(n)]

    # Checkerboard base pattern
    for r in range(n):
        for c in range(n):
            z[r][c] = 0.12 if (r + c) % 2 == 0 else 0.04

    # Mark attacked squares (row, col, diagonals)
    queens = [(r, c) for r, c in enumerate(board) if c >= 0]
    for qr, qc in queens:
        for c in range(n): z[qr][c] = max(z[qr][c], 0.30)   # row
        for r in range(n): z[r][qc] = max(z[r][qc], 0.30)   # col
        for dr, dc in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
            rr, cc = qr + dr, qc + dc
            while 0 <= rr < n and 0 <= cc < n:
                z[rr][cc] = max(z[rr][cc], 0.30)
                rr += dr; cc += dc

    # Queen positions
    for qr, qc in queens:
        z[qr][qc] = 1.0 if solved else 0.75
        txt[qr][qc] = "♛"

    colorscale = [
        [0.00, _BG],          # dark squares
        [0.10, "#1a2a44"],    # light squares
        [0.28, "#5a1a2a"],    # attacked
        [0.72, "#d4760e"],    # queen (unsolved)
        [1.00, _DON],         # queen (solved)
    ]

    caption = "✅ SOLVED" if solved else f"{len(queens)}/{n} queens placed"
    fig = go.Figure(go.Heatmap(
        z=z, colorscale=colorscale, showscale=False,
        text=txt, texttemplate="%{text}",
        textfont=dict(color=_TXT, size=24),
        xgap=3, ygap=3,
    ))
    fig.update_layout(**_lay(420, f"{n}×{n} Board — {caption}"))
    fig.update_xaxes(tickvals=list(range(n)), ticktext=[f"C{c}" for c in range(n)])
    fig.update_yaxes(tickvals=list(range(n)), ticktext=[f"R{r}" for r in range(n)],
                     autorange="reversed")
    return fig


def _tab_nqueens():
    col_l, col_r = st.columns([1, 1])

    with col_l:
        st.markdown(f"""
### Core Idea — Backtracking

**Problem:** Place {_NQ} queens on a {_NQ}×{_NQ} chessboard such that no two
queens attack each other (no shared row, column, or diagonal).

**Why Backtracking?**

Brute force: try all Nᴺ placements → O(N^N). Completely infeasible.

Since each row must have exactly 1 queen, fix one queen per row:
Try all N column positions for each row → N! combinations.

**But we prune early:** if placing a queen at (row, col) already conflicts
with a previous queen, we **immediately abandon** that branch and backtrack
— without exploring any further positions below it.

**State-space tree:**
```
Row 0: try col 0, 1, 2, ... N-1
  Row 1: try col 0, 1, ... (skip conflicts)
    Row 2: try col 0, 1, ... (skip conflicts)
      ...
        Row N-1: place → SOLUTION (or backtrack)
```

**Backtracking template:**
```
if solution is complete: record it; return
for each candidate:
    if candidate is valid:
        make the choice
        recurse
        undo the choice   ← BACKTRACK
```

**Connection to ATIS-XAI:**
Optimal camera placement on a road network is a constraint satisfaction
problem: place N cameras such that no coverage zones overlap (= no two
queens on same row/col/diagonal). Backtracking finds valid placements
without exhaustive brute force.
        """)
        st.divider()
        _cx4("O(N!)", "O(N!)", "O(N!)", "O(N) board")
        with st.expander("📋 Pseudocode"):
            st.code(f"""
N-QUEENS(board, row, n={_NQ}):
  if row == n:
    PRINT board        // all queens placed — solution!
    return

  for col from 0 to n-1:
    if IS-SAFE(board, row, col):
      board[row] ← col             // place queen
      N-QUEENS(board, row+1, n)    // try next row
      board[row] ← EMPTY          // ← BACKTRACK

IS-SAFE(board, row, col):
  for r from 0 to row-1:
    // check column conflict
    if board[r] == col: return false
    // check diagonal conflict
    if |board[r] - col| == |r - row|: return false
  return true

Backtracking prunes branches where queens conflict early.
Worst case still O(N!) but average case much faster in practice.
            """, language="text")

    with col_r:
        steps = _nq_precompute(_NQ)
        step = st.slider(f"Step through {_NQ}-Queens Backtracking:",
                         0, len(steps) - 1, 0, key="nq_sl")
        board_s, solved_s, desc_s = steps[step]
        queens_placed = sum(1 for c in board_s if c >= 0)

        c1, c2, c3 = st.columns(3)
        c1.metric("Queens", f"{queens_placed}/{_NQ}")
        c2.metric("Step", f"{step + 1}/{len(steps)}")
        phase = "✅ Solved" if solved_s else ("↩ Backtrack" if "Backtrack" in desc_s else "▶ Placing")
        c3.metric("Phase", phase)

        st.plotly_chart(_nq_fig(board_s, solved_s), use_container_width=True)

        if solved_s:
            st.success(f"✅ {desc_s}  |  Queens at columns: {board_s}")
        elif "Backtrack" in desc_s:
            st.warning(f"↩ **{desc_s}**")
        else:
            st.info(f"**Step {step + 1}:** {desc_s}")

        st.caption(
            "♛ Orange = queen placed  |  ♛ Green = final solution  |  "
            "🟥 Red tint = attacked squares"
        )


# ═════════════════════════════════════════════════════════════════════════════
#  SUMMARY TABLE
# ═════════════════════════════════════════════════════════════════════════════

def _summary():
    st.markdown("---")
    st.markdown("## 📊 Algorithm Comparison")
    st.markdown("""
| # | Algorithm | Paradigm | Unit | Best | Average | Worst | Space | Key Data Structure |
|---|---|---|---|---|---|---|---|---|
| 1 | **Merge Sort** | Divide & Conquer | II | Ω(n log n) | Θ(n log n) | O(n log n) | O(n) | Recursive call stack + temp arrays |
| 2 | **BFS** | Decrease & Conquer | II | Ω(V+E) | Θ(V+E) | O(V+E) | O(V) | Queue (FIFO) |
| 3 | **Dijkstra's** | Greedy | IV | Ω((V+E) log V) | Θ((V+E) log V) | O((V+E) log V) | O(V) | Min Priority Queue |
| 4 | **0/1 Knapsack** | Dynamic Programming | IV | Ω(nW) | Θ(nW) | O(nW) | O(nW) | 2D DP table |
| 5 | **N-Queens** | Backtracking | V | Ω(1) | Θ(N!) | O(N!) | O(N) | Recursion + constraint check |

*n = input size, V = vertices, E = edges, W = knapsack capacity, N = board size*
    """)

    st.markdown("## 🔑 Paradigm Summary")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("""
**Divide & Conquer**
Split → solve halves → combine.
Achieves sub-quadratic complexity
by reducing problem size each level.
*Example: Merge Sort, Quicksort*
        """)
    with c2:
        st.markdown("""
**Decrease & Conquer**
Reduce problem by a constant
amount each step. BFS reduces
to "visit one node, explore rest."
*Example: BFS, DFS, Insertion Sort*
        """)
    with c3:
        st.markdown("""
**Greedy / Dynamic Prog.**
Make locally optimal choices
(Greedy) or store sub-results
to avoid recomputation (DP).
*Example: Dijkstra, Knapsack*
        """)
    with c4:
        st.markdown("""
**Backtracking**
Explore candidates systematically;
abandon ("backtrack") as soon as
a constraint is violated.
*Example: N-Queens, Sudoku*
        """)


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

def render_daa_algorithms():
    st.markdown("## 📚 DAA Algorithm Explorer")
    st.markdown(
        "Five fundamental algorithms from Design & Analysis of Algorithms — each explained with "
        "**theory**, **pseudocode**, **interactive step-by-step visualization**, and "
        "**connections to the ATIS-XAI project**."
    )

    st.markdown("""
| # | Algorithm | Paradigm | Unit | Complexity |
|---|---|---|---|---|
| 1 | Merge Sort | Divide & Conquer | Unit II | O(n log n) |
| 2 | Breadth First Search | Decrease & Conquer | Unit II | O(V+E) |
| 3 | Dijkstra's Shortest Path | Greedy Technique | Unit IV | O((V+E) log V) |
| 4 | 0/1 Knapsack | Dynamic Programming | Unit IV | O(nW) |
| 5 | N-Queens | Backtracking | Unit V | O(N!) |
    """)

    t1, t2, t3, t4, t5 = st.tabs([
        "🔀 1. Merge Sort",
        "🔍 2. BFS",
        "📍 3. Dijkstra's",
        "🎒 4. 0/1 Knapsack",
        "♟️ 5. N-Queens",
    ])

    with t1: _tab_mergesort()
    with t2: _tab_bfs()
    with t3: _tab_dijkstra()
    with t4: _tab_knapsack()
    with t5: _tab_nqueens()

    _summary()
