"""
algo_concepts.py  —  Five Classic DAA Algorithms Explained
Rendered as a Streamlit tab with expandable sections, pseudocode, complexity analysis.
"""
import streamlit as st


def render_algo_concepts():
    st.markdown("## 📖 Five Fundamental Algorithms")
    st.markdown(
        "A concise reference covering algorithm design strategy, pseudocode, "
        "step-by-step trace, and complexity analysis for five canonical algorithms "
        "from the Design & Analysis of Algorithms curriculum."
    )
    st.markdown("---")

    # ─── 1. Merge Sort ────────────────────────────────────────────────────────
    with st.expander("① Merge Sort  —  Divide & Conquer", expanded=True):
        st.markdown("### Strategy")
        st.markdown(
            "**Divide and Conquer.** Split the array into two halves recursively "
            "until sub-arrays of size 1 remain, then *merge* sorted halves back "
            "together. The merge step is where the real work happens — it takes two "
            "sorted sequences and interleaves them in order in O(n) time."
        )

        st.markdown("### Pseudocode")
        st.code(
            """\
MERGE-SORT(A, p, r)
  if p < r
    q = floor((p + r) / 2)
    MERGE-SORT(A, p, q)       // sort left half
    MERGE-SORT(A, q+1, r)     // sort right half
    MERGE(A, p, q, r)         // merge the two halves

MERGE(A, p, q, r)
  n1 = q - p + 1
  n2 = r - q
  L[1..n1+1], R[1..n2+1]     // temp arrays with sentinel ∞
  for i = 1 to n1: L[i] = A[p+i-1]
  for j = 1 to n2: R[j] = A[q+j]
  L[n1+1] = R[n2+1] = ∞
  i = j = 1
  for k = p to r
    if L[i] <= R[j]: A[k] = L[i]; i++
    else:            A[k] = R[j]; j++""",
            language="text",
        )

        st.markdown("### Step-by-step Trace")
        st.markdown(
            "**Input:** `[38, 27, 43, 3]`\n\n"
            "1. Split → `[38, 27]` | `[43, 3]`\n"
            "2. Split → `[38]` `[27]` | `[43]` `[3]`\n"
            "3. Merge `[38]` + `[27]` → `[27, 38]`\n"
            "4. Merge `[43]` + `[3]` → `[3, 43]`\n"
            "5. Merge `[27, 38]` + `[3, 43]` → `[3, 27, 38, 43]` ✓"
        )

        st.markdown("### Complexity")
        col1, col2, col3 = st.columns(3)
        col1.metric("Best Case", "O(n log n)")
        col2.metric("Average Case", "O(n log n)")
        col3.metric("Worst Case", "O(n log n)")
        st.markdown(
            "**Space:** O(n) auxiliary — requires temporary arrays during the merge step. "
            "**Stable sort:** equal elements keep their relative order. "
            "Recurrence: T(n) = 2T(n/2) + Θ(n), solved by Master Theorem → Θ(n log n)."
        )

    # ─── 2. Dijkstra's Shortest Path ──────────────────────────────────────────
    with st.expander("② Dijkstra's Algorithm  —  Greedy Technique"):
        st.markdown("### Strategy")
        st.markdown(
            "**Greedy.** Finds the shortest path from a single source vertex to all "
            "other vertices in a weighted graph with **non-negative** edge weights. "
            "At each step it greedily picks the unvisited vertex with the smallest "
            "tentative distance and *relaxes* its neighbours."
        )

        st.markdown("### Pseudocode")
        st.code(
            """\
DIJKSTRA(G, w, s)
  for each vertex v in V:
    dist[v] = ∞
    prev[v] = NIL
  dist[s] = 0
  Q = min-priority queue of all vertices keyed by dist[]

  while Q is not empty:
    u = EXTRACT-MIN(Q)           // greedily pick closest vertex
    for each neighbour v of u:
      alt = dist[u] + w(u, v)
      if alt < dist[v]:
        dist[v] = alt            // relax edge (u, v)
        prev[v] = u
        DECREASE-KEY(Q, v, alt)

  return dist[], prev[]""",
            language="text",
        )

        st.markdown("### Step-by-step Trace")
        st.markdown(
            "Graph with edges A→B=4, A→C=2, C→B=1, B→D=5, C→D=8. Source = A.\n\n"
            "| Step | Visited | dist[A] | dist[B] | dist[C] | dist[D] |\n"
            "|------|---------|---------|---------|---------|----------|\n"
            "| 0    | —       | 0       | ∞       | ∞       | ∞        |\n"
            "| 1    | A       | 0       | 4       | 2       | ∞        |\n"
            "| 2    | C       | 0       | 3       | 2       | 10       |\n"
            "| 3    | B       | 0       | 3       | 2       | 8        |\n"
            "| 4    | D       | 0       | 3       | 2       | 8  ✓     |"
        )

        st.markdown("### Complexity")
        col1, col2 = st.columns(2)
        col1.metric("With Min-Heap", "O((V + E) log V)")
        col2.metric("With Fibonacci Heap", "O(E + V log V)")
        st.markdown(
            "V = vertices, E = edges. The naive array implementation is O(V²), suitable "
            "for dense graphs. **Limitation:** does not work with negative-weight edges "
            "(use Bellman-Ford for that case)."
        )

    # ─── 3. 0/1 Knapsack — Dynamic Programming ────────────────────────────────
    with st.expander("③ 0/1 Knapsack Problem  —  Dynamic Programming"):
        st.markdown("### Strategy")
        st.markdown(
            "**Dynamic Programming.** Given n items each with weight wᵢ and value vᵢ, "
            "and a knapsack of capacity W, choose a subset of items to maximise total "
            "value without exceeding W. Each item is either taken (1) or left (0).\n\n"
            "Build a 2-D table `dp[i][w]` = maximum value using first i items with "
            "capacity w, filling it bottom-up to avoid recomputing sub-problems."
        )

        st.markdown("### Pseudocode")
        st.code(
            """\
01-KNAPSACK(v[], w[], n, W)
  // dp[i][j] = best value with items 1..i and capacity j
  for i = 0 to n: dp[i][0] = 0
  for j = 0 to W: dp[0][j] = 0

  for i = 1 to n:
    for j = 0 to W:
      if w[i] > j:
        dp[i][j] = dp[i-1][j]          // item i doesn't fit
      else:
        dp[i][j] = max(
          dp[i-1][j],                   // skip item i
          v[i] + dp[i-1][j - w[i]]     // take item i
        )

  return dp[n][W]                       // optimal value

// Traceback to find which items were selected:
TRACEBACK(dp, w, n, W)
  j = W
  for i = n downto 1:
    if dp[i][j] != dp[i-1][j]:
      print "Take item", i
      j = j - w[i]""",
            language="text",
        )

        st.markdown("### Step-by-step Trace")
        st.markdown(
            "Items: {A: w=2,v=3}, {B: w=3,v=4}, {C: w=4,v=5}. Capacity W=5.\n\n"
            "| i\\w  | 0 | 1 | 2 | 3 | 4 | 5 |\n"
            "|-------|---|---|---|---|---|---|\n"
            "| 0 (–) | 0 | 0 | 0 | 0 | 0 | 0 |\n"
            "| 1 (A) | 0 | 0 | 3 | 3 | 3 | 3 |\n"
            "| 2 (B) | 0 | 0 | 3 | 4 | 4 | 7 |\n"
            "| 3 (C) | 0 | 0 | 3 | 4 | 5 | 7 |\n\n"
            "Optimal value = **7** (take A + B). Traceback confirms items A and B."
        )

        st.markdown("### Complexity")
        col1, col2 = st.columns(2)
        col1.metric("Time", "O(n × W)")
        col2.metric("Space", "O(n × W)")
        st.markdown(
            "This is a **pseudo-polynomial** algorithm — polynomial in n and W, "
            "but W can be exponential in the number of input bits. The problem is "
            "NP-Hard; no known polynomial algorithm exists (0/1 knapsack is NP-complete)."
        )

    # ─── 4. Breadth-First Search ──────────────────────────────────────────────
    with st.expander("④ Breadth-First Search (BFS)  —  Decrease & Conquer"):
        st.markdown("### Strategy")
        st.markdown(
            "**Decrease and Conquer (graph traversal).** Explores a graph layer by "
            "layer from a source vertex s, visiting all vertices at distance k before "
            "any vertex at distance k+1. Uses a **FIFO queue** to process vertices in "
            "order of discovery. Applications: shortest path in unweighted graphs, "
            "level-order traversal, connectivity, bipartiteness testing."
        )

        st.markdown("### Pseudocode")
        st.code(
            """\
BFS(G, s)
  for each vertex u ≠ s:
    colour[u] = WHITE       // undiscovered
    dist[u]   = ∞
    parent[u] = NIL

  colour[s] = GREY          // discovered, not finished
  dist[s]   = 0
  parent[s] = NIL
  Q = empty queue
  ENQUEUE(Q, s)

  while Q not empty:
    u = DEQUEUE(Q)
    for each v in Adj[u]:
      if colour[v] == WHITE:
        colour[v] = GREY
        dist[v]   = dist[u] + 1
        parent[v] = u
        ENQUEUE(Q, v)
    colour[u] = BLACK       // fully processed""",
            language="text",
        )

        st.markdown("### Step-by-step Trace")
        st.markdown(
            "Graph: A–B, A–C, B–D, C–D, D–E. Source = A.\n\n"
            "| Step | Queue | Visited | Notes |\n"
            "|------|-------|---------|-------|\n"
            "| 0    | [A]   | A       | Enqueue source |\n"
            "| 1    | [B,C] | A,B,C   | Process A → enqueue neighbours |\n"
            "| 2    | [C,D] | A,B,C,D | Process B → D not yet seen |\n"
            "| 3    | [D]   | A,B,C,D | Process C → D already grey |\n"
            "| 4    | [E]   | all     | Process D → enqueue E |\n"
            "| 5    | []    | all     | Process E → done |\n\n"
            "BFS tree gives shortest distances: dist[E] = 3 (A→B→D→E or A→C→D→E)."
        )

        st.markdown("### Complexity")
        col1, col2 = st.columns(2)
        col1.metric("Time", "O(V + E)")
        col2.metric("Space", "O(V)")
        st.markdown(
            "Each vertex is enqueued and dequeued exactly once → O(V). "
            "Each adjacency list is scanned once → O(E). Total: **O(V + E)**. "
            "For dense graphs where E ≈ V², this becomes O(V²)."
        )

    # ─── 5. N-Queens — Backtracking ───────────────────────────────────────────
    with st.expander("⑤ N-Queens Problem  —  Backtracking"):
        st.markdown("### Strategy")
        st.markdown(
            "**Backtracking.** Place N queens on an N×N chessboard so that no two "
            "queens attack each other (same row, column, or diagonal). Build a solution "
            "incrementally one queen per column; **backtrack** as soon as the current "
            "partial placement violates a constraint, pruning the entire subtree below "
            "that decision."
        )

        st.markdown("### Pseudocode")
        st.code(
            """\
N-QUEENS(board, col, n)
  if col == n:
    PRINT-SOLUTION(board)    // all queens placed
    return

  for row = 0 to n-1:
    if IS-SAFE(board, row, col, n):
      board[col] = row       // place queen at (row, col)
      N-QUEENS(board, col+1, n)
      board[col] = -1        // remove queen (backtrack)

IS-SAFE(board, row, col, n)
  for c = 0 to col-1:
    r = board[c]
    if r == row:                     return False  // same row
    if abs(r - row) == abs(c - col): return False  // diagonal
  return True

// Entry call:
board = array of -1, size n
N-QUEENS(board, 0, n)""",
            language="text",
        )

        st.markdown("### Step-by-step Trace (N = 4)")
        st.markdown(
            "Columns left to right; number = row where queen is placed.\n\n"
            "```\n"
            "col=0: try row 0  → place\n"
            "col=1: try row 0  → same row — skip\n"
            "       try row 1  → diagonal (0,0)→(1,1) — skip\n"
            "       try row 2  → safe → place\n"
            "col=2: try row 0  → diagonal — skip\n"
            "       try row 1  → safe → place\n"
            "col=3: try row 0,1,2,3 — all attacked → BACKTRACK\n"
            "col=2: try row 3  → safe → place\n"
            "col=3: try row 1  → safe → SOLUTION: [0, 2, 3, 1]\n"
            "```\n\n"
            "Solution on 4×4 board:\n"
            "```\n"
            ". Q . .\n"
            ". . . Q\n"
            "Q . . .\n"
            ". . Q .\n"
            "```"
        )

        st.markdown("### Complexity")
        col1, col2 = st.columns(2)
        col1.metric("Worst Case", "O(N!)")
        col2.metric("With Pruning", "≈ O(N!/ heavy pruning)")
        st.markdown(
            "Naïvely there are N^N placements; backtracking prunes this to at most N! "
            "by never revisiting failed branches. For N=8, only 92 solutions exist out "
            "of 4,426,165,368 naive possibilities — pruning is extremely effective. "
            "**Key insight:** backtracking is complete (finds all solutions) and sound "
            "(never outputs invalid solutions), but may still be exponential in the worst case."
        )

    # ─── Summary table ────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Quick Reference")
    st.markdown(
        "| Algorithm | Strategy | Time | Space | Stable? |\n"
        "|-----------|----------|------|-------|---------|\n"
        "| Merge Sort | Divide & Conquer | O(n log n) | O(n) | ✅ Yes |\n"
        "| Dijkstra | Greedy | O((V+E) log V) | O(V) | N/A |\n"
        "| 0/1 Knapsack | Dynamic Programming | O(nW) | O(nW) | N/A |\n"
        "| BFS | Decrease & Conquer | O(V+E) | O(V) | N/A |\n"
        "| N-Queens | Backtracking | O(N!) | O(N) | N/A |"
    )
