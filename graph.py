import random
import heapq
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Set, Iterable, Any
import bisect
import math
import time

INF = 10**18


# ============================================================
# Module 1: Random connected graph construction (int edges) + int weights + pairing
# ============================================================

def build_random_connected_graph_int(
    n: int,
    m: int,
    min_weight: int,
    max_weight: int,
    min_edge_len: int,
    max_edge_len: int,
    seed: Optional[int] = None,
) -> Tuple[List[Tuple[int, int, int]], List[List[Tuple[int, int]]], List[int], List[Tuple[int, int]]]:
    """
    Build a RANDOM CONNECTED UNDIRECTED graph with integer weights & integer edge lengths.

    Return:
      edges: List[(u, v, length)]   # undirected edges, unique, u < v
      adj: adjacency list           # adj[u] = list of (v, length)
      w: vertex weights             # w[u] int
      pairs: vertex pairing list    # list of pairs (a, b), each vertex appears exactly once

    Construction:
      1) Make a random spanning tree (n-1 edges) to ensure connectivity.
      2) Add random extra edges until total edges = m.
         - Avoid self-loops and duplicates.
      3) If n is odd, add a dummy vertex (weight 0) connected to 0 with length 0 so we can pair.

    Time complexity:
      - spanning tree edges: O(n)
      - adding (m-(n-1)) edges: expected O(m) with hash set
      - adjacency build: O(m)
      - pairing shuffle: O(n)
    Total: O(m + n)
    """
    assert n >= 2
    assert m >= n - 1, "Need m >= n-1 to keep connected"

    rng = random.Random(seed)

    # vertex weights: O(n)
    w = [rng.randint(min_weight, max_weight) for _ in range(n)]

    # build spanning tree first: O(n)
    edge_set: Set[Tuple[int, int]] = set()
    edges: List[Tuple[int, int, int]] = []

    for i in range(1, n):
        p = rng.randint(0, i - 1)
        u, v = (p, i) if p < i else (i, p)
        if (u, v) in edge_set:
            # extremely unlikely for spanning tree generation, but safe-guard
            continue
        edge_set.add((u, v))
        L = rng.randint(min_edge_len, max_edge_len)
        edges.append((u, v, L))

    # add extra edges: expected O(m)
    while len(edges) < m:
        a = rng.randrange(n)
        b = rng.randrange(n)
        if a == b:
            continue
        u, v = (a, b) if a < b else (b, a)
        if (u, v) in edge_set:
            continue
        edge_set.add((u, v))
        L = rng.randint(min_edge_len, max_edge_len)
        edges.append((u, v, L))

    # if n is odd, add dummy vertex: O(1)
    if n % 2 == 1:
        dummy = n
        w.append(0)
        # connect dummy-0 with length 0: add 1 edge
        edges.append((0, dummy, 0))
        n += 1

    # build adjacency: O(m)
    adj: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, L in edges:
        adj[u].append((v, L))
        adj[v].append((u, L))

    # pairing: O(n)
    verts = list(range(n))
    rng.shuffle(verts)
    pairs = [(verts[i], verts[i + 1]) for i in range(0, n, 2)]

    return edges, adj, w, pairs


# ============================================================
# Module 2: All-pairs shortest paths (Dijkstra from each vertex)
# ============================================================

def dijkstra_all_sources(adj: List[List[Tuple[int, int]]]) -> List[List[float]]:
    """
    Compute dist matrix dist[s][v] using Dijkstra from each source.

    Time complexity:
      - One Dijkstra: O(m log n) with binary heap
      - Run n times: O(n * m log n)

    Note:
      Paper often assumes the distance matrix is given; we compute it here.
    """
    n = len(adj)
    dist_mat: List[List[float]] = []
    for s in range(n):  # O(n) sources
        dist = [INF] * n
        dist[s] = 0.0
        pq = [(0.0, s)]
        while pq:  # each edge relax => total O(m log n)
            d, u = heapq.heappop(pq)
            if d != dist[u]:
                continue
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        dist_mat.append(dist)
    return dist_mat


# ============================================================
# Module 3: Geometry objects for Lemma 2 local test (Rectangles in box B)
# ============================================================

@dataclass(frozen=True)
class Rect:
    """
    Axis-parallel rectangle inside B = [0,Lx] x [0,Ly]
    Stored as closed ranges [x1,x2] x [y1,y2] (float allowed).
    In the paper these are "two-sided rectangles / quadrants" sharing a corner with B.
    """
    x1: float
    x2: float
    y1: float
    y2: float


@dataclass
class CenterOnEdge:
    """
    Center point located on an edge (u -- v) of length L at offset t from u toward v.
    """
    edge: Tuple[int, int]   # (u, v) orientation matters for offset
    edge_len: int
    offset_from_u: float    # in [0, edge_len]


# ============================================================
# Module 4: Segment Tree (range add, global min query) - matches Lemma 3 requirement
# ============================================================


class SegTreeMinAdd:
    """
    Segment tree for range add + global min query.

    Paper reference (BichromaticTwoCenter.pdf, Section 3.1, sweep algorithm):
      The paper maintains a balanced binary search tree \\Gamma over the y-axis.
      Each leaf corresponds to an elementary y-interval induced by the sorted
      endpoint sequence Y, and stores an attribute \\eta equal to the number of
      complement segments l_i that cover that y-range.

      Updates are “range-addition operations” (+1 / -1) on \\eta for all leaves whose
      keys fall in the y-range of a complement segment. A global minimum query on
      \\Gamma determines whether there exists a y not covered by any complement
      segment (min == 0), which by Observation 3 implies the existence of a
      piercing point (x,y).

    FIXED BUG:
      We only care about the first `size` leaves (0..size-1).
      The internal tree pads to self.n = power-of-two >= size, creating extra leaves.
      Those extra leaves must be initialized to +INF so they never become global minimum.

    Supported:
      - range_add(l, r, delta): add delta to [l, r] inclusive, but clipped to valid leaves
      - min_query(): global minimum over valid leaves only
      - find_any_min_pos(): find a position in [0, size-1] that achieves the min

    Complexity:
      - range_add: O(log size)
      - min_query: O(1)
      - find_any_min_pos: O(log size)
    """

    def __init__(self, size: int):
        assert size >= 1, "Segment tree size must be >= 1 (need at least one y-interval)"
        self.size = size  # number of VALID leaves

        # self.n is the padded power-of-two leaf count
        self.n = 1
        while self.n < size:  # O(log size)
            self.n *= 2

        self.minv = [0] * (2 * self.n)
        self.lazy = [0] * (2 * self.n)

        # --------- KEY FIX ----------
        # Initialize leaves:
        #   - valid leaves [0..size-1] start at 0
        #   - invalid leaves [size..n-1] start at +INF
        #
        # This ensures invalid leaves NEVER contribute to global min.
        for i in range(self.n):  # O(n) <= O(2*size)
            leaf_idx = self.n + i
            if i < self.size:
                self.minv[leaf_idx] = 0
            else:
                self.minv[leaf_idx] = INF

        # Build internal nodes: O(n)
        for idx in range(self.n - 1, 0, -1):
            self.minv[idx] = min(self.minv[idx * 2], self.minv[idx * 2 + 1])

    def _push(self, idx: int) -> None:
        """Push lazy tag to children. O(1)."""
        if self.lazy[idx] != 0:
            val = self.lazy[idx]
            li = idx * 2
            ri = idx * 2 + 1
            self.minv[li] += val
            self.lazy[li] += val
            self.minv[ri] += val
            self.lazy[ri] += val
            self.lazy[idx] = 0

    def range_add(self, l: int, r: int, delta: int) -> None:
        """
        Add delta to all VALID leaves in [l, r] inclusive.

        IMPORTANT:
          We clip the update range into [0, size-1].
          So we never touch invalid leaves.

        Complexity: O(log size)
        """
        if l > r:
            return

        # clip to valid range
        l = max(l, 0)
        r = min(r, self.size - 1)
        if l > r:
            return

        def rec(idx: int, nl: int, nr: int) -> None:
            if r < nl or nr < l:
                return
            if l <= nl and nr <= r:
                self.minv[idx] += delta
                self.lazy[idx] += delta
                return
            self._push(idx)
            mid = (nl + nr) // 2
            rec(idx * 2, nl, mid)
            rec(idx * 2 + 1, mid + 1, nr)
            self.minv[idx] = min(self.minv[idx * 2], self.minv[idx * 2 + 1])

        # We recurse only over [0, size-1] (valid leaves), NOT [0, n-1]
        rec(1, 0, self.size - 1)

    def min_query(self) -> int:
        """
        Return global min over VALID leaves only.

        Because we built tree on valid range only in range_add recursion,
        and invalid leaves are +INF, this is safe.

        Complexity: O(1)
        """
        return self.minv[1]

    def find_any_min_pos(self) -> Optional[int]:
        """
        Find a VALID index i in [0, size-1] such that leaf i achieves global min.

        Complexity: O(log size)
        """
        target = self.minv[1]
        idx = 1
        nl, nr = 0, self.size - 1  # search only valid leaf range

        while nl != nr:
            self._push(idx)
            mid = (nl + nr) // 2
            left = idx * 2
            right = idx * 2 + 1

            # Note: left/right nodes here correspond to partitions of [nl,nr]
            # because our recursion bounds are [0,size-1], not [0,n-1].
            if self.minv[left] == target:
                idx = left
                nr = mid
            else:
                idx = right
                nl = mid + 1

        return nl



# ============================================================
# Module 5: Lemma 2 (Graph feasibility test)
# ============================================================

class GraphFeasibleLemma2:
    """
    Implements Lemma 2 feasibility test on general graphs.

    Given λ:
      decide if there exist two points q1, q2 on the graph (points on edges)
      s.t. by assigning each pair's two vertices to different centers,
      the max weighted distance <= λ.

    High-level complexity (per λ):
      - Enumerate all ordered edge pairs (e1,e2): O(m^2)
      - For each pair do local test (Lemma 4 geometric piercing): O(n log n)
      => Total O(m^2 * n log n)  (Lemma 2)

    Preprocessing:
      - dist matrix by n Dijkstras: O(n * m log n)

    ---------------------------------------------------------------------------
    Paper-to-code mapping (BichromaticTwoCenter.pdf, Section 3.1 “Proof of Lemma 2”)
    ---------------------------------------------------------------------------
    Lemma 2 reduces the *global* feasibility test for a given \\lambda to O(m^2)
    *local feasibility tests* over ordered edge pairs (e1,e2). This class mirrors
    that structure:

      feasible(\\lambda):
        for each ordered (e1,e2) in E x E:
          if local_test_edge_pair(e1,e2,\\lambda) succeeds -> feasible

    For a fixed ordered edge pair (e1,e2), the paper defines a box
      B = [0, |e1|] x [0, |e2|]
    where a point (x,y) corresponds to choosing:
      q1 at offset x along e1 (from its chosen orientation u->v), and
      q2 at offset y along e2.

    (A) Feasible intervals on one edge (paper: I1(e, v) and I2(e, v))
        ------------------------------------------------------------
        For a vertex v and an edge e=(a,b) of length L, the constraint
            w(v) * d(v, q) <= \\lambda
        induces on e a union of up to two intervals, each containing one endpoint
        of e (this is exactly the “two feasible intervals” described around Fig. 2).
        In code this is:
          feasible_intervals_on_edge(v, e, \\lambda)
        which returns up to two intervals:
          - an interval that contains endpoint a (x=0), and
          - an interval that contains endpoint b (x=L).

    (B) Rectangle sets Ui for each pair Pi=(vi,ui)
        ------------------------------------------
        For a pair Pi=(a,b), there are two possible bichromatic assignments:
          1) a -> q1 on e1 and b -> q2 on e2
          2) b -> q1 on e1 and a -> q2 on e2
        Each assignment is an intersection of:
          - a “vertical slab” in B induced by feasible intervals on e1, and
          - a “horizontal slab” in B induced by feasible intervals on e2,
        producing O(1) disjoint axis-parallel rectangles in B that each share a
        corner with B (paper Fig. 2(a)(b)).
        In code this construction is:
          build_rectangles_for_pair(a,b,e1,e2,\\lambda)
        and Ui is represented as a small list of Rect objects (<= 8).

    (C) Local feasibility == geometric piercing problem (paper: Observation 3/4)
        ----------------------------------------------------------------------
        Let Ui be the rectangle set for Pi. The local test asks whether there
        exists a point (x,y) in B that pierces at least one rectangle in each Ui.

        The paper solves this by sweeping a vertical line x = x_j across B.
        For each Ui, intersect Ui with the sweep segment Sj = {x_j} x [0,|e2|].
        Because rectangles are “two-sided” (touching the boundary), Ui ∩ Sj is
        a union of up to two end-segments (touching y=0 and/or y=|e2|). Therefore
        the complement li = Sj \ (Ui ∩ Sj) is at most one segment (or empty).

        Observation 3 in the paper states that:
          - if \cup_i li covers all of Sj, then no point on Sj pierces all Ui;
          - otherwise, an endpoint of some li is a valid piercing y.
        The sweeping algorithm maintains a data structure \\Gamma over y-intervals
        counting how many complements li cover each y. If the minimum count is 0,
        then some y is uncovered by all complements, hence that (x,y) pierces all Ui.

        In code, this is implemented by:
          - complement_interval_on_vertical(Ui, x, Ly)
            computes li on Sj in O(1) because Ui has O(1) rectangles.
          - local_test_edge_pair(e1,e2,\\lambda)
            performs the sweep with a segment tree (SegTreeMinAdd) that supports:
              range_add on y-interval indices (insert/remove complement segments)
              global min query (detect uncovered y)

    (D) Complexity accounting (matches Lemma 2)
        --------------------------------------
        For each ordered (e1,e2): local_test_edge_pair runs in O(n log n)
        (k=n/2 sets, O(n) events, each update O(log n)). Enumerating O(m^2)
        edge pairs yields O(m^2 * n log n) per \\lambda, as stated in Lemma 2.
    """

    def __init__(self, edges: List[Tuple[int, int, int]], adj: List[List[Tuple[int, int]]], w: List[int], pairs: List[Tuple[int, int]]):
        self.edges = edges
        self.adj = adj
        self.w = w
        self.pairs = pairs
        self.n = len(adj)
        self.m = len(edges)

        # Precompute all-pairs shortest path distances: O(n*m log n)
        self.dist = dijkstra_all_sources(adj)

    # -------------------------
    # Distance from vertex to point on an edge
    # -------------------------

    def dist_v_to_point_on_edge(self, vtx: int, e: Tuple[int, int, int], x_from_u: float) -> float:
        """
        Edge e=(u,v,L). Point is at distance x from u toward v (0<=x<=L).
        Distance:
          d(vtx, point) = min( dist[vtx][u] + x, dist[vtx][v] + (L-x) )

        Complexity: O(1)
        """
        u, v, L = e
        return min(self.dist[vtx][u] + x_from_u, self.dist[vtx][v] + (L - x_from_u))

    # -------------------------
    # Feasible intervals on an edge for vertex p (paper: I1 includes u, I2 includes v)
    # -------------------------

    def feasible_intervals_on_edge(self, vtx: int, e: Tuple[int, int, int], lam: float) -> List[Tuple[float, float]]:
        """
        Paper reference:
          - Section 3.1 (Proof of Lemma 2), discussion around Fig. 2.
          - The paper denotes two feasible intervals on an edge e for a vertex v as
              I1(e, v) and I2(e, v), where I1 contains one endpoint of e and I2 contains
            the other endpoint.

        What we compute here:
          Fix an undirected edge e=(u,v) of length L and choose an orientation u -> v.
          Parameterize a point q on e by a scalar x in [0, L], where x is the distance
          from u to q along the edge.

          The graph distance from a vertex p to q is:
            d(p, q) = min( dist[p][u] + x,
                           dist[p][v] + (L - x) )

          The feasibility constraint used by Lemma 2 is:
            w(p) * d(p, q) <= lam.

          Because d(p,q) is the minimum of two linear functions in x, the feasible
          set on the edge is a union of at most two intervals, each anchored at an
          endpoint (this is why the paper only needs I1 and I2).

        Closed-form derivation (same as in the paper, written with code variables):
          Let R = lam / w(p) (the allowed *unweighted* radius for p).
          1) Interval I1 that contains u (x=0):
               dist[p][u] + x <= R
            => x <= R - dist[p][u]
            => I1 = [0, min(L, R - dist[p][u])]  if R >= dist[p][u]

          2) Interval I2 that contains v (x=L):
               dist[p][v] + (L - x) <= R
            => x >= dist[p][v] + L - R
            => I2 = [max(0, dist[p][v] + L - R), L]  if dist[p][v] + L - R <= L

        Implementation note:
          - We return up to two intervals (possibly overlapping). Downstream code keeps
            them separate; the total number of produced rectangles per pair remains O(1).

        Complexity: O(1)
        """
        wt = self.w[vtx]
        if wt == 0:
            # dummy vertex can be always feasible
            return [(0.0, float(e[2]))]

        u, v, L = e
        R = lam / wt
        du = self.dist[vtx][u]
        dv = self.dist[vtx][v]

        intervals: List[Tuple[float, float]] = []

        # I1(e, vtx) in the paper: the feasible interval that contains u (x=0).
        # Time: O(1)
        t1 = R - du
        if t1 >= 0.0:
            intervals.append((0.0, float(min(L, t1))))

        # I2(e, vtx) in the paper: the feasible interval that contains v (x=L).
        # Time: O(1)
        t2 = dv + L - R
        if t2 <= L:
            intervals.append((float(max(0.0, t2)), float(L)))

        # Possibly overlaps; we keep them separate (still O(1) size).
        # Caller uses Cartesian products, so O(1) rectangles per set.
        return intervals

    # -------------------------
    # Build Ui (rectangles) for a pair Pi=(a,b) w.r.t. two chosen edges e1,e2
    # -------------------------

    def build_rectangles_for_pair(self, a: int, b: int, e1: Tuple[int, int, int], e2: Tuple[int, int, int], lam: float) -> List[Rect]:
        """
        Paper reference:
          - Section 3.1 (Proof of Lemma 2), Fig. 2.
          - For a fixed ordered edge pair (e1,e2), the paper works in the box
              B = [0,|e1|] x [0,|e2|]
            and maps a candidate center pair (q1 on e1, q2 on e2) to a point
              (x(q1), y(q2)) in B.

        What Ui means in the paper:
          For each bichromatic pair Pi=(a,b), define Ui as the set of points (x,y) in B
          such that Pi can be satisfied under radius lam by assigning one endpoint to q1
          and the other to q2.

          There are two assignments (paper explicitly considers both):
            Assignment A: a -> q1(on e1),  b -> q2(on e2)
            Assignment B: b -> q1(on e1),  a -> q2(on e2)

          For Assignment A:
            - a is feasible for q1 iff x lies inside one of a's feasible intervals on e1
              (paper: vertical slabs that contain I1(e1,a) and I2(e1,a)).
            - b is feasible for q2 iff y lies inside one of b's feasible intervals on e2
              (paper: horizontal slabs that contain I1(e2,b) and I2(e2,b)).

            Taking the Cartesian product of a-interval(s) on e1 and b-interval(s) on e2
            yields up to 2*2 = 4 disjoint axis-parallel rectangles in B. These rectangles
            are exactly the “two-sided intersection rectangles” shown in Fig. 2(a).

          For Assignment B we swap the roles (Fig. 2(b)), producing another <= 4 rectangles.

        Representation in code:
          - We materialize Ui as a small list of Rect objects (each rectangle is a closed
            box [x1,x2] x [y1,y2] inside B).
          - Because each vertex contributes at most 2 intervals per edge, Ui has at most
            8 rectangles total.

        Complexity:
          O(1) per pair, since it is constant-size Cartesian products of constant-size
          interval lists.
        """
        L1 = float(e1[2])
        L2 = float(e2[2])

        rects: List[Rect] = []

        # Assignment A
        xs = self.feasible_intervals_on_edge(a, e1, lam)
        ys = self.feasible_intervals_on_edge(b, e2, lam)
        for x1, x2 in xs:
            for y1, y2 in ys:
                # ensure within box
                rects.append(Rect(max(0.0, x1), min(L1, x2), max(0.0, y1), min(L2, y2)))

        # Assignment B
        xs2 = self.feasible_intervals_on_edge(b, e1, lam)
        ys2 = self.feasible_intervals_on_edge(a, e2, lam)
        for x1, x2 in xs2:
            for y1, y2 in ys2:
                rects.append(Rect(max(0.0, x1), min(L1, x2), max(0.0, y1), min(L2, y2)))

        # If rects is empty, then Pi cannot be satisfied for these edges (local infeasible).
        return rects

    # -------------------------
    # For a set Ui (union of rectangles), compute complement interval on vertical line x
    # -------------------------

    @staticmethod
    def complement_interval_on_vertical(
        rects: List[Rect],
        x: float,
        Ly: float
    ) -> Optional[Tuple[float, float]]:
        """
        Paper reference:
          - Section 3.1, Observation 3 and the discussion around Fig. 3.
          - For a fixed x = x_j, the paper defines the sweep segment
              S_j = {x_j} x [0, |e2|]
            and, for each rectangle-set Ui, defines li as the complement segment of
            Ui ∩ S_j w.r.t. S_j.

        Why the complement is at most one segment (paper’s key structural property):
          In our construction, Ui is a union of “two-sided” rectangles that each share
          a corner with the box B = [0,Lx] x [0,Ly] (see Fig. 2). Consequently, for a
          fixed vertical line x=x_j, Ui ∩ S_j can only occupy:
            - a bottom end-segment adjacent to y=0 (coming from rectangles touching y=0)
            - and/or a top end-segment adjacent to y=Ly (coming from rectangles touching y=Ly)
          Therefore, Ui ∩ S_j is the union of up to two end-segments, and its complement
          li is either empty, the whole S_j, or a single interval between the two ends.

        Given Ui as union of rectangles (quadrants sharing corners with box),
        intersect with vertical segment Sj = {x} x [0,Ly].

        The intersection of Ui with Sj is union of up to two end segments touching y=0 and/or y=Ly.
        Therefore its complement on Sj is at most one segment.

        We compute:
          bottom coverage: [0, bottom] where bottom = max rect.y2 among active rectangles with y1==0
          top coverage:    [top, Ly] where top = min rect.y1 among active rectangles with y2==Ly

        Then complement:
          - if both exist and bottom >= top: None
          - else complement is [bottom, top] (or half to Ly/0 if only one exists)
          - if none exist: complement is [0, Ly] (no rectangle active)

        Complexity: O(#rects) = O(1) because Ui has O(1) rectangles.

        Practical note on open/closed boundaries:
          The paper treats some boundaries as open to avoid degeneracy (e.g., when a
          vertical line hits a rectangle boundary). This implementation uses closed
          comparisons with a small epsilon when checking y1==0 or y2==Ly. For timing
          experiments and random instances, this is sufficient and keeps the code
          simple. If we need exact symbolic handling of open boundaries, we can
          replace the comparisons with a robust event ordering.
        """
        bottom = -INF  # far below 0 means none
        top = INF      # far above Ly means none

        for r in rects:  # O(1)
            if r.x1 <= x <= r.x2:
                # bottom quadrant rectangles have y1=0
                if abs(r.y1 - 0.0) < 1e-12:
                    bottom = max(bottom, r.y2)
                # top quadrant rectangles have y2=Ly
                if abs(r.y2 - Ly) < 1e-12:
                    top = min(top, r.y1)

        has_bottom = bottom > -INF/2
        has_top = top < INF/2

        if not has_bottom and not has_top:
            # Ui misses Sj entirely -> complement is whole segment
            return (0.0, Ly)

        if has_bottom and has_top:
            if bottom >= top:
                return None
            return (max(0.0, bottom), min(Ly, top))

        if has_bottom:
            if bottom >= Ly:
                return None
            return (max(0.0, bottom), Ly)

        # has_top only
        if top <= 0.0:
            return None
        return (0.0, min(Ly, top))

    # -------------------------
    # Local feasibility test for a fixed edge pair (e1,e2): Lemma 4 piercing in O(n log n)
    # -------------------------

    def local_test_edge_pair(
        self,
        e1: Tuple[int, int, int],
        e2: Tuple[int, int, int],
        lam: float
    ) -> Optional[Tuple[float, float, List[List[Rect]]]]:
        """
        Paper reference:
          - Section 3.1 (Proof of Lemma 2), especially the “Preprocessing” and
            “Sweep algorithm” paragraphs.
          - Observation 3/4 (paper) are the correctness backbone for the sweep.

        Goal (paper’s “local feasibility test” for a fixed ordered edge pair (e1,e2)):
          Decide whether there exist q1 ∈ e1 and q2 ∈ e2 such that
              max_i phi_i(q1,q2) <= lam,
          i.e., every bichromatic pair Pi can assign one vertex to q1 and the other
          to q2 with weighted distance <= lam.

        Reduction to geometric piercing (paper):
          1) Build, for each pair Pi, a rectangle-set Ui ⊆ B (Module: build_rectangles_for_pair).
          2) Ask whether there exists a point (x,y) in B that pierces at least one
             rectangle in every Ui.

        Sweep-line algorithm (paper’s implementation idea):
          - Let X be the sorted x-coordinates of all vertical sides of rectangles in U.
            The paper sweeps vertical lines x = x_j for x_j ∈ X.
          - For each x_j, define the sweep segment S_j = {x_j} x [0,Ly].
          - For each Ui, compute li = S_j \ (Ui ∩ S_j), the complement interval (Module:
            complement_interval_on_vertical).
          - Maintain a structure Γ over elementary y-intervals induced by the endpoints
            of complement segments (paper’s Y sequence). Γ stores at each y-interval how
            many complement segments cover it.

          Observation 3 (paper) implies:
            *If the minimum value in Γ is 0*, then there is a y on S_j that is in no
            complement segment, hence (x_j, y) pierces all Ui → local feasibility.

        What this code does (faithful but slightly simplified bookkeeping):
          - We build X and Y directly as the unique coordinates of rectangle boundaries.
          - Instead of explicitly keeping I_in and I_out lists from the paper, we use
            event_map[x] = {t | Ui may change at x}, i.e., the set indices whose rectangles
            have a vertical boundary at x. At each event x we recompute li for those Ui
            and update Γ via range_add.
          - Γ is implemented by SegTreeMinAdd on the (M-1) elementary y-intervals
            [Y[i], Y[i+1]].

        Returns if feasible:
          (x, y, U_sets) where (x,y) is a piercing point in B, and U_sets is the per-pair
          rectangle list (useful for debugging and for assignment recovery).

        Complexity per edge pair (matches the paper’s O(n log n) claim for local test):
          - Build all Ui: k=|P|=n/2 sets, each O(1) rectangles -> O(n)
          - Build X and Y (sort unique endpoints): O(n log n)
          - Sweep: total distinct event x’s is O(n); total set updates is O(n);
            each update does O(1) segment-tree range_add operations -> O(log n) each.
          => Total O(n log n)
        """
        Lx = float(e1[2])
        Ly = float(e2[2])

        k = len(self.pairs)
        U_sets: List[List[Rect]] = []

        # (1) Build Ui for all pairs: O(n)
        for (a, b) in self.pairs:
            rects = self.build_rectangles_for_pair(a, b, e1, e2, lam)  # O(1)
            if len(rects) == 0:
                return None  # this edge-pair cannot satisfy this Pi
            U_sets.append(rects)

        # (2) Build the sweep coordinate sets X and Y (paper “Preprocessing”): O(n log n)
        #
        # Paper notation:
        #   - X: sorted x-coordinates of endpoints of complement segments / rectangle sides.
        #   - Y: sorted y-coordinates of endpoints of complement segments.
        #
        # In our implementation we build X and Y from all rectangle boundaries of U:
        #   - every vertical side contributes an x-event
        #   - every horizontal side contributes a y-endpoint
        # This is sufficient because li(x) can only change when crossing a vertical
        # rectangle boundary.
        x_coords = [0.0, Lx]
        y_coords = [0.0, Ly]

        # event_map[x] = set of indices t whose rectangle set Ui may change at x.
        #
        # Relation to paper’s I_in and I_out:
        #   The paper precomputes, for each x_j in X, the index lists I_in[j] and I_out[j]
        #   of rectangle sets that begin or end at x=x_j. Those lists are used to update Γ
        #   incrementally.
        #
        #   Here we do a simpler (but still O(n log n) total) update rule:
        #     - whenever x hits ANY vertical side of any rectangle of Ui, we recompute li
        #       for that Ui at this x and update Γ by removing old li and inserting new li.
        #   This merges I_in and I_out into one event set per x.
        #
        # Total inserted (x,t) events remains O(n) because each Ui has O(1) rectangles.
        event_map: Dict[float, Set[int]] = {}

        def add_event(xv: float, t: int) -> None:
            if xv not in event_map:
                event_map[xv] = set()
            event_map[xv].add(t)

        for t, rects in enumerate(U_sets):  # O(n)
            for r in rects:  # O(1)
                x_coords.append(r.x1)
                x_coords.append(r.x2)
                y_coords.append(r.y1)
                y_coords.append(r.y2)

                add_event(r.x1, t)
                add_event(r.x2, t)

        x_coords = sorted(set(x_coords))  # O(n log n)
        y_coords = sorted(set(y_coords))  # O(n log n)

        if len(y_coords) < 2:
            # degenerate box in y (Ly=0); then only y=0 exists
            # We can directly test at y=0 by checking each Ui has intersection there.
            # In random graphs Ly likely > 0; keep safe.
            y_coords = [0.0, Ly]

        # (3) Build Γ on elementary y-intervals (paper: balanced binary search tree Γ):
        #
        # Paper’s Γ stores an attribute η over y (conceptually continuous) representing
        # how many complement segments cover that y. We discretize y using Y endpoints:
        #   leaves i represent the elementary interval [Y[i], Y[i+1]].
        #
        # If we add +1 to all leaves whose intervals lie inside li, then:
        #   Γ.min == 0  <=>  there exists an elementary interval not covered by any li
        #                   <=> there exists y that pierces all Ui (Observation 3).
        #
        # Size of Γ is M-1 where M = |Y|.
        M = len(y_coords)
        segN = M - 1
        st = SegTreeMinAdd(segN)

        # Helper: apply range add for complement interval [low, high]
        def apply_complement(low: float, high: float, delta: int) -> None:
            """
            Insert/remove one complement segment li into Γ.

            Paper operation:
              “perform a range-addition operation on Γ to add 1 to every leaf whose key
               is in the y-coordinate range of li”.

            Discretization in code:
              - Leaves i correspond to the elementary y-interval [Y[i], Y[i+1]].
              - We update leaf i iff its interval is fully contained in [low, high].
                (This is the standard Klee-measure / stabbing discretization and matches
                 the paper’s use of endpoints.)

            Complexity:
              - Two bisections: O(log M)
              - One segment-tree range_add: O(log M)
              => O(log n) overall since M=O(n).
            """
            if high <= low:
                return
            l = bisect.bisect_left(y_coords, low)
            r = bisect.bisect_left(y_coords, high) - 1
            if l <= r:
                st.range_add(l, r, delta)

        # (4) Initialize the sweep at the left boundary (paper: build Γ(x1)): O(n log n)
        #
        # Paper step:
        #   For the first sweep line x=x1, compute li for each Ui and perform a
        #   range-add on Γ over the y-range of li. Then query min(Γ).
        #
        # In code:
        #   We initialize at x0 = min(X) (normally 0.0) by computing li for all Ui
        #   and inserting them into the segment tree.
        current_comp: List[Optional[Tuple[float, float]]] = [None] * k

        x0 = x_coords[0]
        for t in range(k):  # O(n) sets
            comp = self.complement_interval_on_vertical(U_sets[t], x0, Ly)  # O(1)
            current_comp[t] = comp
            if comp is not None:
                apply_complement(comp[0], comp[1], +1)  # O(log n)

        # After building Γ(x0), query its minimum.
        # If min==0, there exists a y not covered by any complement segment, hence
        # (x0, y) pierces all Ui by Observation 3.
        if st.min_query() == 0:
            pos = st.find_any_min_pos()
            if pos is None:
                return None
            y_mid = (y_coords[pos] + y_coords[pos + 1]) / 2.0
            return (x0, y_mid, U_sets)

        # (5) Sweep remaining x events (paper: incrementally maintain Γ(x_j)): O(n log n)
        #
        # For each x_j in X (in increasing order), only O(1) rectangle-sets Ui can
        # change their complement segment li, and the paper updates Γ by processing
        # I_in[j] and I_out[j].
        #
        # We implement the same idea with event_map[x_j]: for each affected Ui index t,
        #   - remove the old complement segment l_t (range_add -1)
        #   - recompute the new complement segment at x_j (O(1))
        #   - insert the new complement segment (range_add +1)
        # Then we query min(Γ) to see whether there exists a piercing point on S_j.
        for j in range(1, len(x_coords)):
            xj = x_coords[j]
            changed_sets = event_map.get(xj, set())

            for t in changed_sets:  # total across sweep O(n)
                oldc = current_comp[t]
                if oldc is not None:
                    apply_complement(oldc[0], oldc[1], -1)  # remove old, O(log n)

                newc = self.complement_interval_on_vertical(U_sets[t], xj, Ly)  # O(1)
                current_comp[t] = newc
                if newc is not None:
                    apply_complement(newc[0], newc[1], +1)  # add new, O(log n)

            if st.min_query() == 0:
                pos = st.find_any_min_pos()  # O(log n)
                if pos is None:
                    return None
                y_mid = (y_coords[pos] + y_coords[pos + 1]) / 2.0
                return (xj, y_mid, U_sets)

        return None

    # -------------------------
    # Recover cover sets (assigned vertices) once we have q1,q2 as points on e1,e2
    # -------------------------

    def recover_cover_sets(
        self,
        e1: Tuple[int, int, int],
        x: float,
        e2: Tuple[int, int, int],
        y: float,
        lam: float
    ) -> Tuple[List[int], List[int]]:
        """
        For each pair (a,b), assign one vertex to q1 and the other to q2 s.t. constraints hold.
        This is exactly the bichromatic requirement.

        We prefer assignments that satisfy <= lam; if both satisfy, pick smaller max cost;
        tie-break: smaller vertex id goes to q1.

        Complexity: O(n) pairs, each O(1) distance => O(n).
        """
        cover1: Set[int] = set()
        cover2: Set[int] = set()

        for a, b in self.pairs:  # O(n)
            da1 = self.dist_v_to_point_on_edge(a, e1, x)
            db1 = self.dist_v_to_point_on_edge(b, e1, x)
            da2 = self.dist_v_to_point_on_edge(a, e2, y)
            db2 = self.dist_v_to_point_on_edge(b, e2, y)

            wa, wb = self.w[a], self.w[b]

            # Assignment A: a->q1(e1), b->q2(e2)
            condA = (wa * da1 <= lam) and (wb * db2 <= lam)
            costA = max(wa * da1, wb * db2)

            # Assignment B: b->q1(e1), a->q2(e2)
            condB = (wb * db1 <= lam) and (wa * da2 <= lam)
            costB = max(wb * db1, wa * da2)

            if condA and not condB:
                cover1.add(a); cover2.add(b)
            elif condB and not condA:
                cover1.add(b); cover2.add(a)
            elif condA and condB:
                if costA < costB:
                    cover1.add(a); cover2.add(b)
                elif costB < costA:
                    cover1.add(b); cover2.add(a)
                else:
                    # tie-break
                    if a <= b:
                        cover1.add(a); cover2.add(b)
                    else:
                        cover1.add(b); cover2.add(a)
            else:
                # Should not happen if local test is correct; numeric edge cases possible.
                # Treat as failure by forcing empty.
                return ([], [])

        return (sorted(cover1), sorted(cover2))

    # -------------------------
    # Main Lemma 2 feasibility test on whole graph
    # -------------------------

    def feasible(self, lam: float, early_stop: bool = True) -> Dict:
        """
        Try all ordered edge pairs (e1, e2). If any local test succeeds, the instance is feasible.

        Complexity per λ (Lemma 2):
          - Enumerate edge pairs: O(m^2)
          - Each local test: O(n log n)
          => O(m^2 * n log n)

        Args:
          lam: radius λ
          early_stop: if True, return immediately on first feasible witness.
                      if False, scan all edge pairs to approximate worst-case timing.

        Returns:
          {
            feasible: bool
            edges, pairs
            q1/q2 and cover_q1/cover_q2 if feasible else None/[]
          }
        """
        base = {
            "edges": self.edges,
            "pairs": self.pairs,
        }

        found: Optional[Dict] = None

        for i in range(self.m):
            e1 = self.edges[i]
            for j in range(self.m):
                e2 = self.edges[j]

                local = self.local_test_edge_pair(e1, e2, lam)  # O(n log n)
                if local is None:
                    continue

                x, y, _U_sets = local

                cover1, cover2 = self.recover_cover_sets(e1, x, e2, y, lam)  # O(n)
                if not cover1 and not cover2:
                    continue

                q1 = {
                    "kind": "edge",
                    "edge": (e1[0], e1[1]),
                    "edge_len": e1[2],
                    "offset_from_u": x,
                    "note": f"q1 on edge ({e1[0]}->{e1[1]}), offset {x} from u={e1[0]} toward v={e1[1]}",
                }
                q2 = {
                    "kind": "edge",
                    "edge": (e2[0], e2[1]),
                    "edge_len": e2[2],
                    "offset_from_u": y,
                    "note": f"q2 on edge ({e2[0]}->{e2[1]}), offset {y} from u={e2[0]} toward v={e2[1]}",
                }

                candidate = {
                    **base,
                    "feasible": True,
                    "q1": q1,
                    "cover_q1": cover1,
                    "q2": q2,
                    "cover_q2": cover2,
                }

                if early_stop:
                    return candidate

                if found is None:
                    found = candidate

        if found is not None:
            return found

        return {
            **base,
            "feasible": False,
            "q1": None,
            "q2": None,
            "cover_q1": [],
            "cover_q2": [],
        }
# ============================================================
# Demo
# ============================================================

def demo():
    # ---- instance generation ----
    n = 1000
    m = 1120 # choose m >= n-1
    min_weight, max_weight = 1, 1
    min_edge_len, max_edge_len = 1, 3
    seed = None

    edges, adj, w, pairs = build_random_connected_graph_int(
        n=n,
        m=m,
        min_weight=min_weight,
        max_weight=max_weight,
        min_edge_len=min_edge_len,
        max_edge_len=max_edge_len,
        seed=seed
    )

   # print("edges(u,v,len) =", edges)
   # print("pairs =", pairs)
   # print("weights =", w)

    tester = GraphFeasibleLemma2(edges, adj, w, pairs)

    for lam in [12, 8]:
        res = tester.feasible(lam)
        print("\n=== Lemma 2 Feasibility Test (Graph) ===")
        print("lambda =", res["lambda"])
        print("feasible =", res["feasible"])
        print("q1 =", res["q1"])
        print("cover_q1 =", res["cover_q1"])
        print("q2 =", res["q2"])
        print("cover_q2 =", res["cover_q2"])
        # edges/pairs always included:
        # print("edges =", res["edges"])
        # print("pairs =", res["pairs"])

# ============================================================
# API
# ============================================================
def api_feasible_test_graph(
    n: int,
    MAX_EDGES: int,
    lam: float,
    min_weight: int,
    max_weight: int,
    min_edge_len: int,
    max_edge_len: int,
    seed: Optional[int] = None,
    repeats: int = 5,
    statistic: str = "median",
    warmup: int = 1,
    early_stop: bool = False,
) -> Dict[str, Any]:
    """
    Graph feasibility test API wrapper (Lemma 2).

    This function measures ONLY the runtime of tester.feasible(lam, early_stop=...)
    (expected O(m^2 * n log n) per λ). Instance generation + preprocessing (dist matrix)
    are excluded from timing.

    Args:
      n: number of vertices (will be rounded up to even if needed)
      MAX_EDGES: total edges m (must satisfy n-1 <= m <= n(n-1)/2)
      seed: deterministic instance seed (recommended)
      repeats: timed repeats per point (recommended >= 101)
      statistic: 'median' | 'mean' | 'trimmed10'
      warmup: untimed warmup calls
      early_stop: if False, scan all edge pairs (worst-case timing)

    Returns:
      {
        "n", "m", "lambda", "feasible", "elapsed_ms", "elapsed_ms_samples",
        "pairs", "edges", "q1", "q2", "cover1", "cover2"
      }
    """
    import statistics
    import gc
    import time as _time

    # 1) Basic parameter normalization
    if n % 2 != 0:
        n += 1
    max_possible_edges = n * (n - 1) // 2
    assert n - 1 <= MAX_EDGES <= max_possible_edges

    # 2) Generate instance
    edges, adj, w, pairs = build_random_connected_graph_int(
        n=n,
        m=MAX_EDGES,
        min_weight=min_weight,
        max_weight=max_weight,
        min_edge_len=min_edge_len,
        max_edge_len=max_edge_len,
        seed=seed,
    )

    # 3) Build tester (excluded from timing; includes dist preprocessing)
    tester = GraphFeasibleLemma2(edges, adj, w, pairs)

    # 4) Warmup (untimed)
    for _ in range(max(0, int(warmup))):
        tester.feasible(lam, early_stop=early_stop)

    # 5) Timed repeats (disable GC inside timing windows)
    samples: List[float] = []
    last_res: Dict[str, Any] = {"feasible": False, "q1": None, "q2": None, "cover_q1": [], "cover_q2": []}

    rep = max(1, int(repeats))
    for _ in range(rep):
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            t0 = _time.perf_counter()
            last_res = tester.feasible(lam, early_stop=early_stop)
            t1 = _time.perf_counter()
        finally:
            if was_enabled:
                gc.enable()
        samples.append((t1 - t0) * 1000.0)

    stat = str(statistic).lower().strip()
    elapsed_ms: float
    if stat == "mean":
        elapsed_ms = float(sum(samples) / len(samples))
    elif stat == "trimmed10":
        s = sorted(samples)
        k = max(0, int(0.1 * len(s)))
        s2 = s[k: len(s) - k] if len(s) - 2 * k > 0 else s
        elapsed_ms = float(sum(s2) / len(s2))
    else:
        elapsed_ms = float(statistics.median(samples))

    # 6) Make result JSON-friendly (tuples -> lists)
    def to_jsonable(x):
        if isinstance(x, tuple):
            return list(x)
        if isinstance(x, list):
            return [to_jsonable(v) for v in x]
        return x

    result = {
        "n": n,
        "m": len(edges),
        "lambda": float(lam),
        "edges": to_jsonable(edges),
        "pairs": to_jsonable(pairs),
        "feasible": bool(last_res.get("feasible", False)),
        "elapsed_ms": float(elapsed_ms),
        "elapsed_ms_samples": [float(v) for v in samples],
        "q1": to_jsonable(last_res.get("q1")),
        "q2": to_jsonable(last_res.get("q2")),
        "cover1": to_jsonable(last_res.get("cover_q1", [])),
        "cover2": to_jsonable(last_res.get("cover_q2", [])),
    }
    return result

'''
if __name__ == "__main__":
    demo()
'''