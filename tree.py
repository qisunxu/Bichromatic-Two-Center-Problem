#from __future__ import annotations
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Set, Any
import time
INF = 10**18


# ============================================================
#  Module 1: Random tree construction + int weights + pairing
#  (Data generation stage; returns tree_edges as requested)
# ============================================================

def build_random_tree_int(
    n: int,
    min_weight: int,
    max_weight: int,
    min_edge_len: int,
    max_edge_len: int,
    seed: Optional[int] = None,
) -> Tuple[List[Tuple[int, int, int]], List[List[Tuple[int, int]]], List[int], List[Tuple[int, int]]]:
    """
    Build a random tree with integer weights & integer edge lengths, plus random pairing.

    Return:
      tree_edges: List[(u, v, length)]   # undirected edges, unique, u < v
      adj: adjacency list               # adj[u] = list of (v, length)
      w: vertex weights                 # w[u] int
      pairs: vertex pairing list        # list of pairs (a, b), each vertex appears exactly once

    Construction method:
      For i=1..n-1:
        connect i to a random previous vertex in [0..i-1]
      This guarantees a tree with exactly (n-1) edges.

    If n is odd:
      Add a dummy vertex with weight 0 and connect it to vertex 0 with 0-length edge,
      then re-shuffle for pairing so every vertex appears exactly once.

    Time complexity:
      - weights assignment: O(n)      (one loop)
      - edges construction: O(n)      (one loop adding 2 adjacency entries per edge)
      - pairing shuffle: O(n)
      - pairing creation: O(n)
      - tree_edges extraction: O(n)   (scan adjacency of size 2(n-1))
    Total: O(n)
    """
    rng = random.Random(seed)

    # 1) vertex weights: O(n)
    w = [rng.randint(min_weight, max_weight) for _ in range(n)]

    # 2) build adjacency for a random tree: O(n)
    adj: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    for i in range(1, n):  # loop runs (n-1) times => O(n)
        p = rng.randint(0, i - 1)
        elen = rng.randint(min_edge_len, max_edge_len)
        adj[i].append((p, elen))
        adj[p].append((i, elen))

    # 3) if odd, add dummy vertex: O(1)
    if n % 2 == 1:
        dummy = n
        w.append(0)               # dummy weight 0 (does not constrain lambda)
        adj.append([(0, 0)])      # edge dummy--0 with length 0
        adj[0].append((dummy, 0))
        n += 1

    # 4) build pairs: O(n)
    verts = list(range(n))
    rng.shuffle(verts)  # O(n) shuffle
    pairs: List[Tuple[int, int]] = []
    for i in range(0, n, 2):  # n/2 iterations => O(n)
        pairs.append((verts[i], verts[i + 1]))

    # 5) extract unique undirected edges as tree_edges: O(n)
    #    adjacency size is 2(n-1), so scanning all neighbors is O(n)
    tree_edges: List[Tuple[int, int, int]] = []
    seen = set()
    for u in range(len(adj)):  # O(n)
        for v, L in adj[u]:    # total neighbor iterations O(n)
            a, b = (u, v) if u < v else (v, u)
            if (a, b) in seen:
                continue
            seen.add((a, b))
            tree_edges.append((a, b, L))

    return tree_edges, adj, w, pairs


# ============================================================
#  Module 2: LCA with O(1) query (Euler Tour + Sparse Table RMQ)
#  (Paper requires O(1) tree distance after preprocessing)
# ============================================================

class LCA_RMQ:
    """
    LCA via Euler Tour + Sparse Table RMQ.

    Preprocessing:
      - Euler tour + parent/depth/dist_root: O(n)
      - Sparse table RMQ: O(n log n)
    Query:
      - LCA(a,b): O(1)
      - dist(a,b): O(1)

    This satisfies the paper's distance oracle requirement for Lemma 6 (tree feasibility test).
    """

    def __init__(self, adj: List[List[Tuple[int, int]]], root: int):
        self.adj = adj
        self.n = len(adj)
        self.root = root

        # parent/depth/dist_root arrays
        self.parent = [-1] * self.n
        self.depth = [0] * self.n
        self.dist_root = [0] * self.n  # int, because edge lengths are int

        # Euler tour arrays (length is 2n-1 in a tree)
        self.euler: List[int] = []
        self.edepth: List[int] = []
        self.first = [-1] * self.n

        self._build_euler_and_root_info_iterative()  # O(n)
        self._build_sparse_table()                   # O(n log n)

    def _build_euler_and_root_info_iterative(self) -> None:
        """
        Iterative DFS to build:
          - parent, depth, dist_root
          - Euler tour sequence

        Stack frame: (u, parent, next_neighbor_index)

        Why O(n):
          - Each adjacency entry is processed once via next_neighbor_index increments.
          - Total adjacency size is 2(n-1).
        """
        r = self.root
        self.parent[r] = r
        self.depth[r] = 0
        self.dist_root[r] = 0

        stack = [(r, r, 0)]
        self.first[r] = 0
        self.euler.append(r)
        self.edepth.append(0)

        while stack:  # each node frame pops once => O(n)
            u, p, i = stack[-1]
            if i < len(self.adj[u]):
                v, w = self.adj[u][i]
                stack[-1] = (u, p, i + 1)  # move pointer forward

                if v == p:
                    continue

                # enter v
                self.parent[v] = u
                self.depth[v] = self.depth[u] + 1
                self.dist_root[v] = self.dist_root[u] + w

                stack.append((v, u, 0))

                if self.first[v] == -1:
                    self.first[v] = len(self.euler)
                self.euler.append(v)
                self.edepth.append(self.depth[v])
            else:
                # exit u -> add parent again in euler
                stack.pop()
                if stack:
                    pu = stack[-1][0]
                    self.euler.append(pu)
                    self.edepth.append(self.depth[pu])

    def _build_sparse_table(self) -> None:
        """
        Sparse table RMQ over Euler depths.

        Let m = len(euler) = 2n-1.
        Build time: O(m log m) = O(n log n)
        """
        m = len(self.euler)

        # log table: O(m)
        self.log = [0] * (m + 1)
        for i in range(2, m + 1):  # FOR-loop runs (m-1) times => O(m)
            self.log[i] = self.log[i // 2] + 1

        kmax = self.log[m]
        self.st = [[0] * m for _ in range(kmax + 1)]

        # base layer: O(m)
        for i in range(m):  # FOR-loop runs m times => O(m)
            self.st[0][i] = i

        # build higher layers: O(m log m)
        j = 1
        # WHILE-loop: j increases by 1 each time and stops at log2(m).
        # => O(log m) iterations.
        while (1 << j) <= m:
            span = 1 << j
            half = span >> 1
            # FOR-loop: O(m) for each fixed j.
            # Summed over j=1..log m => O(m log m).
            for i in range(0, m - span + 1):
                left = self.st[j - 1][i]
                right = self.st[j - 1][i + half]
                self.st[j][i] = left if self.edepth[left] <= self.edepth[right] else right
            j += 1

    def lca(self, a: int, b: int) -> int:
        """
        O(1) LCA query using RMQ on Euler interval [first[a], first[b]].
        """
        ia, ib = self.first[a], self.first[b]
        if ia > ib:
            ia, ib = ib, ia
        length = ib - ia + 1
        k = self.log[length]
        left = self.st[k][ia]
        right = self.st[k][ib - (1 << k) + 1]
        return self.euler[left] if self.edepth[left] <= self.edepth[right] else self.euler[right]

    def dist(self, a: int, b: int) -> int:
        """
        O(1) distance in tree:
          dist(a,b) = dist_root[a] + dist_root[b] - 2*dist_root[lca(a,b)]
        """
        c = self.lca(a, b)
        return self.dist_root[a] + self.dist_root[b] - 2 * self.dist_root[c]


# ============================================================
#  Module 3: Center representation (vertex or interior point on an edge)
# ============================================================

@dataclass
class Center:
    """
    kind='vertex':
      v is the vertex id

    kind='edge':
      point is on edge (u -- p) with length edge_len
      offset_from_u = t means distance from u toward p is t, 0<=t<=edge_len
    """
    kind: str  # 'vertex' or 'edge'
    v: Optional[int] = None

    u: Optional[int] = None
    p: Optional[int] = None
    edge_len: Optional[int] = None
    offset_from_u: Optional[int] = None


def dist_node_to_center(lca: LCA_RMQ, x: int, c: Center) -> int:
    """
    Distance from vertex x to center point c.

    If c is on edge (u,p) at offset t from u:
      dist(x,c) = min( dist(x,u)+t, dist(x,p)+(L-t) )

    Complexity: O(1) because dist(x,u), dist(x,p) are O(1).
    """
    if c.kind == "vertex":
        return lca.dist(x, c.v)  # type: ignore

    u, p, L, t = c.u, c.p, c.edge_len, c.offset_from_u
    assert u is not None and p is not None and L is not None and t is not None
    return min(lca.dist(x, u) + t, lca.dist(x, p) + (L - t))


# ============================================================
#  Module 4: Tree Feasibility Test (Lemma 6) -- O(n) per lambda
#  IMPORTANT: cover_q1/cover_q2 = assigned vertex sets (one per pair).
# ============================================================

class TreeFeasibleLemma6:
    """
    Implements Lemma 6 feasibility test on tree.

    ======================================================================
    Paper correspondence (BichromaticTwoCenter.pdf, Section 4, Lemma 6)
    ======================================================================
    In the paper (Section 4: "The feasibility test"), Lemma 6 claims an O(n)
    feasibility test on a tree T for a given λ. The test decides whether there
    exist two centers q1, q2 on T such that:
        max_{i} ϕ_i(q1, q2) ≤ λ
    where each ϕ_i(·,·) is the bichromatic (pair-splitting) 2-center cost:
        ϕ_i(q1,q2) = min( max(w(vi)d(vi,q1), w(ui)d(ui,q2)),
                          max(w(ui)d(ui,q1), w(vi)d(vi,q2)) ).

    The paper's computation (verbatim structure) is implemented here as:

      (A) Preprocess for O(1) distance queries.
          Paper: build LCA + root distances so any tree distance is O(1).
          Code : class LCA_RMQ + dist_root[] (Module 2).

      (B) Define split / hanging subtrees for a point q.
          Paper: removing q splits T into split subtrees; adding q as a virtual
                 point to each split subtree gives hanging subtrees (Fig. 4).
          Code : we simulate this by rooting a component and running a DP that
                 finds the first edge where a center must be placed.

      (C) DP attribute z(u) and postorder traversal.
          Paper: root T at a leaf. For each vertex u, z(u) is "the distance of
                 the furthest point to u not in Tu that covers Tu".
                 In postorder, for children c1..cs of u:
                     z(u) ← min( λ / w(u),  min_i ( z(ci) − len(ci,u) ) )
                 Then decide whether a center must be placed on edge (u,parent)
                 based on whether z(u) − len(u,parent) ≤ 0.
          Code : _compute_z() implements the z update; _place_center() implements
                 the edge placement rule.

      (D) Place q1, then place q2 on the remaining component.
          Paper: after q1 is placed on edge e(α1,β1), q1 is known to cover T_{α1}
                 (the side "below" α1). Then traverse the remaining component
                 T \ T_{α1} starting from β1 to place q2 similarly. Running time
                 is linear.
          Code : feasible():
                 1) place q1 on the whole tree
                 2) cut the edge (α1,β1) and place q2 in the component rooted at β1.

      (E) Final verification by checking pairs.
          Paper: after q1,q2 are found, visit each pair Pi to test whether
                 max_i ϕ_i(q1,q2) ≤ λ; if yes, λ is feasible; else infeasible.
                 (Observation 5 justifies infeasibility when the constructed
                 pair fails.)
          Code : _check_pairs() computes max_i ϕ_i and compares to λ.

    IMPORTANT implementation note:
      - The paper's DP uses real values (λ / w(u)). This reference implementation
        uses integer edge lengths and integer weights, so it uses floor(λ / w(u))
        when propagating z(u). This matches the integer-data setting of this demo.

    One-time:
      - Choose leaf root: O(n)
      - Build LCA oracle: O(n log n)

    Per lambda:
      - Root component DFS + postorder: O(n)
      - Compute z(u) by postorder: O(n)
      - Place q1: O(n)
      - Root remaining component + compute z + place q2: O(n)
      - Check all pairs: O(n)
      - Recover assignment-based cover_q1/cover_q2: O(n)
    Total per lambda: O(n)
    """

    def __init__(self, adj: List[List[Tuple[int, int]]], w: List[int], pairs: List[Tuple[int, int]]):
        self.adj = adj
        self.w = w
        self.pairs = pairs
        self.n = len(adj)

        # Choose a leaf as root (paper): O(n)
        root = 0
        for i in range(self.n):  # O(n)
            if len(adj[i]) <= 1:
                root = i
                break
        self.root = root

        # LCA oracle (paper distance O(1) after preprocessing): O(n log n)
        self.lca = LCA_RMQ(adj, root=root)

    def _root_tree_component(
        self, root: int, cut_a: Optional[int], cut_b: Optional[int]
    ) -> Tuple[List[int], List[int], List[List[int]], List[int], List[int]]:
        """
        Root a connected component of the tree as a rooted tree.

        Paper mapping:
          In Section 4, the paper roots the whole tree T at a leaf and uses Tu to
          denote the rooted subtree of a vertex u. Our implementation needs the
          same notion of rooted subtrees to run the postorder DP for z(u).

          After placing q1 on some edge (α1, β1), the paper continues on the
          remaining component T \ T_{α1} starting from β1. We implement this by
          *cutting* the edge (α1, β1) (parameters cut_a, cut_b) and rooting the
          component that contains β1.

        Args:
          root:
            The root of the component we are about to traverse.
          cut_a, cut_b:
            If both are not None, we treat edge (cut_a, cut_b) as removed, i.e.,
            the DFS cannot cross this edge. This simulates the paper's idea of
            removing q1 and considering the disjoint components.

        Returns:
          parent[u]:           parent pointer in the rooted component.
          parent_edge_len[u]:  length of edge (u, parent[u]) for u != root.
          children[u]:         children list in the rooted component.
          postorder:           nodes of the component in postorder (children before parent).
          alive[u]:            1 iff u is in this component, else 0.

        Complexity: O(n)
          - DFS over a tree component: each vertex is discovered once and each
            undirected edge is scanned O(1) times via adjacency list => O(|V_comp|).
          - Postorder construction: linear in the component size.
        """
        parent = [-1] * self.n
        plen = [0] * self.n
        children: List[List[int]] = [[] for _ in range(self.n)]
        alive = [0] * self.n

        # DFS stack: O(n) pushes/pops
        stack = [(root, root)]
        parent[root] = root
        alive[root] = 1

        while stack:  # total O(n)
            u, p = stack.pop()
            for v, elen in self.adj[u]:  # total neighbor scans O(n)
                if v == p:
                    continue
                # cut the specified edge if needed
                if cut_a is not None and cut_b is not None:
                    if (u == cut_a and v == cut_b) or (u == cut_b and v == cut_a):
                        continue
                if alive[v]:
                    continue
                alive[v] = 1
                parent[v] = u
                plen[v] = elen
                children[u].append(v)
                stack.append((v, u))

        # Build postorder using a visited-flag stack: O(n)
        postorder: List[int] = []
        st2 = [(root, False)]

        # This loop is O(n) because it performs an iterative DFS postorder traversal, 
        # and in a tree the total amount of work is linear in the number of nodes.
        # Total work = (constant stack work per node) + (one iteration per edge)= O(n) + O(n−1) = O(n).
        while st2:  # O(n)
            u, vis = st2.pop()
            if not vis:
                st2.append((u, True))
                for c in children[u]:  # total across all u is O(n)
                    st2.append((c, False))
            else:
                postorder.append(u)

        return parent, plen, children, postorder, alive

    def _compute_z(self, postorder: List[int], children: List[List[int]], plen: List[int], lam: int) -> List[int]:
        """
        Compute the DP values z(u) used in Lemma 6.

        ----------------------------
        What z(u) means in the paper
        ----------------------------
        The paper roots the tree and defines, for each vertex u, a quantity z(u)
        that summarizes how far an *outside* point q can be from u while still
        covering the entire rooted subtree T_u (in the sense required by the
        bichromatic objective).

        Intuition: z(u) is a "coverage slack" propagated upward from the leaves.
        If z(u) becomes non-positive once translated across the edge to parent(u),
        then the paper's construction says we must place a center on that edge.

        -------------------------------
        The recurrence (Lemma 6) in code
        -------------------------------
        With children c of u, the paper uses:
            z(u) = min(  λ / w(u) ,   min_c ( z(c) - len(c,u) )  )

        Our demo uses integer weights/lengths, so we implement:
            term1 = floor(λ / w(u))
            term2 = min_c ( z(c) - len(c,u) )
            z(u)  = min(term1, term2)

        Corner case: w(u)=0 (dummy vertex when n is odd)
            In that case λ / w(u) is +infty; we treat term1 = INF so u does not
            constrain the center placement.

        Complexity (per Lemma 6):
          - One postorder FOR-loop over vertices: O(|V_comp|) <= O(n)
          - Inside it, one FOR-loop over children; summed over all u, the total
            number of child-iterations equals the number of tree edges in the
            rooted component: O(|E_comp|) <= O(n)
          => total O(n)
        """
        z = [0] * self.n
        for u in postorder:  # FOR-loop over vertices in the component => O(n)
            # term1 = floor(λ / w(u)) (paper's "λ / w(u)" part)
            # O(1)
            term1 = INF if self.w[u] == 0 else (lam // self.w[u])
            term2 = INF
            # term2 = min_c ( z(c) - len(c,u) )
            # Inner FOR-loop: over children of u.
            # Total iterations across all u is exactly the number of edges in the
            # rooted component => O(n).
            for c in children[u]:  # total edges visited once => O(n)
                term2 = min(term2, z[c] - plen[c])
            z[u] = min(term1, term2)
        return z

    def _place_center(
        self,
        root: int,
        postorder: List[int],
        parent: List[int],
        plen: List[int],
        alive: List[int],
        z: List[int],
        early_stop: bool,
    ) -> Tuple[Center, Optional[int], Optional[int]]:
        """
        Convert the DP values z(u) into an actual center position q, exactly as
        described in Lemma 6.

        -----------------------------------
        Lemma 6's center placement criterion
        -----------------------------------
        In the paper, after computing z(u) in postorder, we scan vertices and
        find the first vertex u (in the paper's traversal order) that satisfies:
            z(u) - len(u, parent(u)) <= 0.

        Since plen[u] stores len(u, parent(u)), the condition becomes:
            z(u) <= plen[u].

        When such a vertex u exists, Lemma 6 places the center q on the edge
        (u, parent(u)) at distance exactly z(u) from u (toward parent(u)).
        If no such u exists, the paper's procedure places the center at the root.

        ---------------------------------------
        Benchmark knob: early_stop vs full scan
        ---------------------------------------
        For the feasibility test timing plot, early returns can introduce
        variance (different instances stop after scanning different prefixes).
        Therefore:
          - early_stop=True  : return immediately on the first qualifying u.
          - early_stop=False : still return the *first* qualifying u, but we
                              continue scanning to always do O(n) work.

        Complexity:
          - The FOR-loop scans postorder once: O(|V_comp|) <= O(n).
          - With early_stop=False, it always completes the full scan.
        """

        first_u: Optional[int] = None  # remember the first qualifying u in postorder

        for u in postorder:  # FOR-loop over vertices in the component => O(n)
            if u == root or not alive[u]:
                continue

            # Placement test (Lemma 6): z(u) - len(u,parent(u)) <= 0  <=> z(u) <= plen[u]
            # This check is O(1).
            if z[u] <= plen[u]:
                if early_stop:
                    # Fast mode: stop at first witness.
                    t = max(0, min(z[u], plen[u]))
                    return Center("edge", u=u, p=parent[u], edge_len=plen[u], offset_from_u=t), u, parent[u]

                # Stable-timing mode: record the first witness but keep scanning.
                if first_u is None:
                    first_u = u

        if first_u is not None:
            u = first_u
            t = max(0, min(z[u], plen[u]))
            return Center("edge", u=u, p=parent[u], edge_len=plen[u], offset_from_u=t), u, parent[u]

        # No qualifying u found => place center at root (paper's fallback).
        return Center("vertex", v=root), None, None

    def _phi_pair(self, a: int, b: int, q1: Center, q2: Center) -> int:
        """
        phi_i(q1,q2) = min( max(w(a)d(a,q1), w(b)d(b,q2)),
                           max(w(b)d(b,q1), w(a)d(a,q2)) )

        Complexity: O(1) (constant number of O(1) distance queries)
        """
        da1 = dist_node_to_center(self.lca, a, q1)
        db1 = dist_node_to_center(self.lca, b, q1)
        da2 = dist_node_to_center(self.lca, a, q2)
        db2 = dist_node_to_center(self.lca, b, q2)
        wa, wb = self.w[a], self.w[b]
        return min(max(wa * da1, wb * db2), max(wb * db1, wa * da2))

    def _check_pairs(self, q1: Center, q2: Center, lam: int, early_stop: bool) -> bool:
        """
        Final verification step in Lemma 6.

        Paper mapping:
          After constructing q1 and q2 by the DP (z-values + edge placement),
          the paper checks whether the resulting solution is feasible by
          scanning all pairs Pi and computing ϕ_i(q1,q2). If
              max_i ϕ_i(q1,q2) <= λ
          then λ is feasible; otherwise λ is infeasible.

          In the proof, this last scan is combined with Observation 5:
          if the constructed (q1,q2) fails, no other choice can fix it for
          that λ (so returning infeasible is correct).

        Complexity:
          - There are |pairs| = n/2 (or (n+1)/2 with a dummy vertex).
          - Each ϕ_i computation uses O(1) distance queries via the LCA oracle.
          => total O(n).

        early_stop:
          - early_stop=True  : return False immediately on the first violation.
          - early_stop=False : scan all pairs to stabilize timing; return based
                              on the maximum seen.
        """

        max_phi = 0
        for a, b in self.pairs:  # FOR-loop over pairs => O(n)
            val = self._phi_pair(a, b, q1, q2)  # O(1)
            if val > lam:
                if early_stop:
                    return False
                # keep scanning (stable timing) and remember the maximum
            if val > max_phi:
                max_phi = val

        return max_phi <= lam

    def _assigned_cover_sets(self, q1: Center, q2: Center) -> Tuple[Set[int], Set[int]]:
        """
        Definition:
          cover_q1 / cover_q2 are NOT geometric coverage sets.
          They are assignment sets: for each pair (a,b), choose the better branch:
            A: a->q1 and b->q2
            B: b->q1 and a->q2

        Complexity: O(n)
        """
        c1, c2 = set(), set()
        for a, b in self.pairs:  # O(n)
            da1 = dist_node_to_center(self.lca, a, q1)
            db2 = dist_node_to_center(self.lca, b, q2)
            db1 = dist_node_to_center(self.lca, b, q1)
            da2 = dist_node_to_center(self.lca, a, q2)

            wa, wb = self.w[a], self.w[b]
            costA = max(wa * da1, wb * db2)
            costB = max(wb * db1, wa * da2)

            if costA < costB:
                c1.add(a); c2.add(b)
            elif costB < costA:
                c1.add(b); c2.add(a)
            else:
                # deterministic tie-break
                if a <= b:
                    c1.add(a); c2.add(b)
                else:
                    c1.add(b); c2.add(a)
        return c1, c2

    @staticmethod
    def _describe_center(c: Center) -> Dict:
        """
        Output includes edge endpoints & edge length if center lies on an edge.
        """
        if c.kind == "vertex":
            return {
                "kind": "vertex",
                "vertex": c.v,
                "edge": None,
                "edge_len": None,
                "offset_from_u": None,
            }
        return {
            "kind": "edge",
            "edge": (c.u, c.p),          # endpoints
            "edge_len": c.edge_len,      # length
            "offset_from_u": c.offset_from_u,
            "note": f"on edge ({c.u}<->{c.p}), length={c.edge_len}, offset_from_u={c.offset_from_u}",
        }

    def feasible(self, lam: int, early_stop: bool = False) -> Dict:
        """
        Main Lemma 6 feasibility test for a *fixed* threshold λ.

        -----------------
        Paper computation
        -----------------
        This method follows the paper's Lemma 6 structure:

          1) Root the current component and compute z(u) in postorder.
             (paper: postorder DP on rooted tree)
          2) Use the first vertex u where z(u) - len(u,parent(u)) <= 0 to place q.
             (paper: place q on edge (u,parent(u)) at distance z(u) from u)
          3) Place q1 on the full tree. Cut the edge where q1 was placed, and place
             q2 on the remaining component (starting from the β-side).
          4) Finally scan all pairs and verify max_i φ_i(q1,q2) <= λ.

        Output contract:
          - If feasible=False: q1/q2 are None, cover sets empty.
          - If feasible=True: output q1/q2 info and cover_q1/cover_q2 assignment sets.

        Complexity per call (Lemma 6): O(n)

        early_stop (benchmark knob):
          - early_stop=True  : allow early exit in scans.
          - early_stop=False : scan fully (default), stabilizes timing so the
                              measured curve looks closer to the theoretical O(n).
        """

        # ------------------------------
        # Phase 1 (paper): construct q1
        # ------------------------------
        # Root the whole tree at the prechosen leaf and compute postorder DP.
        parent, plen, children, post, alive = self._root_tree_component(self.root, None, None)  # O(n)
        z = self._compute_z(post, children, plen, lam)                                          # O(n)

        # Convert the z(u) values into a concrete point q1.
        q1, alpha1, beta1 = self._place_center(
            self.root, post, parent, plen, alive, z, early_stop=early_stop
        )  # O(n)

        # -----------------------------------------------------
        # Phase 2 (paper): construct q2 on the remaining component
        # -----------------------------------------------------
        # In the paper, if q1 is placed on an edge (α1,β1), then q1 covers the
        # α1-side subtree T_{α1}, and the remaining work is on the component
        # containing β1 in T \ T_{α1}. We simulate this by cutting edge (α1,β1).
        if alpha1 is None or beta1 is None:
            # q1 was placed at the root (no edge witness); we just reuse the root
            # as the starting point for the second placement.
            rem_root = self.root
            cut_a = cut_b = None
        else:
            rem_root = beta1
            cut_a, cut_b = alpha1, beta1

        parent2, plen2, children2, post2, alive2 = self._root_tree_component(rem_root, cut_a, cut_b)  # O(n)
        z2 = self._compute_z(post2, children2, plen2, lam)                                            # O(n)
        q2, _, _ = self._place_center(
            rem_root, post2, parent2, plen2, alive2, z2, early_stop=early_stop
        )  # O(n)

        # -------------------------------------------------
        # Phase 3 (paper): verify max_i φ_i(q1,q2) <= λ
        # -------------------------------------------------
        ok = self._check_pairs(q1, q2, lam, early_stop=early_stop)  # O(n)

        if not ok:
            return {
                "lambda": lam,
                "feasible": False,
                "q1": None,
                "q2": None,
                "cover_q1": [],
                "cover_q2": [],
            }

        cover1, cover2 = self._assigned_cover_sets(q1, q2)  # O(n)

        return {
            "lambda": lam,
            "feasible": True,
            "q1": self._describe_center(q1),
            "q2": self._describe_center(q2),
            "cover_q1": sorted(cover1),
            "cover_q2": sorted(cover2),
        }


# ============================================================
# Demo
# ============================================================

def demo():
    # ---- build random instance ----
    n = 20
    min_weight, max_weight = 1, 1
    min_edge_len, max_edge_len = 1, 3
    seed = 7

    #  tree_edges is returned here
    tree_edges, adj, w, pairs = build_random_tree_int(
        n=n,
        min_weight=min_weight,
        max_weight=max_weight,
        min_edge_len=min_edge_len,
        max_edge_len=max_edge_len,
        seed=seed
    )

    print("Tree edges (u,v,len):", tree_edges)
    print("Pairs:", pairs)
    print("Weights:", w)

    solver = TreeFeasibleLemma6(adj, w, pairs)

    for lam in [8, 4]:  # constant-size loop (2 iterations) => O(1)
        res = solver.feasible(lam)
        print("\n==== Lemma 6 Feasibility Test (Tree) ====")
        print("lambda =", res["lambda"])
        print("feasible =", res["feasible"])
        print("q1:", res["q1"])
        print("q2:", res["q2"])
        print("cover_q1:", res["cover_q1"])
        print("cover_q2:", res["cover_q2"])


# ============================================================
# MAIN TEST FUNCTION
# ============================================================


def api_feasible_test_tree(
    n: int,
    lam: float,
    min_weight: int,
    max_weight: int,
    min_edge_len: int,
    max_edge_len: int,
    seed: Optional[int] = None,
    repeats: int = 50,
    statistic: str = "median",
    warmup: int = 3,
    early_stop: bool = False,
) -> Dict[str, Any]:
    """
    Tree feasibility test API wrapper (Lemma 6).

    This function measures ONLY the runtime of solver.feasible(lam_int, early_stop=early_stop)
    (expected O(n) per call by Lemma 6).
    Instance generation and solver construction are excluded from timing.

    Args:
      n, lam: problem size and radius λ
      seed: deterministic instance seed (recommended for smooth curves)
      repeats: how many timed repeats per point (recommended >= 101)
      statistic: 'median' | 'mean' | 'trimmed10'
      warmup: number of untimed warmup calls before measurement
      early_stop:
        - False (default): do not early-return inside scans (full O(n) work each call)
        - True           : allow early return (faster but noisier timing curve)

    Returns:
      {
        "n", "lambda", "feasible", "elapsed_ms", "elapsed_ms_samples",
        "pairs", "edges", "q1", "q2", "cover1", "cover2"
      }
    """
    import statistics
    import gc
    import time as _time

    # Convert lambda to int once.
    # Our DP uses floor(λ / w(u)); with integer input data this is naturally modeled
    # by integer division. Using a single lam_int also avoids float noise in timing.
    lam_int = int(lam)

    # 1) Generate instance (tree + pairs)
    edges, adj, w, pairs = build_random_tree_int(
        n=n,
        min_weight=min_weight,
        max_weight=max_weight,
        min_edge_len=min_edge_len,
        max_edge_len=max_edge_len,
        seed=seed,
    )

    # 2) Build solver (excluded from timing)
    solver = TreeFeasibleLemma6(adj, w, pairs)

    # 3) Warmup (untimed)
    # FOR-loop: warmup calls (not timed). Each feasible() call is O(n).
    # Total warmup cost: O(warmup * n).
    for _ in range(max(0, int(warmup))):  # FOR-loop => O(warmup) iterations
        solver.feasible(lam_int, early_stop=early_stop)

    # 4) Timed repeats (disable GC inside timing windows)
    samples: List[float] = []
    last_res: Dict[str, Any] = {"feasible": False, "q1": None, "q2": None, "cover_q1": [], "cover_q2": []}

    rep = max(1, int(repeats))
    # FOR-loop: repeats times; each iteration measures one O(n) feasibility run.
    # Total measured work: O(repeats * n).
    for _ in range(rep):  # FOR-loop => O(repeats) iterations
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            t0 = _time.perf_counter()
            last_res = solver.feasible(lam_int, early_stop=early_stop)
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

    # 5) Make result JSON-friendly (tuples -> lists)
    def _jsonable(x):
        if isinstance(x, tuple):
            return list(x)
        if isinstance(x, list):
            return [_jsonable(v) for v in x]
        return x

    result = {
        #"n": len(adj),  # build_random_tree_int may add a dummy vertex if needed
        "n": n,
        "lambda": float(lam),
        "edges": _jsonable(edges),
        "pairs": _jsonable(pairs),
        "feasible": bool(last_res.get("feasible", False)),
        "elapsed_ms": float(elapsed_ms),
        "elapsed_ms_samples": [float(v) for v in samples],
        "q1": _jsonable(last_res.get("q1")),
        "q2": _jsonable(last_res.get("q2")),
        "cover1": _jsonable(last_res.get("cover_q1", [])),
        "cover2": _jsonable(last_res.get("cover_q2", [])),
    }
    
    return result

