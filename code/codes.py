"""
Exact CSS / qLDPC code constructors and GF(2) linear algebra utilities.
Supports:
  - IBM Bivariate Bicycle (BB) codes BB(l, m; A, B)
  - 2D Triangular Color Code / Baxter-Wu (L x L, L divisible by 3)
  - 2D Toric Code (L x L)
  - Finite-rate Hypergraph Product (HGP) codes from classical LDPC matrices
  - Random regular (c, p) 3-spin hypergraphs (expander control)
  - Small exact CSS codes for 2^n exhaustive enumeration tests
"""

import numpy as np


def gf2_rank(M):
    """Exact rank over GF(2) of a binary matrix M."""
    A = (np.array(M, dtype=np.uint8) & 1).copy()
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        pivot = -1
        for i in range(r, rows):
            if A[i, c]:
                pivot = i
                break
        if pivot == -1:
            continue
        if pivot != r:
            A[[r, pivot]] = A[[pivot, r]]
        # Vectorized elimination
        mask = A[:, c].astype(bool)
        mask[r] = False
        A[mask] ^= A[r]
        r += 1
        if r == rows:
            break
    return r


def gf2_nullspace(M):
    """Exact basis for right nullspace ker(M) over GF(2), returned as rows."""
    A = (np.array(M, dtype=np.uint8) & 1).copy()
    rows, cols = A.shape
    pivots = []
    r = 0
    for c in range(cols):
        pivot = -1
        for i in range(r, rows):
            if A[i, c]:
                pivot = i
                break
        if pivot == -1:
            continue
        if pivot != r:
            A[[r, pivot]] = A[[pivot, r]]
        mask = A[:, c].astype(bool)
        mask[r] = False
        A[mask] ^= A[r]
        pivots.append(c)
        r += 1
        if r == rows:
            break
    pivot_set = set(pivots)
    free_cols = [c for c in range(cols) if c not in pivot_set]
    basis = np.zeros((len(free_cols), cols), dtype=np.uint8)
    for idx, fc in enumerate(free_cols):
        basis[idx, fc] = 1
        for row_i, pc in enumerate(pivots):
            if A[row_i, fc]:
                basis[idx, pc] = 1
    return basis


def css_logicals(Hx, Hz):
    """
    Compute exact basis of X-logicals (ker(Hz) / rowspace(Hx))
    and Z-logicals (ker(Hx) / rowspace(Hz)) over GF(2),
    along with canonical symplectic pairing if needed.
    """
    Hx = np.array(Hx, dtype=np.uint8) & 1
    Hz = np.array(Hz, dtype=np.uint8) & 1
    assert np.all((Hx @ Hz.T) % 2 == 0), "CSS commutation Hx Hz^T = 0 violated!"
    n = Hx.shape[1]
    ker_Hz = gf2_nullspace(Hz)
    # Find vectors in ker_Hz linearly independent from rowspace(Hx)
    rx = gf2_rank(Hx)
    rz = gf2_rank(Hz)
    k = n - rx - rz
    # Incremental basis extension over GF(2)
    basis = []
    # Put Hx rows in reduced echelon
    A = Hx.copy()
    pivots = {}
    for row in A:
        v = row.copy()
        for p, pv in sorted(pivots.items()):
            if v[p]:
                v ^= pv
        nz = np.flatnonzero(v)
        if len(nz) > 0:
            pivots[int(nz[0])] = v
    Lx = []
    for cand in ker_Hz:
        v = cand.copy()
        for p, pv in sorted(pivots.items()):
            if v[p]:
                v ^= pv
        nz = np.flatnonzero(v)
        if len(nz) > 0:
            Lx.append(cand.copy())
            pivots[int(nz[0])] = v
            if len(Lx) == k:
                break
    Lx = np.array(Lx, dtype=np.uint8) if len(Lx) > 0 else np.zeros((0, n), dtype=np.uint8)
    assert Lx.shape[0] == k, f"Expected {k} logicals, found {Lx.shape[0]}"
    return Lx, rx, rz, k


def shift_matrix(size, power):
    """Cyclic shift matrix S^power of size x size."""
    M = np.zeros((size, size), dtype=np.uint8)
    for i in range(size):
        M[i, (i + power) % size] = 1
    return M


def build_bb_code(l, m, a_terms, b_terms):
    """
    Build IBM Bivariate Bicycle code BB(l, m) with
      A = sum x^a y^b for (a,b) in a_terms
      B = sum x^a y^b for (a,b) in b_terms
    Hx = [A | B], Hz = [B^T | A^T].
    Returns (Hx, Hz, meta).
    """
    A = np.zeros((l * m, l * m), dtype=np.uint8)
    B = np.zeros((l * m, l * m), dtype=np.uint8)
    for ax, ay in a_terms:
        A ^= np.kron(shift_matrix(l, ax), shift_matrix(m, ay))
    for bx, by in b_terms:
        B ^= np.kron(shift_matrix(l, bx), shift_matrix(m, by))
    Hx = np.hstack([A, B])
    Hz = np.hstack([B.T, A.T])
    assert np.all((Hx @ Hz.T) % 2 == 0)
    rx = gf2_rank(Hx)
    rz = gf2_rank(Hz)
    n = 2 * l * m
    k = n - rx - rz
    # Check bipartite 4-cycles in Hx
    G = (Hx.astype(np.int32) @ Hx.T.astype(np.int32))
    np.fill_diagonal(G, 0)
    n_4cycles = int(np.sum(G * (G - 1) // 2)) // 2
    ker_HxT = gf2_nullspace(Hx.T)
    all1_sym = bool(np.all((Hx.sum(axis=0) % 2) == 0))
    meta = {
        "name": f"BB({l},{m})",
        "n": n, "k": k, "Ns": l * m,
        "rx": rx, "rz": rz,
        "R": k / n,
        "col_w": sorted(set(int(x) for x in Hx.sum(axis=0))),
        "row_w": sorted(set(int(x) for x in Hx.sum(axis=1))),
        "n_4cycles": n_4cycles,
        "dim_ker_HxT": int(ker_HxT.shape[0]),
        "all1_sym": all1_sym,
    }
    return Hx, Hz, meta


IBM_BB_SPECS = {
    "BB_18":  (3, 3, [(1, 0), (0, 1), (0, 2)], [(0, 1), (1, 0), (2, 0)]), # small exact check
    "BB_72":  (6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]),
    "BB_90":  (15, 3, [(9, 0), (0, 1), (0, 2)], [(0, 0), (2, 0), (7, 0)]),
    "BB_108": (9, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]),
    "BB_144": (12, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]),
    "BB_216": (18, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]),
    "BB_288": (12, 12, [(3, 0), (0, 2), (0, 7)], [(0, 3), (1, 0), (2, 0)]),
    "BB_288_std": (12, 12, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]),
    "BB_432": (36, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]),
    "BB_648_2d": (18, 18, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]),
    "BB_200_k0": (10, 10, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]),
    "BB_392_k0": (14, 14, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]),
}


def build_baxter_wu(L):
    """
    2D Triangular Lattice Baxter-Wu model (dual of 2D triangular Color Code)
    on an L x L torus:
      Ns = L^2 spins, n = 2*L^2 triangular plaquettes (each touching 3 spins),
      every spin participates in 6 triangles -> EXACTLY (c=6, p=3)!
    When 3 | L, there are 4 degenerate ground states (3-coloring / Z_2 x Z_2).
    Returns Hx (Ns x n binary incidence matrix) and meta.
    """
    Ns = L * L
    n = 2 * L * L
    Hx = np.zeros((Ns, n), dtype=np.uint8)
    col = 0
    for i in range(L):
        for j in range(L):
            s00 = i * L + j
            s10 = ((i + 1) % L) * L + j
            s01 = i * L + ((j + 1) % L)
            s11 = ((i + 1) % L) * L + ((j + 1) % L)
            # Up triangle: (i,j), (i+1,j), (i,j+1)
            Hx[s00, col] = 1
            Hx[s10, col] = 1
            Hx[s01, col] = 1
            col += 1
            # Down triangle: (i+1,j+1), (i+1,j), (i,j+1)
            Hx[s11, col] = 1
            Hx[s10, col] = 1
            Hx[s01, col] = 1
            col += 1
    ker_HxT = gf2_nullspace(Hx.T)
    meta = {
        "name": f"BaxterWu({L}x{L})",
        "L": L, "Ns": Ns, "n": n,
        "col_w": [3], "row_w": [6],
        "dim_ker_HxT": int(ker_HxT.shape[0]),
        "q_gs": 2 ** int(ker_HxT.shape[0]),
    }
    return Hx, meta


def build_toric_code(L):
    """2D Toric Code [[2L^2, 2, L]] with Hx (L^2 x 2L^2) and Hz (L^2 x 2L^2)."""
    Ns = L * L
    n = 2 * L * L
    Hx = np.zeros((Ns, n), dtype=np.uint8)
    Hz = np.zeros((Ns, n), dtype=np.uint8)
    # Qubits: 0..L^2-1 horizontal edges (i,j)-(i,j+1); L^2..2L^2-1 vertical edges (i,j)-(i+1,j)
    for i in range(L):
        for j in range(L):
            v = i * L + j
            # Star (X-check) at vertex (i,j)
            Hx[v, i * L + j] = 1
            Hx[v, i * L + ((j - 1) % L)] = 1
            Hx[v, L * L + i * L + j] = 1
            Hx[v, L * L + ((i - 1) % L) * L + j] = 1
            # Plaquette (Z-check) at face (i,j)
            Hz[v, i * L + j] = 1
            Hz[v, ((i + 1) % L) * L + j] = 1
            Hz[v, L * L + i * L + j] = 1
            Hz[v, L * L + i * L + ((j + 1) % L)] = 1
    assert np.all((Hx @ Hz.T) % 2 == 0)
    return Hx, Hz, {"name": f"Toric({L}x{L})", "L": L, "Ns": Ns, "n": n, "k": 2, "R": 2 / n}


def build_random_regular_3spin(Ns, seed=42):
    """
    Build a random regular (c=6, p=3) simple hypergraph with Ns spins and n = 2*Ns
    3-spin hyperedges (every spin in exactly 6 interactions, every interaction has 3 distinct spins),
    using configuration-model matching with rejection of multi-edges/self-loops.
    """
    rng = np.random.default_rng(seed)
    n = 2 * Ns
    for attempt in range(5000):
        stubs = np.repeat(np.arange(Ns), 6)
        rng.shuffle(stubs)
        triples = stubs.reshape(n, 3)
        # Check no duplicate spins within any triple and no duplicate triples
        s = np.sort(triples, axis=1)
        if np.any(s[:, 0] == s[:, 1]) or np.any(s[:, 1] == s[:, 2]):
            continue
        # Check uniqueness of triples
        keys = s[:, 0].astype(np.int64) * (Ns * Ns) + s[:, 1].astype(np.int64) * Ns + s[:, 2].astype(np.int64)
        if len(np.unique(keys)) == n:
            Hx = np.zeros((Ns, n), dtype=np.uint8)
            for col in range(n):
                Hx[s[col, 0], col] = 1
                Hx[s[col, 1], col] = 1
                Hx[s[col, 2], col] = 1
            ker_HxT = gf2_nullspace(Hx.T)
            return Hx, {"name": f"RandReg3Spin(Ns={Ns})", "Ns": Ns, "n": n,
                        "dim_ker_HxT": int(ker_HxT.shape[0]), "seed": seed}
    raise RuntimeError("Failed to generate simple regular (6,3) hypergraph")


def build_hgp_code(H1, H2=None):
    """
    Hypergraph Product CSS code from classical parity-check matrices H1 (m1 x n1), H2 (m2 x n2).
    If H2 is None, uses H2 = H1 (symmetric CSS).
    Hx = [H1 x I_n2 | I_m1 x H2^T]  (shape m1*n2 x (n1*n2 + m1*m2))
    Hz = [I_n1 x H2 | H1^T x I_m2]  (shape n1*m2 x (n1*n2 + m1*m2))
    """
    H1 = np.array(H1, dtype=np.uint8) & 1
    H2 = H1 if H2 is None else (np.array(H2, dtype=np.uint8) & 1)
    m1, n1 = H1.shape
    m2, n2 = H2.shape
    Hx = np.hstack([np.kron(H1, np.eye(n2, dtype=np.uint8)),
                    np.kron(np.eye(m1, dtype=np.uint8), H2.T)])
    Hz = np.hstack([np.kron(np.eye(n1, dtype=np.uint8), H2),
                    np.kron(H1.T, np.eye(m2, dtype=np.uint8))])
    assert np.all((Hx @ Hz.T) % 2 == 0)
    rx = gf2_rank(Hx)
    rz = gf2_rank(Hz)
    n = Hx.shape[1]
    k = n - rx - rz
    meta = {
        "name": f"HGP({n},{k})",
        "n": n, "k": k, "Ns": Hx.shape[0],
        "rx": rx, "rz": rz, "R": k / n,
        "col_w": sorted(set(int(x) for x in Hx.sum(axis=0))),
        "row_w": sorted(set(int(x) for x in Hx.sum(axis=1))),
    }
    return Hx, Hz, meta


def build_classical_ldpc_matrix(m_c, n_c, col_w=3, seed=0):
    """
    Construct a classical (nearly) regular full-rank parity-check matrix H_c (m_c x n_c)
    with column weight col_w and nearly uniform row weight.
    """
    rng = np.random.default_rng(seed)
    total_ones = n_c * col_w
    base_rw = total_ones // m_c
    extra = total_ones % m_c
    row_degs = [base_rw + (1 if i < extra else 0) for i in range(m_c)]
    for attempt in range(5000):
        row_stubs = np.concatenate([np.full(d, i, dtype=np.int32) for i, d in enumerate(row_degs)])
        rng.shuffle(row_stubs)
        cols = row_stubs.reshape(n_c, col_w)
        # Check distinct rows per column
        ok = True
        for c in range(n_c):
            if len(set(cols[c])) < col_w:
                ok = False
                break
        if not ok:
            continue
        H = np.zeros((m_c, n_c), dtype=np.uint8)
        for c in range(n_c):
            H[cols[c], c] = 1
        if gf2_rank(H) == m_c:
            return H
    raise RuntimeError("Failed to generate classical LDPC matrix")


def hx_to_hypergraph_csr(Hx):
    """
    Convert binary matrix Hx (Ns x n) into CSR arrays for the C simulation engine:
      - edge_ptr (n+1), edge_spins (nnz): spins belonging to each interaction i
      - spin_ptr (Ns+1), spin_edges (nnz): interactions incident to each spin alpha
    """
    Hx = np.array(Hx, dtype=np.uint8) & 1
    Ns, n = Hx.shape
    edge_ptr = np.zeros(n + 1, dtype=np.int32)
    edge_spins_list = []
    for i in range(n):
        sp = np.flatnonzero(Hx[:, i]).astype(np.int32)
        edge_spins_list.append(sp)
        edge_ptr[i + 1] = edge_ptr[i] + len(sp)
    edge_spins = np.concatenate(edge_spins_list).astype(np.int32)

    spin_ptr = np.zeros(Ns + 1, dtype=np.int32)
    spin_edges_list = []
    for a in range(Ns):
        ed = np.flatnonzero(Hx[a, :]).astype(np.int32)
        spin_edges_list.append(ed)
        spin_ptr[a + 1] = spin_ptr[a] + len(ed)
    spin_edges = np.concatenate(spin_edges_list).astype(np.int32)

    return Ns, n, edge_ptr, edge_spins, spin_ptr, spin_edges


if __name__ == "__main__":
    print("=== Verifying IBM BB Family ===")
    for name, (l, m, a_t, b_t) in IBM_BB_SPECS.items():
        Hx, Hz, meta = build_bb_code(l, m, a_t, b_t)
        print(f"{name:12s}: n={meta['n']:3d}, k={meta['k']:2d}, Ns={meta['Ns']:3d}, "
              f"R={meta['R']:.4f}, kerHxT={meta['dim_ker_HxT']}, 4cyc={meta['n_4cycles']}, "
              f"col_w={meta['col_w']}, row_w={meta['row_w']}")
    print("\n=== Verifying Baxter-Wu Family ===")
    for L in [6, 9, 12, 15]:
        _, meta = build_baxter_wu(L)
        print(f"{meta['name']:15s}: Ns={meta['Ns']:3d}, n={meta['n']:3d}, q_gs={meta['q_gs']}")
    print("\n=== Verifying Constant-Rate HGP Family ===")
    for scale in [1, 2, 3, 4]:
        # Classical rate 1/2: m_c = 2*scale (or 3*scale), n_c = 4*scale (or 6*scale)
        # With col_w=3, row_w=6: m_c = 3*scale, n_c = 6*scale -> k_c = 3*scale
        # Wait: R_HGP = k_c^2 / (n_c^2 + m_c^2) = 9 / (36 + 9) = 9/45 = 1/5 = 0.20 EXACTLY!
        m_c, n_c = 3 * scale, 6 * scale
        if scale == 1:
            # 3x6 with col_w=3 has all columns identical; use col_w=2 for scale=1 or start at scale=2
            continue
        Hc = build_classical_ldpc_matrix(m_c, n_c, col_w=3, seed=100 + scale)
        _, _, meta = build_hgp_code(Hc)
        print(f"HGP(scale={scale}): n={meta['n']:4d}, k={meta['k']:3d}, Ns={meta['Ns']:3d}, "
              f"R={meta['R']:.4f}, col_w={meta['col_w']}, row_w={meta['row_w']}")
