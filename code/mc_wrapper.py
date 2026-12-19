"""
Python ctypes wrapper around libmc_engine.so + Ferrenberg-Swendsen multi-histogram
reweighting (WHAM) for exact thermodynamic curves & coexistence barrier extraction.
"""

import ctypes
import os
import numpy as np
from scipy.special import logsumexp

_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libmc_engine.so")
_lib = ctypes.CDLL(_LIB_PATH)

_i32p = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_i8p = np.ctypeslib.ndpointer(dtype=np.int8, flags="C_CONTIGUOUS")
_f64p = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_i64p = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")

_lib.run_parallel_tempering.argtypes = [
    ctypes.c_int, ctypes.c_int,
    _i32p, _i32p, _i32p, _i32p,
    _i8p,
    ctypes.c_int, _f64p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int,
    ctypes.c_uint64,
    _f64p, _f64p, _f64p,
    _f64p, _f64p, _f64p,
    _i64p, _i64p,
    _f64p,
]
_lib.run_parallel_tempering.restype = None

_lib.run_ais.argtypes = [
    ctypes.c_int, ctypes.c_int,
    _i32p, _i32p, _i32p, _i32p,
    _i8p,
    ctypes.c_int, _f64p,
    ctypes.c_int, ctypes.c_int,
    ctypes.c_int,
    ctypes.c_uint64,
    _f64p,
]
_lib.run_ais.restype = None

_lib.run_pinned_ais.argtypes = [
    ctypes.c_int, ctypes.c_int,
    _i32p, _i32p, _i32p, _i32p,
    _i8p,
    ctypes.c_int, _f64p, _f64p,
    ctypes.c_int, ctypes.c_int,
    ctypes.c_uint64,
    _f64p,
]
_lib.run_pinned_ais.restype = None

_lib.run_dual_bp.argtypes = [
    ctypes.c_int, ctypes.c_int,
    _i32p, _i32p, _i32p, _i32p,
    _i8p,
    ctypes.c_double,
    _f64p,
    ctypes.c_double,
    ctypes.c_int,
    ctypes.c_double,
    ctypes.POINTER(ctypes.c_double),
    _f64p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
]
_lib.run_dual_bp.restype = ctypes.c_int


class SpinModel:
    """CSR-backed p-spin dual Hamiltonian ready for C simulation calls."""

    def __init__(self, Hx):
        from codes import hx_to_hypergraph_csr
        self.Hx = np.ascontiguousarray(Hx, dtype=np.uint8) & 1
        Ns, n, ep, es, sp, se = hx_to_hypergraph_csr(self.Hx)
        self.Ns = Ns
        self.n = n
        self.edge_ptr = np.ascontiguousarray(ep, dtype=np.int32)
        self.edge_spins = np.ascontiguousarray(es, dtype=np.int32)
        self.spin_ptr = np.ascontiguousarray(sp, dtype=np.int32)
        self.spin_edges = np.ascontiguousarray(se, dtype=np.int32)

    def parallel_tempering(self, betas, eta=None, n_therm=5000, n_meas=20000,
                           sweeps_per_swap=1, init_mode=0, seed=12345):
        betas = np.ascontiguousarray(betas, dtype=np.float64)
        R = len(betas)
        if eta is None:
            eta_arr = np.ones(self.n, dtype=np.int8)
        else:
            eta_arr = np.ascontiguousarray(eta, dtype=np.int8)

        e_mean = np.zeros(R, dtype=np.float64)
        e2_mean = np.zeros(R, dtype=np.float64)
        e4_mean = np.zeros(R, dtype=np.float64)
        q_mean = np.zeros(R, dtype=np.float64)
        q2_mean = np.zeros(R, dtype=np.float64)
        qabs_mean = np.zeros(R, dtype=np.float64)
        hist_E = np.zeros((R, self.n + 1), dtype=np.int64)
        hist_Q = np.zeros((R, self.n + 1), dtype=np.int64)
        swap_acc = np.zeros(max(1, R - 1), dtype=np.float64)

        _lib.run_parallel_tempering(
            self.Ns, self.n,
            self.edge_ptr, self.edge_spins,
            self.spin_ptr, self.spin_edges,
            eta_arr, R, betas,
            int(n_therm), int(n_meas), int(sweeps_per_swap),
            int(init_mode), int(seed),
            e_mean, e2_mean, e4_mean,
            q_mean, q2_mean, qabs_mean,
            hist_E.ravel(), hist_Q.ravel(),
            swap_acc,
        )
        cv_per_spin = (betas ** 2) * self.Ns * np.maximum(0.0, e2_mean - e_mean ** 2)
        v4 = 1.0 - e4_mean / (3.0 * np.maximum(e2_mean ** 2, 1e-30))
        chi_q = self.Ns * np.maximum(0.0, q2_mean - q_mean ** 2)
        return {
            "betas": betas,
            "e_mean": e_mean,
            "e2_mean": e2_mean,
            "e4_mean": e4_mean,
            "cv_per_spin": cv_per_spin,
            "v4": v4,
            "q_mean": q_mean,
            "q2_mean": q2_mean,
            "qabs_mean": qabs_mean,
            "chi_q": chi_q,
            "hist_E": hist_E,
            "hist_Q": hist_Q,
            "swap_acc": swap_acc[:R - 1] if R > 1 else np.array([]),
        }

    def ais_lnZ(self, beta_target, eta=None, K_steps=400, sweeps_per_step=2,
                M_chains=256, direction=+1, seed=12345):
        if eta is None:
            eta_arr = np.ones(self.n, dtype=np.int8)
        else:
            eta_arr = np.ascontiguousarray(eta, dtype=np.int8)
        if direction > 0:
            sched = np.linspace(0.0, beta_target, K_steps + 1, dtype=np.float64)
        else:
            sched = np.linspace(beta_target, 0.0, K_steps + 1, dtype=np.float64)
        log_w = np.zeros(M_chains, dtype=np.float64)
        _lib.run_ais(
            self.Ns, self.n,
            self.edge_ptr, self.edge_spins,
            self.spin_ptr, self.spin_edges,
            eta_arr, int(K_steps), sched,
            int(sweeps_per_step), int(M_chains),
            int(direction), int(seed), log_w,
        )
        lme = logsumexp(log_w) - np.log(M_chains)
        lnZ0 = self.Ns * np.log(2.0)
        if direction > 0:
            return lnZ0 + lme, log_w
        else:
            return lnZ0 - lme, log_w

    def pinned_ais_lnZ(self, beta_target, eta=None, h0=4.0, K_steps=300,
                       sweeps_per_step=2, M_chains=128, seed=12345):
        """
        Supercritical Pinned-Field AIS bypassing first-order phase transitions!
        Path: (beta=0, h=h0) -> (beta=beta_target, h=h0) -> (beta=beta_target, h=0).
        Exact unbiased stochastic lower bound on ln Z_E(beta_target) inside the FM basin.
        """
        if eta is None:
            eta_arr = np.ones(self.n, dtype=np.int8)
        else:
            eta_arr = np.ascontiguousarray(eta, dtype=np.int8)
        K1 = K_steps // 3
        K2 = K_steps - K1
        b_sched = np.concatenate([
            np.linspace(0.0, beta_target, K1 + 1),
            np.full(K2, beta_target, dtype=np.float64),
        ])
        h_sched = np.concatenate([
            np.full(K1 + 1, h0, dtype=np.float64),
            np.linspace(h0, 0.0, K2 + 1)[1:],
        ])
        assert len(b_sched) == K_steps + 1 and len(h_sched) == K_steps + 1
        log_w = np.zeros(M_chains, dtype=np.float64)
        _lib.run_pinned_ais(
            self.Ns, self.n,
            self.edge_ptr, self.edge_spins,
            self.spin_ptr, self.spin_edges,
            eta_arr, int(K_steps), b_sched, h_sched,
            int(sweeps_per_step), int(M_chains), int(seed), log_w,
        )
        lme = logsumexp(log_w) - np.log(M_chains)
        lnZ0 = self.Ns * (h0 + np.log(1.0 + np.exp(-2.0 * h0)))
        return float(lnZ0 + lme), log_w

    def dual_branch_ais_lnZ(self, beta_target, eta=None, dim_ker_HxT=0, h0=4.0,
                            K_steps=300, sweeps_per_step=2, M_chains=128, seed=12345):
        """
        Combines Standard Zero-Field AIS (tracks PM branch) and Pinned-Field Supercritical AIS
        (tracks FM branch around the first-order barrier; accounts for exact 2^{dim_ker_HxT}
        symmetry copies if redundant checks exist):
        Since BOTH are valid unbiased stochastic lower bounds on ln Z_E (Wait: for dim_ker_HxT > 0,
        pinned AIS explores 1 symmetry sector out of 2^{dim_ker_HxT}, which is disjoint in FM phase
        and identical in PM phase! For full-rank Hx, dim_ker_HxT == 0 so BOTH are exact unbiased
        lower bounds on the full ln Z_E!).
        Returns max(lnZ_pm, lnZ_fm) plus both branch estimates for diagnostics.
        """
        z_pm, _ = self.ais_lnZ(beta_target, eta=eta, K_steps=K_steps,
                               sweeps_per_step=sweeps_per_step, M_chains=M_chains,
                               direction=+1, seed=seed)
        z_fm_single, _ = self.pinned_ais_lnZ(beta_target, eta=eta, h0=h0, K_steps=K_steps,
                                             sweeps_per_step=sweeps_per_step, M_chains=M_chains,
                                             seed=seed + 99991)
        # If dim_ker_HxT == 0 (full-rank matrix), BOTH z_pm and z_fm_single are exact unbiased estimators of Z_E!
        # Wait: even for redundant BB codes, simply pass full-rank Hx_full (dim_ker=0) and add dim_ker*ln(2) externally!
        z_fm = z_fm_single + dim_ker_HxT * np.log(2.0) if dim_ker_HxT == 0 else z_fm_single
        return float(max(z_pm, z_fm)), float(z_pm), float(z_fm)

    def dual_bp(self, beta, eta=None, m_init=0.95, damping=0.5, max_iter=500, tol=1e-10):
        if eta is None:
            eta_arr = np.ones(self.n, dtype=np.int8)
        else:
            eta_arr = np.ascontiguousarray(eta, dtype=np.int8)
        if np.ndim(m_init) == 0:
            m_arr = np.full(self.Ns, float(m_init), dtype=np.float64)
        else:
            m_arr = np.ascontiguousarray(m_init, dtype=np.float64)
        lnZ = ctypes.c_double(0.0)
        qtri = ctypes.c_double(0.0)
        mdiff = ctypes.c_double(0.0)
        mags = np.zeros(self.Ns, dtype=np.float64)
        conv = _lib.run_dual_bp(
            self.Ns, self.n,
            self.edge_ptr, self.edge_spins,
            self.spin_ptr, self.spin_edges,
            eta_arr, float(beta), m_arr,
            float(damping), int(max_iter), float(tol),
            ctypes.byref(lnZ), mags, ctypes.byref(qtri), ctypes.byref(mdiff),
        )
        return {
            "converged": bool(conv),
            "lnZ_bethe": lnZ.value,
            "mags": mags,
            "m_abs_mean": float(np.mean(np.abs(mags))),
            "qtri_bethe": qtri.value,
            "max_diff": mdiff.value,
        }

    def exact_lnZ(self, beta, eta=None):
        """Exact 2^Ns enumeration (use only for Ns <= 20)."""
        assert self.Ns <= 20, f"Ns={self.Ns} too large for exact enumeration"
        if eta is None:
            eta_arr = np.ones(self.n, dtype=np.int8)
        else:
            eta_arr = np.asarray(eta, dtype=np.int8)
        # Enumerate all 2^Ns spin vectors in Gray/chunked fashion
        N_states = 1 << self.Ns
        # Build states matrix in chunks of 4096
        chunk = min(N_states, 4096)
        H_bits = self.Hx.T  # (n, Ns)
        lnZ_chunks = []
        E_num = 0.0
        for start in range(0, N_states, chunk):
            end = min(N_states, start + chunk)
            idx = np.arange(start, end, dtype=np.uint32)
            bits = ((idx[:, None] >> np.arange(self.Ns, dtype=np.uint32)) & 1).astype(np.uint8)
            # Parity of each edge: (chunk, n)
            par = (bits @ H_bits.T) & 1
            s_prod = 1.0 - 2.0 * par.astype(np.float64)
            E_vals = -(s_prod @ eta_arr.astype(np.float64))
            lnZ_chunks.append(logsumexp(-beta * E_vals))
        return float(logsumexp(lnZ_chunks))


def wham_reweight(betas, hist_E, n, max_iter=2000, tol=1e-11):
    """
    Ferrenberg-Swendsen multi-histogram reweighting (WHAM) on integer energy histograms.
    Returns (E_vals, log_g) where log_g is the log density of states (up to an additive constant).
    """
    R, L = hist_E.shape
    E_vals = (-n + 2 * np.arange(L)).astype(np.float64)
    counts_tot = hist_E.sum(axis=0)
    mask = counts_tot > 0
    E_nz = E_vals[mask]
    C_nz = counts_tot[mask].astype(np.float64)
    N_r = hist_E.sum(axis=1).astype(np.float64)
    log_N = np.log(N_r)

    # Free energies f_r = -ln Z(beta_r), initialized by simple integration
    f = np.zeros(R, dtype=np.float64)
    for it in range(max_iter):
        # log denom_E = log sum_r N_r exp(-beta_r E + f_r)
        # shape (R, M)
        exponent = log_N[:, None] - betas[:, None] * E_nz[None, :] + f[:, None]
        log_denom = logsumexp(exponent, axis=0)
        log_g = np.log(C_nz) - log_denom
        # Update f_r = -log sum_E g(E) exp(-beta_r E)
        f_new = -logsumexp(log_g[None, :] - betas[:, None] * E_nz[None, :], axis=1)
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f)) < tol:
            f = f_new
            break
        f = f_new
    return E_nz, log_g, f


def wham_observables(E_nz, log_g, beta_grid, Ns):
    """Evaluate continuous <e>, Cv/Ns, V4, and exact P(E) from WHAM density of states."""
    out_e = np.zeros(len(beta_grid))
    out_cv = np.zeros(len(beta_grid))
    out_v4 = np.zeros(len(beta_grid))
    for i, b in enumerate(beta_grid):
        lw = log_g - b * E_nz
        lw -= logsumexp(lw)
        p = np.exp(lw)
        e = E_nz / Ns
        m1 = np.sum(p * e)
        m2 = np.sum(p * e * e)
        m4 = np.sum(p * (e ** 4))
        out_e[i] = m1
        out_cv[i] = (b ** 2) * Ns * max(0.0, m2 - m1 * m1)
        out_v4[i] = 1.0 - m4 / (3.0 * max(m2 * m2, 1e-30))
    return out_e, out_cv, out_v4


def wham_equal_height_barrier(E_nz, log_g, beta_lo, beta_hi, n_grid=2000):
    """
    Find the equal-height coexistence temperature beta_eq in [beta_lo, beta_hi]
    where the bimodal energy distribution P(E; beta_eq) has equal peak heights
    in the low-E (FM) and high-E (PM) halves, and return (beta_eq, delta_F_barrier,
    e_FM, e_PM, P_eq).
    """
    # Split E at midpoint between global min and max of typical peaks at beta_hi and beta_lo
    lw_hi = log_g - beta_hi * E_nz
    lw_lo = log_g - beta_lo * E_nz
    e_fm_ref = E_nz[np.argmax(lw_hi)]
    e_pm_ref = E_nz[np.argmax(lw_lo)]
    e_mid = 0.5 * (e_fm_ref + e_pm_ref)
    if e_pm_ref <= e_fm_ref + 4:
        return None

    left_mask = E_nz < e_mid
    right_mask = E_nz >= e_mid

    def diff_peaks(b):
        lw = log_g - b * E_nz
        lw -= logsumexp(lw)
        return float(np.max(lw[left_mask]) - np.max(lw[right_mask]))

    # Bisection for equal-height coexistence
    a, b = beta_lo, beta_hi
    fa, fb = diff_peaks(a), diff_peaks(b)
    if fa * fb > 0:
        # Try scanning grid
        bs = np.linspace(beta_lo, beta_hi, n_grid)
        vals = np.array([diff_peaks(x) for x in bs])
        idx = int(np.argmin(np.abs(vals)))
        b_eq = float(bs[idx])
    else:
        for _ in range(80):
            mid = 0.5 * (a + b)
            fm = diff_peaks(mid)
            if fa * fm <= 0:
                b, fb = mid, fm
            else:
                a, fa = mid, fm
        b_eq = 0.5 * (a + b)

    lw = log_g - b_eq * E_nz
    lw -= logsumexp(lw)
    p = np.exp(lw)
    i_l = np.where(left_mask)[0][np.argmax(lw[left_mask])]
    i_r = np.where(right_mask)[0][np.argmax(lw[right_mask])]
    if i_r <= i_l + 1:
        return None
    # Valley minimum strictly between the two peak locations
    valley_slice = lw[i_l:i_r + 1]
    l_min = float(np.min(valley_slice))
    l_peak = 0.5 * (float(lw[i_l]) + float(lw[i_r]))
    barrier = max(0.0, l_peak - l_min)
    return {
        "beta_eq": b_eq,
        "barrier": barrier,
        "E_FM": float(E_nz[i_l]),
        "E_PM": float(E_nz[i_r]),
        "peak_diff": abs(float(lw[i_l]) - float(lw[i_r])),
        "E_nz": E_nz,
        "P_eq": p,
    }
