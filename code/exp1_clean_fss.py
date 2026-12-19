"""
Experiment 1A: Clean (p = 0) Finite-Size Scaling & First-Order Phase Transition Analysis
Compares THREE regular (c=6, p=3) dual spin families:
  1. 2D Local Color Code / Baxter-Wu (L=6, 9, 12, 15; q=4, continuous 4-state Potts)
  2. IBM Bivariate Bicycle (BB) family (BB_72..BB_432, isotropic BB_648_2d, and k=0 controls BB_200_k0, BB_392_k0)
  3. True Expander Random-Regular (c=6, p=3) hypergraphs (Ns=36, 72, 108, 144, 216)

Uses C-accelerated Parallel Tempering + Ferrenberg-Swendsen Multi-Histogram Reweighting (WHAM)
to extract high-precision:
  - beta_c(N) (both C_V peak and equal-height coexistence beta_eq)
  - C_V^max / N and C_V^max / N^2
  - Energy Binder cumulant minimum V4^min(N)
  - Equal-height coexistence bimodal P(e), latent heat Delta_e(N), and free-energy barrier Delta_F_barrier(N)
  - Comparison against exact Bethe-lattice first-order prediction and rate-shift law:
      beta_c(N) = beta_c(inf) - (k ln 2) / (2 N Delta_e)

Saves complete results to data/exp1a_clean_fss.json.
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from codes import (
    IBM_BB_SPECS,
    build_bb_code,
    build_baxter_wu,
    build_random_regular_3spin,
)
from mc_wrapper import (
    SpinModel,
    wham_equal_height_barrier,
    wham_observables,
    wham_reweight,
)


def solve_bethe_clean(c=6, p=3):
    """Exact Bethe-Peierls solution for clean (c, p) p-spin model."""
    # Fixed point: m = tanh((c-1) * atanh(tanh(K) * m^(p-1)))
    def free_energy_density_per_spin(K, m):
        # n/Ns = c/p = 2 for (6,3)
        # f = -ln Z / Ns (so ln Z / Ns = -f)
        # Using exact normalized message formula:
        u = np.tanh(K) * (m ** (p - 1))
        lnZ_fac = np.log(np.cosh(K)) + np.log(1.0 + np.tanh(K) * (m ** p))
        lnZ_var = np.log((0.5 * (1 + u)) ** c + (0.5 * (1 - u)) ** c)
        lnZ_edge = np.log(0.5 * (1 + m * u))
        return (c / p) * lnZ_fac + lnZ_var - c * lnZ_edge  # ln Z / Ns

    def energy_per_spin(K, m):
        # <e> = -(c/p) * (tanh(K) + m^p) / (1 + tanh(K) m^p)
        tk = np.tanh(K)
        return -(c / p) * (tk + m ** p) / (1.0 + tk * (m ** p))

    # Find spinodal K_d and first-order K_c
    def find_fm_m(K):
        m = 0.9999
        for _ in range(5000):
            u = np.tanh(K) * (m ** (p - 1))
            m_new = np.tanh((c - 1) * np.arctanh(min(u, 1 - 1e-15)))
            if abs(m_new - m) < 1e-14:
                return m_new
            m = m_new
        return m

    # Bisect K_d
    lo, hi = 0.25, 0.45
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if find_fm_m(mid) > 0.1:
            hi = mid
        else:
            lo = mid
    K_d = hi
    m_d = find_fm_m(K_d)

    # Bisect K_c where phi_FM(K) == phi_PM(K)
    lo, hi = K_d, 0.55
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        m = find_fm_m(mid)
        dphi = free_energy_density_per_spin(mid, m) - free_energy_density_per_spin(mid, 0.0)
        if dphi > 0:
            hi = mid
        else:
            lo = mid
    K_c = 0.5 * (lo + hi)
    m_c = find_fm_m(K_c)
    e_fm = energy_per_spin(K_c, m_c)
    e_pm = energy_per_spin(K_c, 0.0)
    de = e_pm - e_fm
    return {
        "K_d": float(K_d), "m_d": float(m_d),
        "K_c": float(K_c), "m_c": float(m_c),
        "e_FM": float(e_fm), "e_PM": float(e_pm),
        "Delta_e": float(de),
        "Cv_over_N2_asymp": float(0.25 * (K_c ** 2) * (de ** 2)),
    }


def run_single_system(task):
    """Run high-precision PT + WHAM on one system."""
    family, label, Hx, meta, betas, n_therm, n_meas, sweeps_per_swap, seed = task
    t0 = time.time()
    sm = SpinModel(Hx)
    # Run TWO independent PT seeds (one half-planted, one all-random) to verify ergodicity!
    res1 = sm.parallel_tempering(betas, n_therm=n_therm, n_meas=n_meas,
                                 sweeps_per_swap=sweeps_per_swap, init_mode=0, seed=seed)
    res2 = sm.parallel_tempering(betas, n_therm=n_therm, n_meas=n_meas,
                                 sweeps_per_swap=sweeps_per_swap, init_mode=2, seed=seed + 7777)

    # Check consistency between independent runs
    max_e_diff = float(np.max(np.abs(res1["e_mean"] - res2["e_mean"])))
    hist_E_comb = res1["hist_E"] + res2["hist_E"]

    # WHAM multi-histogram reweighting
    E_nz, log_g, _ = wham_reweight(betas, hist_E_comb, sm.n)
    b_fine = np.linspace(betas[0], betas[-1], 1500)
    e_f, cv_f, v4_f = wham_observables(E_nz, log_g, b_fine, sm.Ns)

    i_cv = int(np.argmax(cv_f))
    i_v4 = int(np.argmin(v4_f))
    beta_cv = float(b_fine[i_cv])
    cv_max = float(cv_f[i_cv])
    v4_min = float(v4_f[i_v4])
    beta_v4 = float(b_fine[i_v4])

    # Equal-height barrier
    eq = wham_equal_height_barrier(E_nz, log_g, float(betas[0]), float(betas[-1]))
    barrier_info = None
    if eq is not None:
        barrier_info = {
            "beta_eq": eq["beta_eq"],
            "barrier": eq["barrier"],
            "e_FM": eq["E_FM"] / sm.Ns,
            "e_PM": eq["E_PM"] / sm.Ns,
            "Delta_e": (eq["E_PM"] - eq["E_FM"]) / sm.Ns,
            "peak_diff": eq["peak_diff"],
            "e_grid": (eq["E_nz"] / sm.Ns).tolist(),
            "P_eq": eq["P_eq"].tolist(),
        }

    # Subsample smooth WHAM curves (150 points) for plotting
    b_plot = np.linspace(betas[0], betas[-1], 150)
    e_p, cv_p, v4_p = wham_observables(E_nz, log_g, b_plot, sm.Ns)

    # Also compute jackknife / run-1 vs run-2 uncertainty on Cv_max and barrier
    E1, lg1, _ = wham_reweight(betas, res1["hist_E"], sm.n)
    E2, lg2, _ = wham_reweight(betas, res2["hist_E"], sm.n)
    _, cv1, v41 = wham_observables(E1, lg1, b_fine, sm.Ns)
    _, cv2, v42 = wham_observables(E2, lg2, b_fine, sm.Ns)
    eq1 = wham_equal_height_barrier(E1, lg1, float(betas[0]), float(betas[-1]))
    eq2 = wham_equal_height_barrier(E2, lg2, float(betas[0]), float(betas[-1]))
    cv_err = 0.5 * abs(float(np.max(cv1)) - float(np.max(cv2)))
    beta_cv_err = 0.5 * abs(float(b_fine[np.argmax(cv1)]) - float(b_fine[np.argmax(cv2)]))
    bar_err = (0.5 * abs(eq1["barrier"] - eq2["barrier"])) if (eq1 and eq2) else None

    dt = time.time() - t0
    out = {
        "family": family,
        "label": label,
        "meta": meta,
        "Ns": sm.Ns,
        "n": sm.n,
        "elapsed_s": round(dt, 2),
        "min_swap_acc": float(min(res1["swap_acc"].min(), res2["swap_acc"].min())),
        "max_e_diff_2runs": max_e_diff,
        "beta_cv": beta_cv,
        "beta_cv_err": beta_cv_err,
        "cv_max_per_spin": cv_max,
        "cv_max_err": cv_err,
        "cv_max_over_N2": cv_max / sm.Ns,
        "v4_min": v4_min,
        "beta_v4": beta_v4,
        "barrier_info": barrier_info,
        "barrier_err": bar_err,
        "curves": {
            "beta": b_plot.tolist(),
            "e": e_p.tolist(),
            "cv_per_spin": cv_p.tolist(),
            "v4": v4_p.tolist(),
        },
    }
    b_str = f"{barrier_info['barrier']:.3f}±{bar_err:.3f}" if (barrier_info and bar_err is not None) else "unimodal"
    de_str = f"{barrier_info['Delta_e']:.3f}" if barrier_info else "N/A"
    print(f"[{family:10s}] {label:14s} Ns={sm.Ns:3d} k={meta.get('k', 2*meta.get('dim_ker_HxT',0)):2d} "
          f"| b_cv={beta_cv:.4f}±{beta_cv_err:.4f} | Cv/N={cv_max:6.2f} (Cv/N^2={cv_max/sm.Ns:.5f}) "
          f"| V4min={v4_min:.4f} | dF={b_str} | de={de_str} | swap>={out['min_swap_acc']:.2f} "
          f"| dE2={max_e_diff:.4f} ({dt:.1f}s)", flush=True)
    return out


def main():
    bethe = solve_bethe_clean(6, 3)
    print("=== Exact Clean (c=6, p=3) Bethe Lattice Reference ===")
    print(json.dumps(bethe, indent=2), flush=True)

    tasks = []

    # 1. 2D Baxter-Wu / Color Code (continuous 4-state Potts)
    for L, R_rep, nm in [(6, 20, 40000), (9, 24, 40000), (12, 30, 40000), (15, 36, 40000)]:
        Hx, meta = build_baxter_wu(L)
        betas = np.linspace(0.30, 0.56, R_rep)
        tasks.append(("BaxterWu", f"BW_{L}x{L}", Hx, meta, betas, 8000, nm, 2, 100 + L))

    # 2. IBM Bivariate Bicycle family + isotropic 2D & k=0 falsification controls
    bb_run_list = [
        ("BB_72",      24, 0.22, 0.52, 50000, 1),
        ("BB_90",      24, 0.25, 0.54, 50000, 1),
        ("BB_108",     28, 0.26, 0.54, 50000, 1),
        ("BB_144",     32, 0.28, 0.54, 50000, 2),
        ("BB_216",     36, 0.30, 0.54, 50000, 2),
        ("BB_288",     40, 0.32, 0.54, 50000, 2),
        ("BB_288_std", 40, 0.30, 0.54, 50000, 2),
        ("BB_432",     48, 0.34, 0.54, 40000, 2),
        ("BB_648_2d",  56, 0.36, 0.54, 40000, 2),
        ("BB_200_k0",  36, 0.32, 0.56, 50000, 2),
        ("BB_392_k0",  48, 0.36, 0.56, 40000, 2),
    ]
    for idx, (name, R_rep, blo, bhi, nm, sw) in enumerate(bb_run_list):
        Hx, _, meta = build_bb_code(*IBM_BB_SPECS[name])
        betas = np.linspace(blo, bhi, R_rep)
        tasks.append(("BB", name, Hx, meta, betas, 10000, nm, sw, 200 + idx))

    # 3. Expander Random-Regular (c=6, p=3) hypergraphs
    for idx, (Ns, R_rep, nm, sw) in enumerate([(36, 24, 50000, 1), (72, 32, 50000, 2),
                                                (108, 36, 50000, 2), (144, 42, 45000, 2),
                                                (216, 48, 40000, 2)]):
        Hx, meta = build_random_regular_3spin(Ns, seed=500 + Ns)
        betas = np.linspace(0.32, 0.54, R_rep)
        tasks.append(("Expander", f"RR3_Ns{Ns}", Hx, meta, betas, 10000, nm, sw, 300 + idx))

    t_start = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(run_single_system, tasks):
            results.append(res)

    print(f"\nTotal clean FSS runtime: {time.time() - t_start:.1f}s")
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "exp1a_clean_fss.json")
    with open(out_path, "w") as f:
        json.dump({"bethe_clean": bethe, "systems": results}, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
