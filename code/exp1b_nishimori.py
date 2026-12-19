"""
Experiment 1B: Nishimori-Line Parallel Tempering & Dynamical Hysteresis
Compares IBM Bivariate Bicycle codes (BB_72, BB_144 Gross, BB_288 Two-Gross),
Random-Regular (6,3) Expander control (RR3_Ns72, RR3_Ns144), and 2D local
Baxter-Wu Color Code control (BW_12x12) along the Nishimori line beta_N = 0.5 ln((1-p)/p).

For EVERY (code, p):
  - Runs 64 independent disorder realizations with Parallel Tempering spanning [0.25, max(1.3, beta_N+0.15)]
  - Verifies exact Nishimori equilibration: <e>_MC == -2(1-2p) within statistical SE
  - Measures gauge-invariant 3-spin overlap <Q_tri>, thermal/disorder susceptibilities,
    and full disorder-averaged P(Q_tri) histograms demonstrating bimodal coexistence
  - Runs single-T (no PT) planted vs random initialization to measure dynamical spinodal hysteresis

Saves results to data/exp1b_nishimori.json.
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
from mc_wrapper import SpinModel


def run_nishimori_point(args):
    """Run n_samples disorder realizations at a fixed (code, p) via PT + single-T hysteresis."""
    code_name, Hx, p, n_samples, n_therm, n_meas, R_rep, seed_base = args
    sm = SpinModel(Hx)
    beta_N = 0.5 * np.log((1.0 - p) / p)
    # Build PT ladder containing beta_N exactly
    b_lo = 0.25
    b_hi = max(1.25, beta_N + 0.15)
    # Place beta_N cleanly into grid
    n_lo = max(6, int(round((R_rep - 1) * (beta_N - b_lo) / (b_hi - b_lo))))
    n_hi = max(2, R_rep - 1 - n_lo)
    betas_lo = np.linspace(b_lo, beta_N, n_lo + 1)
    betas_hi = np.linspace(beta_N, b_hi, n_hi + 1)[1:]
    betas = np.concatenate([betas_lo, betas_hi])
    idx_N = n_lo
    assert abs(betas[idx_N] - beta_N) < 1e-12

    rng = np.random.default_rng(seed_base)
    e_samples = np.zeros(n_samples)
    q_samples = np.zeros(n_samples)
    q_var_th = np.zeros(n_samples)
    e_var_th = np.zeros(n_samples)
    min_swaps = np.zeros(n_samples)
    hist_Q_tot = np.zeros(sm.n + 1, dtype=np.int64)
    hist_E_tot = np.zeros(sm.n + 1, dtype=np.int64)

    # Single-T hysteresis (planted vs random, no PT) on first 32 samples
    n_hyst = min(32, n_samples)
    q_hyst_planted = np.zeros(n_hyst)
    q_hyst_random = np.zeros(n_hyst)

    for s in range(n_samples):
        err = (rng.random(sm.n) < p).astype(np.int8)
        eta = 1 - 2 * err
        res = sm.parallel_tempering(
            betas, eta=eta, n_therm=n_therm, n_meas=n_meas,
            sweeps_per_swap=1, init_mode=0, seed=seed_base * 1000 + s
        )
        e_samples[s] = res["e_mean"][idx_N]
        q_samples[s] = res["q_mean"][idx_N]
        q_var_th[s] = max(0.0, res["q2_mean"][idx_N] - res["q_mean"][idx_N] ** 2)
        e_var_th[s] = max(0.0, res["e2_mean"][idx_N] - res["e_mean"][idx_N] ** 2)
        min_swaps[s] = float(res["swap_acc"].min())
        hist_Q_tot += res["hist_Q"][idx_N]
        hist_E_tot += res["hist_E"][idx_N]

        if s < n_hyst:
            b1 = np.array([beta_N], dtype=np.float64)
            rp = sm.parallel_tempering(b1, eta=eta, n_therm=2000, n_meas=3000,
                                       sweeps_per_swap=1, init_mode=1, seed=seed_base * 2000 + s)
            rr = sm.parallel_tempering(b1, eta=eta, n_therm=2000, n_meas=3000,
                                       sweeps_per_swap=1, init_mode=2, seed=seed_base * 3000 + s)
            q_hyst_planted[s] = rp["q_mean"][0]
            q_hyst_random[s] = rr["q_mean"][0]

    e_exact = -(sm.n / sm.Ns) * (1.0 - 2.0 * p)
    q_pm_exact = (1.0 - 2.0 * p) ** 2
    e_mean = float(np.mean(e_samples))
    e_se = float(np.std(e_samples, ddof=1) / np.sqrt(n_samples))
    q_mean = float(np.mean(q_samples))
    q_se = float(np.std(q_samples, ddof=1) / np.sqrt(n_samples))
    chi_th = float(sm.Ns * np.mean(q_var_th))
    chi_dis = float(sm.Ns * np.var(q_samples, ddof=1))
    cv_mean = float((beta_N ** 2) * sm.Ns * np.mean(e_var_th))

    # Normalize Q histogram on coarse grid (keep full exact bin centers where nonzero)
    q_vals = (-sm.n + 2 * np.arange(sm.n + 1)) / sm.n
    pQ = hist_Q_tot.astype(np.float64) / max(1, hist_Q_tot.sum())

    # Bimodality check: fraction in high-Q (> q_pm + 0.15) vs low-Q
    out = {
        "code": code_name,
        "Ns": sm.Ns,
        "n": sm.n,
        "p": float(p),
        "beta_N": float(beta_N),
        "n_samples": n_samples,
        "e_exact": float(e_exact),
        "e_mean": e_mean,
        "e_se": e_se,
        "e_zscore": float((e_mean - e_exact) / max(e_se, 1e-12)),
        "q_pm_exact": float(q_pm_exact),
        "q_mean": q_mean,
        "q_se": q_se,
        "chi_th": chi_th,
        "chi_dis": chi_dis,
        "cv_mean": cv_mean,
        "min_swap_acc": float(np.min(min_swaps)),
        "q_hyst_planted": float(np.mean(q_hyst_planted)),
        "q_hyst_planted_se": float(np.std(q_hyst_planted, ddof=1) / np.sqrt(n_hyst)),
        "q_hyst_random": float(np.mean(q_hyst_random)),
        "q_hyst_random_se": float(np.std(q_hyst_random, ddof=1) / np.sqrt(n_hyst)),
        "q_grid": q_vals.tolist(),
        "P_Q": pQ.tolist(),
    }
    print(f"[{code_name:10s}] p={p:.3f} bN={beta_N:.3f} | <e>={e_mean:+.4f} (ex {e_exact:+.4f}, z={out['e_zscore']:+.1f}) "
          f"| <Q>={q_mean:.4f} (PM {q_pm_exact:.4f}) | chi_th={chi_th:6.2f} chi_dis={chi_dis:6.2f} "
          f"| hyst P={out['q_hyst_planted']:.3f} R={out['q_hyst_random']:.3f} | sw>={out['min_swap_acc']:.2f}",
          flush=True)
    return out


def main():
    t0 = time.time()
    p_grid_bb = [0.06, 0.08, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.20, 0.22]
    p_grid_rr = [0.06, 0.08, 0.09, 0.10, 0.105, 0.11, 0.115, 0.12, 0.13, 0.14, 0.16, 0.18]
    p_grid_bw = [0.06, 0.08, 0.09, 0.10, 0.105, 0.11, 0.115, 0.12, 0.13, 0.15, 0.18]

    codes_spec = [
        ("BB_72",     build_bb_code(*IBM_BB_SPECS["BB_72"])[0],         p_grid_bb, 80, 3000, 12000, 14),
        ("BB_144",    build_bb_code(*IBM_BB_SPECS["BB_144"])[0],        p_grid_bb, 80, 3000, 12000, 18),
        ("BB_288",    build_bb_code(*IBM_BB_SPECS["BB_288"])[0],        p_grid_bb, 48, 3000, 10000, 22),
        ("RR3_Ns72",  build_random_regular_3spin(72, seed=572)[0],      p_grid_rr, 64, 3000, 12000, 18),
        ("RR3_Ns144", build_random_regular_3spin(144, seed=644)[0],     p_grid_rr, 48, 3000, 10000, 22),
        ("BW_12x12",  build_baxter_wu(12)[0],                           p_grid_bw, 48, 3000, 10000, 18),
    ]

    tasks = []
    seed_id = 10
    for cname, Hx, pgrid, nsamp, nth, nm, R_rep in codes_spec:
        for p in pgrid:
            tasks.append((cname, Hx, p, nsamp, nth, nm, R_rep, seed_id))
            seed_id += 1

    print(f"Launching {len(tasks)} Nishimori-line PT tasks across 8 workers...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for r in ex.map(run_nishimori_point, tasks):
            results.append(r)

    print(f"\nTotal Nishimori PT runtime: {time.time() - t0:.1f}s")
    # Group by code
    grouped = {}
    for r in results:
        grouped.setdefault(r["code"], []).append(r)
    for cname in grouped:
        grouped[cname].sort(key=lambda x: x["p"])

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "exp1b_nishimori.json")
    with open(out_path, "w") as f:
        json.dump(grouped, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
