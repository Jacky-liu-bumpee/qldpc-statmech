#!/usr/bin/env python3
"""
Generate TWO ultra-compact, dense, publication-grade 1x3 quantitative figures
for the streamlined ~12-page Physical Review term paper:
  1) figures/fig3_compact_first_order.pdf   (Contribution 1: Landau-Bethe + PT/WHAM FSS + Theorem 1)
  2) figures/fig5_compact_two_barriers.pdf  (Contribution 2: Theorem 2 + Prop. 2 Bifurcation + MC Hysteresis)

All conceptual / schematic illustrations in the paper use verified CC BY 4.0
published vector graphics (zero self-drawn cartoons).
"""

import json
import os
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(_ROOT, "figures")
DATA_DIR = os.path.join(_ROOT, "data")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "axes.labelsize": 7.8,
    "axes.titlesize": 7.8,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.1,
    "axes.linewidth": 0.75,
    "lines.linewidth": 1.35,
    "lines.markersize": 3.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

# Colorblind-safe Okabe-Ito inspired palette
C_BLUE   = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN  = "#009E73"
C_PURPLE = "#882255"
C_SKY    = "#56B4E9"
C_GOLD   = "#E69F00"
C_DARK   = "#222222"
C_GRAY   = "#666666"


# ==============================================================================
# Exact Bethe free-energy helpers for regular (c, p) spin model
# ==============================================================================
def bethe_h_of_m(m, K, c, p):
    u = np.tanh(K) * (m ** (p - 1))
    return np.arctanh(m) - (c - 1) * np.arctanh(u)


def bethe_M_of_m(m, K, p):
    u = np.tanh(K) * (m ** (p - 1))
    return (m + u) / (1.0 + m * u)


def bethe_delta_f_curve(K, c, p, m_grid):
    h_vals = bethe_h_of_m(m_grid, K, c, p)
    M_vals = bethe_M_of_m(m_grid, K, p)
    df = np.zeros_like(m_grid)
    idx0 = np.argmin(np.abs(m_grid))
    for i in range(idx0 + 1, len(m_grid)):
        df[i] = df[i - 1] + 0.5 * (h_vals[i] + h_vals[i - 1]) * (M_vals[i] - M_vals[i - 1])
    for i in range(idx0 - 1, -1, -1):
        df[i] = df[i + 1] + 0.5 * (h_vals[i] + h_vals[i + 1]) * (M_vals[i] - M_vals[i + 1])
    return M_vals, df


# ==============================================================================
# FIGURE 3: Compact 1x3 Strip — Landau-Bethe + PT/WHAM FSS + Code-Rate Shift
# ==============================================================================
def make_fig3_compact_first_order():
    with open(os.path.join(DATA_DIR, "exp1a_clean_fss.json")) as f:
        d1a = json.load(f)
    sys_map = {s["label"]: s for s in d1a["systems"]}
    bethe = d1a["bethe_clean"]

    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.22))
    fig.subplots_adjust(wspace=0.36)

    # ------------------------------------------------------------------
    # Panel (a): Exact Landau-Bethe Free Energy (p=3 cubic vs p=2 quartic)
    # ------------------------------------------------------------------
    ax = axes[0]
    m_grid = np.linspace(-0.32, 0.996, 1200)
    m_grid = np.sort(np.unique(np.concatenate([m_grid, [0.0]])))

    curves = [
        (0.30,   6, 3, C_SKY,    "--", 1.25, r"$K=0.30$ (PM)"),
        (0.3517, 6, 3, C_GOLD,   "-.", 1.25, r"$K_d=0.352$ (spinodal)"),
        (0.4352, 6, 3, C_ORANGE, "-",  1.65, r"$K_c=0.435$ (coex.)"),
        (0.50,   6, 3, C_BLUE,   "-",  1.35, r"$K=0.50$ (FM)"),
        (0.42,   4, 2, C_PURPLE, ":",  1.35, r"$p=2$ Ising ($\mathbb{Z}_2$)"),
    ]
    for K, c_val, p_val, col, ls, lw, lbl in curves:
        M, df = bethe_delta_f_curve(K, c_val, p_val, m_grid)
        ax.plot(M, df, ls=ls, color=col, lw=lw, label=lbl)

    # Mark coexistence saddle & FM minimum
    M_c, df_c = bethe_delta_f_curve(0.435164, 6, 3, m_grid)
    mask_pos = (M_c > 0.1) & (M_c < 0.9)
    idx_bar = np.where(mask_pos)[0][np.argmax(df_c[mask_pos])]
    ax.plot(M_c[idx_bar], df_c[idx_bar], "x", color=C_ORANGE, ms=4.5, mew=1.3, zorder=7)
    ax.plot(0.0, 0.0, "o", color=C_DARK, ms=3.0, zorder=7)
    ax.plot(0.9839, 0.0, "o", color=C_ORANGE, ms=3.3, zorder=7)

    ax.axhline(0.0, color=C_GRAY, lw=0.5, ls=":")
    ax.axvline(0.0, color=C_GRAY, lw=0.5, ls=":")
    ax.annotate(r"$\Delta f_{\mathrm{b}}=0.0536$",
                xy=(M_c[idx_bar], df_c[idx_bar]), xytext=(0.14, 0.088),
                fontsize=6.2, color=C_ORANGE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", lw=0.75, color=C_ORANGE))

    ax.set_xlim(-0.26, 1.04)
    ax.set_ylim(-0.095, 0.118)
    ax.set_xlabel(r"Magnetization $M = \langle \sigma_\alpha \rangle$")
    ax.set_ylabel(r"$\Delta f_{\mathrm{Bethe}}(M)$")
    ax.set_title(r"(a) Cubic barrier ($p=3$ vs $p=2$)", pad=4)
    ax.legend(loc="lower left", frameon=True, framealpha=0.93,
              fontsize=5.3, handlelength=1.4, borderpad=0.24, labelspacing=0.20)

    # ------------------------------------------------------------------
    # Panel (b): Four Geometric Scaling Regimes of Coexistence Barrier
    # ------------------------------------------------------------------
    ax = axes[1]
    bw_lbls       = ["BW_6x6", "BW_9x9", "BW_12x12", "BW_15x15"]
    bb_strip_lbls = ["BB_72", "BB_144", "BB_216", "BB_432"]
    bb_2d_lbls    = ["BB_72", "BB_200_k0", "BB_288", "BB_392_k0", "BB_648_2d"]
    rr_lbls       = ["RR3_Ns36", "RR3_Ns72", "RR3_Ns108", "RR3_Ns144", "RR3_Ns216"]

    def xy_df(lbls):
        x  = np.array([sys_map[k]["Ns"] for k in lbls], dtype=float)
        y  = np.array([sys_map[k]["barrier_info"]["barrier"] for k in lbls], dtype=float)
        ye = np.array([sys_map[k]["barrier_err"] or 0.0 for k in lbls], dtype=float)
        return x, y, ye

    x, y, ye = xy_df(rr_lbls)
    ax.errorbar(x, y, yerr=ye, fmt="s-", color=C_ORANGE, capsize=1.8, ms=3.4,
                label=r"Expander ($\propto N_s$)")
    ax.plot(np.linspace(30, 225, 50), 0.0536 * np.linspace(30, 225, 50), ":",
            color=C_DARK, lw=1.0, label=r"Bethe $0.0536\,N_s$")

    x, y, ye = xy_df(bb_2d_lbls)
    ax.errorbar(x, y, yerr=ye, fmt="D-", color=C_BLUE, capsize=1.8, ms=3.4,
                label=r"2D BB ($\propto\sqrt{N_s}$)")
    xs = np.linspace(36, 326, 80)
    ax.plot(xs, 0.57 * np.sqrt(xs) - 1.9, ":", color=C_BLUE, lw=0.9)

    x, y, ye = xy_df(bb_strip_lbls)
    ax.errorbar(x, y, yerr=ye, fmt="^--", color=C_GREEN, capsize=1.8, ms=3.4,
                label=r"1D BB (sat.)")

    x, y, ye = xy_df(bw_lbls)
    ax.errorbar(x, y, yerr=ye, fmt="o-", color=C_SKY, capsize=1.8, ms=3.4,
                label=r"2D BW ($\to 0$)")

    ax.set_xlim(18, 345)
    ax.set_ylim(-0.3, 18.2)
    ax.set_xlabel(r"Dual spins $N_s = n/2$")
    ax.set_ylabel(r"Barrier $\Delta F_{\mathrm{b}}$")
    ax.set_title(r"(b) Barrier scaling ($c=6,p=3$)", pad=4)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94,
              fontsize=5.2, handlelength=1.35, borderpad=0.22, labelspacing=0.18)

    # ------------------------------------------------------------------
    # Panel (c): Theorem 1 — Borgs-Kotecky Code-Rate Shift Law
    # ------------------------------------------------------------------
    ax = axes[2]
    all_bb = ["BB_200_k0", "BB_392_k0", "BB_648_2d", "BB_432", "BB_288",
              "BB_288_std", "BB_216", "BB_108", "BB_144", "BB_90", "BB_72"]
    Rs   = np.array([sys_map[k]["meta"]["R"] for k in all_bb], dtype=float)
    bcs  = np.array([sys_map[k]["beta_cv"] for k in all_bb], dtype=float)
    bces = np.array([sys_map[k]["beta_cv_err"] for k in all_bb], dtype=float)

    slope_bethe = -np.log(2.0) / bethe["Delta_e"]
    b0_fit = np.mean(bcs - slope_bethe * Rs)
    r_line = np.linspace(-0.004, 0.174, 100)
    ax.plot(r_line, b0_fit + slope_bethe * r_line, "-", color=C_ORANGE, lw=1.45,
            label=rf"Thm. 1 (slope {slope_bethe:.3f})")

    mask_k0 = Rs == 0
    ax.errorbar(Rs[~mask_k0], bcs[~mask_k0], yerr=bces[~mask_k0], fmt="o",
                color=C_BLUE, capsize=1.8, ms=3.5, label=r"IBM BB ($k>0$)", zorder=5)
    ax.errorbar(Rs[mask_k0], bcs[mask_k0], yerr=bces[mask_k0], fmt="s",
                color=C_PURPLE, capsize=1.8, ms=3.6, label=r"BB $k=0$ controls", zorder=6)
    ax.axhline(bethe["K_c"], color=C_DARK, ls=":", lw=0.85, label=r"Bethe $K_c=0.4352$")

    ann = {
        "BB_72":     (0.1667, 0.3433, (-22, 16),  r"$\mathrm{BB}_{72}$"),
        "BB_144":    (0.0833, 0.3868, (-24, -18), r"$\mathrm{BB}_{144}$"),
        "BB_216":    (0.0556, 0.4037, (-34, -21), r"$\mathrm{BB}_{216},\mathrm{BB}_{288}^{\mathrm{std}}$"),
        "BB_288":    (0.0417, 0.4138, (-25, -8),  r"$\mathrm{BB}_{288}$"),
    }
    for k, (rx, by, off, txt) in ann.items():
        ax.annotate(txt, (rx, by), xytext=off, textcoords="offset points",
                    fontsize=5.4, arrowprops=dict(arrowstyle="-", lw=0.45, color=C_GRAY))

    ax.set_xlim(-0.009, 0.184)
    ax.set_ylim(0.326, 0.464)
    ax.set_xlabel(r"Quantum code rate $R = k/n$")
    ax.set_ylabel(r"Clean transition $\beta_c(R)$")
    ax.set_title(r"(c) Code-rate shift (Theorem 1)", pad=4)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94,
              fontsize=5.2, handlelength=1.35, borderpad=0.22, labelspacing=0.18)

    out_pdf = os.path.join(OUT_DIR, "fig3_compact_first_order.pdf")
    out_png = os.path.join(OUT_DIR, "fig3_compact_first_order.png")
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print("Saved", out_pdf)


# ==============================================================================
# FIGURE 5: Compact 1x3 Strip — Two-Barrier Unification (Thm 2 + Prop 2 + MC)
# ==============================================================================
def make_fig5_compact_two_barriers():
    with open(os.path.join(DATA_DIR, "exp1b_nishimori.json")) as f:
        d1b = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.22))
    fig.subplots_adjust(wspace=0.36)

    # ------------------------------------------------------------------
    # Panel (a): Theorem 2 — Cycle-Rank Negative Bethe Entropy
    # ------------------------------------------------------------------
    ax = axes[0]
    m_vals = np.linspace(-0.999, 0.999, 500)
    q = 0.5 * (1.0 + m_vals)
    h2 = -(q * np.log(q) + (1.0 - q) * np.log(1.0 - q))

    ax.plot(m_vals, 1.0 * h2, "-",  color=C_BLUE,   lw=1.65, label=r"Exact / Kikuchi ($\ell=0$)")
    ax.plot(m_vals, 0.0 * h2, "-",  color=C_GOLD,   lw=1.25, label=r"1 loop ($\ell=1, S=0$)")
    ax.plot(m_vals, -1.0 * h2, "--", color=C_ORANGE, lw=1.40, label=r"2 loops ($\ell=2, -h_2$)")
    ax.plot(m_vals, -2.0 * h2, ":",  color=C_PURPLE, lw=1.50, label=r"3 loops ($\ell=3, -2h_2$)")
    ax.fill_between(m_vals, -2.0 * h2, 0.0, color=C_ORANGE, alpha=0.08)

    ax.text(0.0, -0.36, r"$S_{\mathrm{Bethe}}<0$" + "\n" + r"$\Rightarrow \partial^2 F/\partial m^2<0$",
            ha="center", va="center", fontsize=5.8, color=C_PURPLE, fontweight="bold")
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.55, 1.48)
    ax.set_xlabel(r"Split-belief order param. $m = 2q-1$")
    ax.set_ylabel(r"Entropy $S_{\mathrm{Bethe}}(m)$")
    ax.set_title(r"(a) Thm. 2: $S_{\mathrm{Bethe}}=(1-\ell)h_2$", pad=4)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94,
              fontsize=5.0, handlelength=1.3, columnspacing=0.6,
              borderpad=0.22, labelspacing=0.2)

    # ------------------------------------------------------------------
    # Panel (b): Proposition 2 — Exact (c=6,p=3) Spinodal Bifurcation
    # ------------------------------------------------------------------
    ax = axes[1]
    c_val, p_val = 6, 3
    Ks = np.linspace(0.3517, 0.78, 220)
    M_fm, M_cr = [], []
    for K in Ks:
        ms_scan = np.linspace(0.02, 0.9999, 600)
        hs_scan = bethe_h_of_m(ms_scan, K, c_val, p_val)
        sc = np.where(np.diff(np.sign(hs_scan)))[0]
        if len(sc) >= 2:
            m1 = brentq(lambda x: bethe_h_of_m(x, K, c_val, p_val), ms_scan[sc[0]], ms_scan[sc[0] + 1])
            m2 = brentq(lambda x: bethe_h_of_m(x, K, c_val, p_val), ms_scan[sc[-1]], ms_scan[sc[-1] + 1])
            M_cr.append(bethe_M_of_m(m1, K, p_val))
            M_fm.append(bethe_M_of_m(m2, K, p_val))
        else:
            M_cr.append(np.nan)
            M_fm.append(np.nan)
    M_fm = np.array(M_fm)
    M_cr = np.array(M_cr)

    K_d, K_c = 0.351653, 0.435164
    ax.fill_between(Ks, 0.0, M_cr, color=C_ORANGE, alpha=0.11, label="PM basin")
    ax.plot(Ks, M_fm, "-",  color=C_BLUE,   lw=1.70, label=r"FM $M_{\mathrm{FM}}$")
    ax.plot(Ks, M_cr, "--", color=C_ORANGE, lw=1.35, label=r"Barrier $M_{\mathrm{crit}}$")
    ax.plot([0.20, 0.78], [0.0, 0.0], "-", color=C_GOLD, lw=2.0,
            label=r"$M=0$ (Jac.$\,=0$)", zorder=5)

    ax.axvline(K_d, color=C_GOLD, ls=":", lw=0.9)
    ax.axvline(K_c, color=C_DARK, ls=":", lw=0.9)
    idx_kc = np.argmin(np.abs(Ks - K_c))
    ax.plot(K_c, M_fm[idx_kc], "o", color=C_BLUE, ms=3.5, zorder=6)
    ax.plot(K_c, M_cr[idx_kc], "x", color=C_ORANGE, ms=4.2, mew=1.2, zorder=6)
    ax.text(K_d - 0.015, 0.45, r"$K_d$", color=C_GOLD, fontsize=6.4, ha="right", fontweight="bold")
    ax.text(K_c - 0.012, 0.80, r"$K_c$", color=C_DARK, fontsize=6.4, ha="right", fontweight="bold")
    ax.text(0.61, 0.16, "Flows to $M=0$\n(unplanted BP)", ha="center", va="center",
            fontsize=5.3, color=C_ORANGE, fontweight="bold")

    ax.set_xlim(0.20, 0.78)
    ax.set_ylim(-0.04, 1.08)
    ax.set_xlabel(r"Coupling $K=\beta$ ($c=6,p=3$)")
    ax.set_ylabel(r"Magnetization $M$")
    ax.set_title(r"(b) Prop. 2: $p=3$ spinodal", pad=4)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.74), frameon=True, framealpha=0.95,
              fontsize=5.0, handlelength=1.25, borderpad=0.22, labelspacing=0.18)

    # ------------------------------------------------------------------
    # Panel (c): Single-Temperature Nishimori MC Hysteresis
    # ------------------------------------------------------------------
    ax = axes[2]
    hyst_series = [
        ("BB_288",    C_BLUE,   "o-",  r"$\mathrm{BB}_{288}$ ($288$)"),
        ("RR3_Ns144", C_ORANGE, "s--", r"RR$_{144}$ ($288$)"),
        ("BB_144",    C_GREEN,  "D-",  r"$\mathrm{BB}_{144}$ ($144$)"),
        ("BW_12x12",  C_SKY,    "^:",  r"2D BW ($288$)"),
    ]
    for cname, col, fmt, leg in hyst_series:
        rows = sorted(d1b[cname], key=lambda r: r["p"])
        ps = np.array([r["p"] for r in rows])
        dh = np.array([r["q_hyst_planted"] - r["q_hyst_random"] for r in rows])
        de = np.array([np.hypot(r["q_hyst_planted_se"], r["q_hyst_random_se"]) for r in rows])
        ax.errorbar(ps, dh, yerr=de, fmt=fmt, color=col, capsize=1.5, lw=1.25, ms=3.2, label=leg)

    ax.axhline(0.0, color=C_GRAY, ls=":", lw=0.6)
    ax.set_xlim(0.055, 0.215)
    ax.set_ylim(-0.025, 0.435)
    ax.set_xlabel(r"Bit-flip noise $p$ (Nishimori)")
    ax.set_ylabel(r"Hysteresis $\Delta Q_{\mathrm{hyst}}$")
    ax.set_title(r"(c) Single-$T$ MC hysteresis", pad=4)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95,
              fontsize=5.1, handlelength=1.35, borderpad=0.22, labelspacing=0.18)

    out_pdf = os.path.join(OUT_DIR, "fig5_compact_two_barriers.pdf")
    out_png = os.path.join(OUT_DIR, "fig5_compact_two_barriers.png")
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print("Saved", out_pdf)


def make_singlecol_sec4_figs():
    """Generate two crisp single-column quantitative figures placed directly
    inside Sec. IV.B (Theorem 2) and Sec. IV.C (Proposition 2 + MC hysteresis)."""
    with open(os.path.join(DATA_DIR, "exp1b_nishimori.json")) as f:
        d1b = json.load(f)

    # ------------------------------------------------------------------
    # Single-column Fig. 6: Theorem 2 (Negative Bethe Entropy)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(1, 1, figsize=(3.35, 2.00))
    m_vals = np.linspace(-0.999, 0.999, 500)
    q = 0.5 * (1.0 + m_vals)
    h2 = -(q * np.log(q) + (1.0 - q) * np.log(1.0 - q))

    ax.plot(m_vals,  1.0 * h2, "-",  color=C_BLUE,   lw=1.7, label=r"Exact / Kikuchi ($\ell=0$)")
    ax.plot(m_vals,  0.0 * h2, "-",  color=C_GOLD,   lw=1.3, label=r"1 loop ($\ell=1, S=0$)")
    ax.plot(m_vals, -1.0 * h2, "--", color=C_ORANGE, lw=1.45, label=r"2 loops ($\ell=2, -h_2$)")
    ax.plot(m_vals, -2.0 * h2, ":",  color=C_PURPLE, lw=1.55, label=r"3 loops ($\ell=3, -2h_2$)")
    ax.fill_between(m_vals, -2.0 * h2, 0.0, color=C_ORANGE, alpha=0.09)

    ax.text(0.0, -0.36, r"$S_{\mathrm{Bethe}} < 0 \;\Rightarrow\; \partial^2 F_{\mathrm{Bethe}}/\partial m^2 < 0$",
            ha="center", va="center", fontsize=6.2, color=C_PURPLE, fontweight="bold")
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.55, 1.48)
    ax.set_xlabel(r"Split-belief order parameter $m = 2q - 1$")
    ax.set_ylabel(r"Entropy $S_{\mathrm{Bethe}}(m)$")
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95,
              fontsize=5.6, handlelength=1.4, columnspacing=0.8,
              borderpad=0.25, labelspacing=0.22)

    out6_pdf = os.path.join(OUT_DIR, "fig6_singlecol_neg_bethe.pdf")
    out6_png = os.path.join(OUT_DIR, "fig6_singlecol_neg_bethe.png")
    fig.savefig(out6_pdf)
    fig.savefig(out6_png, dpi=220)
    plt.close(fig)
    print("Saved", out6_pdf)

    # ------------------------------------------------------------------
    # Single-column Fig. 7: Prop. 2 Spinodal (top) + Nishimori MC Hysteresis (bottom)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.35, 3.65))
    fig.subplots_adjust(hspace=0.40)

    # Top panel (a): Exact (c=6, p=3) Bethe spinodal bifurcation
    c_val, p_val = 6, 3
    Ks = np.linspace(0.3517, 0.78, 220)
    M_fm, M_cr = [], []
    for K in Ks:
        ms_scan = np.linspace(0.02, 0.9999, 600)
        hs_scan = bethe_h_of_m(ms_scan, K, c_val, p_val)
        sc = np.where(np.diff(np.sign(hs_scan)))[0]
        if len(sc) >= 2:
            m1 = brentq(lambda x: bethe_h_of_m(x, K, c_val, p_val), ms_scan[sc[0]], ms_scan[sc[0] + 1])
            m2 = brentq(lambda x: bethe_h_of_m(x, K, c_val, p_val), ms_scan[sc[-1]], ms_scan[sc[-1] + 1])
            M_cr.append(bethe_M_of_m(m1, K, p_val))
            M_fm.append(bethe_M_of_m(m2, K, p_val))
        else:
            M_cr.append(np.nan)
            M_fm.append(np.nan)
    M_fm = np.array(M_fm)
    M_cr = np.array(M_cr)

    K_d, K_c = 0.351653, 0.435164
    ax1.fill_between(Ks, 0.0, M_cr, color=C_ORANGE, alpha=0.11, label="PM trapping basin")
    ax1.plot(Ks, M_fm, "-",  color=C_BLUE,   lw=1.70, label=r"Stable FM $M_{\mathrm{FM}}$")
    ax1.plot(Ks, M_cr, "--", color=C_ORANGE, lw=1.35, label=r"Unstable $M_{\mathrm{crit}}$")
    ax1.plot([0.20, 0.78], [0.0, 0.0], "-", color=C_GOLD, lw=2.0,
             label=r"$M=0$ (Jac.$\,=0$)", zorder=5)

    ax1.axvline(K_d, color=C_GOLD, ls=":", lw=0.9)
    ax1.axvline(K_c, color=C_DARK, ls=":", lw=0.9)
    idx_kc = np.argmin(np.abs(Ks - K_c))
    ax1.plot(K_c, M_fm[idx_kc], "o", color=C_BLUE, ms=3.5, zorder=6)
    ax1.plot(K_c, M_cr[idx_kc], "x", color=C_ORANGE, ms=4.2, mew=1.2, zorder=6)
    ax1.text(K_d - 0.015, 0.45, r"$K_d$", color=C_GOLD, fontsize=6.6, ha="right", fontweight="bold")
    ax1.text(K_c - 0.012, 0.80, r"$K_c$", color=C_DARK, fontsize=6.6, ha="right", fontweight="bold")
    ax1.text(0.61, 0.16, "Flows to $M=0$\n(unplanted BP)", ha="center", va="center",
             fontsize=5.6, color=C_ORANGE, fontweight="bold")
    ax1.text(0.03, 0.88, "(a)", transform=ax1.transAxes, fontweight="bold", fontsize=8.0)

    ax1.set_xlim(0.20, 0.78)
    ax1.set_ylim(-0.04, 1.09)
    ax1.set_xlabel(r"Coupling $K=\beta$ (clean $c=6,p=3$)")
    ax1.set_ylabel(r"Magnetization $M$")
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.72), frameon=True, framealpha=0.95,
               fontsize=5.3, handlelength=1.35, borderpad=0.22, labelspacing=0.18)

    # Bottom panel (b): Single-Temperature Nishimori MC Hysteresis
    hyst_series = [
        ("BB_288",    C_BLUE,   "o-",  r"$\mathrm{BB}_{288}$ ($n=288$)"),
        ("RR3_Ns144", C_ORANGE, "s--", r"Expander RR$_{144}$ ($288$)"),
        ("BB_144",    C_GREEN,  "D-",  r"$\mathrm{BB}_{144}$ ($n=144$)"),
        ("BW_12x12",  C_SKY,    "^:",  r"2D Color / BW ($n=288$)"),
    ]
    for cname, col, fmt, leg in hyst_series:
        rows = sorted(d1b[cname], key=lambda r: r["p"])
        ps = np.array([r["p"] for r in rows])
        dh = np.array([r["q_hyst_planted"] - r["q_hyst_random"] for r in rows])
        de = np.array([np.hypot(r["q_hyst_planted_se"], r["q_hyst_random_se"]) for r in rows])
        ax2.errorbar(ps, dh, yerr=de, fmt=fmt, color=col, capsize=1.6, lw=1.3, ms=3.3, label=leg)

    ax2.axhline(0.0, color=C_GRAY, ls=":", lw=0.6)
    ax2.text(0.03, 0.89, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=8.0)
    ax2.set_xlim(0.055, 0.215)
    ax2.set_ylim(-0.025, 0.465)
    ax2.set_xlabel(r"Bit-flip noise $p$ (Nishimori line)")
    ax2.set_ylabel(r"Hysteresis $\Delta Q_{\mathrm{hyst}}$")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95,
               fontsize=5.4, handlelength=1.45, borderpad=0.22, labelspacing=0.18)

    out7_pdf = os.path.join(OUT_DIR, "fig7_singlecol_spinodal_hyst.pdf")
    out7_png = os.path.join(OUT_DIR, "fig7_singlecol_spinodal_hyst.png")
    fig.savefig(out7_pdf)
    fig.savefig(out7_png, dpi=220)
    plt.close(fig)
    print("Saved", out7_pdf)


if __name__ == "__main__":
    make_fig3_compact_first_order()
    make_singlecol_sec4_figs()
