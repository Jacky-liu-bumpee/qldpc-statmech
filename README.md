# Statistical Mechanics of Quantum LDPC Error Correction

Simulation code, exact analytical solvers, and datasets accompanying the course term paper:

> **Statistical Mechanics of Quantum LDPC Error Correction: First-Order Transitions and Variational Decoding Barriers**  
> Full Paper PDF: [`paper/main.pdf`](paper/main.pdf)

## Overview

This repository provides a self-contained C/Python implementation for studying the equilibrium statistical mechanics and variational decoding barriers of regular $(c=6, p=3)$ dual spin models arising from quantum error-correcting codes:

1. **Controlled Clean ($p=0$) Finite-Size Scaling (`code/exp1_clean_fss.py`)**
   - Compares four geometric classes at identical local coordination $(c=6, p=3)$ using a compiled C parallel-tempering Monte Carlo engine (`code/mc_engine.c`) and Ferrenberg–Swendsen multi-histogram (WHAM) reweighting (`code/mc_wrapper.py`):
     - Local 2D color code / Baxter–Wu model ($L = 6, 9, 12, 15$; reproduces the continuous 2D 4-state Potts transition);
     - Quasi-1D IBM Bivariate Bicycle (BB) strips $\mathrm{BB}(\ell, 6)$;
     - Isotropic 2D IBM BB tori $\mathrm{BB}(L, L)$, including unique-ground-state ($k=0$) falsification controls;
     - Random-regular $(c=6, p=3)$ expanders.
   - Verifies the exact Landau–Bethe cubic barrier ($0.0536\,N_s$ at $K_c = 0.4352$) and the parameter-free Borgs–Kotecký code-rate shift law $\beta_c(R) = \beta_c(0) - (\ln 2 / \Delta e) R$.

2. **Disordered Nishimori-Line Dynamics & Spinodal Hysteresis (`code/exp1b_nishimori.py`)**
   - Runs parallel-tempering equilibration along the Nishimori line $\beta_N(p) = \frac{1}{2}\ln\frac{1-p}{p}$, audited against the exact Nishimori internal-energy identity $\langle e \rangle_{\beta_N} = -2(1-2p)$.
   - Quantifies single-temperature planted-vs-random hysteresis $\Delta Q_{\mathrm{hyst}}$ contrasting girth-$\ge 6$ IBM BB / expander codes against the continuous 2D Baxter–Wu color code at identical qubit count $n=288$.

3. **Analytical & Plotting Scripts (`code/make_figures.py`)**
   - Reproduces the paper's quantitative figures (Landau–Bethe cubic barrier, coexistence-barrier scaling, Borgs–Kotecký code-rate collapse, cycle-rank negative Bethe entropy, $(c=6,p=3)$ spinodal bifurcation, and Nishimori hysteresis) directly from `data/`.

## Repository Structure

```text
.
├── Makefile
├── README.md
├── LICENSE
├── paper/
│   └── main.pdf             # Full 10-page Physical Review formatted paper (PDF)
├── code/
│   ├── mc_engine.c          # C parallel-tempering & hysteresis engine (xoshiro256**)
│   ├── codes.py             # CSS/qLDPC constructors (Baxter–Wu, IBM BB, k=0 controls, expanders)
│   ├── mc_wrapper.py        # Python ctypes wrapper + WHAM multi-histogram reweighting
│   ├── exp1_clean_fss.py    # Clean (p=0) PT + WHAM finite-size scaling benchmark
│   ├── exp1b_nishimori.py   # Nishimori-line PT audit & single-temperature hysteresis
│   └── make_figures.py      # Reproduces quantitative figures from saved JSON data
└── data/
    ├── exp1a_clean_fss.json # Clean FSS + exact Bethe benchmark results (20 systems)
    └── exp1b_nishimori.json # Disordered Nishimori-line PT & hysteresis results (74 batches)
```

## Quick Start

### Requirements
- C compiler (`gcc` or `clang`)
- Python 3.9+ with `numpy`, `scipy`, `matplotlib`

### 1. Build the C Monte Carlo Engine
```bash
make build
```

### 2. Reproduce All Quantitative Figures from Saved Data (< 5 seconds)
```bash
python3 code/make_figures.py
# Or using uv:
uv run --with numpy --with scipy --with matplotlib python3 code/make_figures.py
```
Generated figures are saved into `figures/`.

### 3. Re-run Full Monte Carlo Simulations from Scratch
```bash
make clean-fss   # Re-runs Experiment 1A -> data/exp1a_clean_fss.json
make nishimori   # Re-runs Experiment 1B -> data/exp1b_nishimori.json
```
