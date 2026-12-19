# Statistical Mechanics of Quantum LDPC Error Correction

Full Paper PDF: [`paper/main.pdf`](paper/main.pdf)

## Overview

This repository hosts the simulation code, numerical datasets, and final paper for the course term paper project of **Thermodynamics and Statistical Physics II** (taught by **Prof. Pengfei Zhang**, Department of Physics, Fudan University), authored by **Jiaqi Liu**, a junior undergraduate in the Department of Physics at Fudan University.  
（复旦大学物理学系张鹏飞教授《热力学与统计物理 II》课程期末论文项目；作者：复旦大学物理学系大三本科生 刘家祺。）

The paper, *"Statistical Mechanics of Quantum LDPC Error Correction: First-Order Transitions and Variational Decoding Barriers"*, studies how error thresholds and practical decoding of quantum error-correcting (QEC) codes map onto equilibrium statistical mechanics of disordered spin models along the Nishimori line:

- **From Local 2D Codes to Non-Local qLDPC Codes:** Starting from the 1D classical repetition code and Kitaev's 2D toric code (2D random-bond Ising model), the paper contrasts local 2D color codes (the continuous 2D Baxter–Wu transition) against non-local multi-body quantum low-density parity-check (qLDPC) codes—specifically IBM's Bivariate Bicycle (BB) family—and random-regular expanders at identical local coordination (`c = 6, s = 3`).
- **First-Order Transitions & Code-Rate Shift:** Using Landau–Bethe theory and controlled parallel-tempering Monte Carlo simulations with multi-histogram (WHAM) reweighting, we reproduce the continuous 2D Baxter–Wu transition, verify strong first-order coexistence on girth-at-least-6 BB tori and expanders (including unique-ground-state `k = 0` controls), and demonstrate a parameter-free linear shift of the transition point with the quantum encoding rate.
- **Variational Decoding Barriers:** Framing belief propagation as Bethe free-energy minimization, we separate qLDPC decoding failures into a local short-loop instability (negative Bethe entropy on overlapping cycles, cured by Kikuchi's cluster variation method) and a global cubic spinodal barrier on the dual graph, confirmed directly via single-temperature Nishimori hysteresis simulations.

<p align="center">
  <img src="assets/key_results.png" alt="Landau-Bethe cubic barrier, coexistence-barrier scaling, and code-rate shift" width="100%">
</p>
<p align="center">
  <em>Key results (Fig. 4 of the paper): (a) exact Landau–Bethe cubic barrier for three-body interactions (s = 3 vs. s = 2), (b) four geometric barrier-scaling regimes at fixed coordination (c = 6, s = 3), and (c) linear code-rate shift across 11 Bivariate Bicycle codes matching the unfitted Bethe slope -0.635.</em>
</p>

## Code & Datasets

- **C Monte Carlo Engine (`code/mc_engine.c`, `code/mc_wrapper.py`):** Compiled C parallel-tempering Metropolis simulator (using `xoshiro256**`) over general multi-spin hypergraphs, wrapped in Python with Ferrenberg–Swendsen WHAM reweighting.
- **Code Constructors (`code/codes.py`):** Exact parity-check matrix builders for 2D Baxter–Wu color codes, IBM Bivariate Bicycle codes (including `k = 0` controls), and random-regular `(c = 6, s = 3)` expanders.
- **Simulation Benchmarks (`code/exp1_clean_fss.py`, `code/exp1b_nishimori.py`):** Reproduces the clean (`p = 0`) finite-size scaling dataset across 20 systems (`data/exp1a_clean_fss.json`) and the 74-batch disordered Nishimori-line equilibration audit and single-temperature hysteresis dataset (`data/exp1b_nishimori.json`).
- **Figure Generation (`code/make_figures.py`):** Reproduces all quantitative theoretical and numerical figures in the paper directly from the saved JSON datasets in `data/`.

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── Makefile
├── paper/
│   └── main.pdf              # Final 10-page Physical Review formatted paper (PDF)
├── code/
│   ├── mc_engine.c           # C parallel-tempering & hysteresis Monte Carlo engine
│   ├── codes.py              # Code constructors (2D color/Baxter–Wu, IBM BB, expanders)
│   ├── mc_wrapper.py         # Python ctypes wrapper & WHAM reweighting
│   ├── exp1_clean_fss.py     # Clean (p = 0) finite-size scaling benchmark
│   ├── exp1b_nishimori.py    # Disordered Nishimori-line PT & hysteresis experiment
│   └── make_figures.py       # Reproduces quantitative paper figures from saved data
└── data/
    ├── exp1a_clean_fss.json  # Clean FSS & exact Bethe benchmark data (20 systems)
    └── exp1b_nishimori.json  # Disordered Nishimori-line PT & hysteresis data (74 batches)
```

## Quick Start

**Requirements:** `gcc` (or `clang`), Python 3.9+ with `numpy`, `scipy`, and `matplotlib`.

```bash
# 1. Compile the C Monte Carlo shared library
make build

# 2. Reproduce all quantitative figures from saved JSON data (< 5 seconds)
python3 code/make_figures.py
# Or using uv:
uv run --with numpy --with scipy --with matplotlib python3 code/make_figures.py

# 3. (Optional) Re-run the full Monte Carlo simulations from scratch
make clean-fss   # Generates data/exp1a_clean_fss.json
make nishimori   # Generates data/exp1b_nishimori.json
```
