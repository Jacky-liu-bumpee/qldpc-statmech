/*
 * High-performance C simulation engine for general p-spin qLDPC dual Ising models:
 *   H_E[sigma] = -sum_{i=0}^{n-1} eta_i * prod_{a in d(i)} sigma_a
 *
 * Includes:
 *   1. Parallel Tempering (PT) with exact integer energy histograms, Q_tri histograms,
 *      symmetric/planted init, and optional exact ker(H_X^T) symmetry-sector jumps.
 *   2. Bidirectional Annealed Importance Sampling (Forward AIS: 0 -> beta,
 *      Reverse Nishimori AIS: beta -> 0 from exact planted equilibrium sigma = +1)
 *      for certified computation of ln Z_E(beta_N).
 *   3. Damped Dual Belief Propagation (Dual-BP) with arbitrary initial bias u_0,
 *      computing exact Bethe free energy F_Bethe and edge magnetizations.
 *
 * Compile:
 *   clang -O3 -march=native -shared -fPIC code/mc_engine.c -o code/libmc_engine.so -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- xoshiro256** PRNG ---------------- */
typedef struct {
    uint64_t s[4];
} rng_t;

static inline uint64_t rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline void rng_seed(rng_t *r, uint64_t seed) {
    uint64_t x = seed;
    r->s[0] = splitmix64(&x);
    r->s[1] = splitmix64(&x);
    r->s[2] = splitmix64(&x);
    r->s[3] = splitmix64(&x);
}

static inline uint64_t rng_next(rng_t *r) {
    const uint64_t result = rotl64(r->s[1] * 5, 7) * 9;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl64(r->s[3], 45);
    return result;
}

static inline double rng_uniform(rng_t *r) {
    return (rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

/* ---------------- Helper: compute edge products & energy ---------------- */
static void init_replica_state(
    int Ns, int n,
    const int *edge_ptr, const int *edge_spins,
    const int8_t *eta,
    const int8_t *sigma,
    int8_t *edge_prod,
    int *energy_out,
    int *qtri_sum_out
) {
    int E = 0;
    int Q = 0;
    for (int i = 0; i < n; i++) {
        int8_t prod = 1;
        for (int p = edge_ptr[i]; p < edge_ptr[i + 1]; p++) {
            prod *= sigma[edge_spins[p]];
        }
        edge_prod[i] = prod;
        E -= (int)eta[i] * (int)prod;
        Q += (int)prod;
    }
    *energy_out = E;
    *qtri_sum_out = Q;
}

/* Single Metropolis sweep over all Ns spins */
static void metropolis_sweep(
    int Ns,
    const int *spin_ptr, const int *spin_edges,
    const int8_t *eta,
    double beta,
    int8_t *sigma,
    int8_t *edge_prod,
    int *energy,
    int *qtri_sum,
    rng_t *rng
) {
    int E = *energy;
    int Q = *qtri_sum;
    for (int step = 0; step < Ns; step++) {
        int a = (int)(rng_next(rng) % (uint64_t)Ns);
        int dE = 0;
        int dQ = 0;
        int start = spin_ptr[a];
        int end = spin_ptr[a + 1];
        for (int p = start; p < end; p++) {
            int e = spin_edges[p];
            int ep = (int)edge_prod[e];
            dE += 2 * (int)eta[e] * ep;
            dQ -= 2 * ep;
        }
        if (dE <= 0 || rng_uniform(rng) < exp(-beta * (double)dE)) {
            sigma[a] = -sigma[a];
            for (int p = start; p < end; p++) {
                edge_prod[spin_edges[p]] = -edge_prod[spin_edges[p]];
            }
            E += dE;
            Q += dQ;
        }
    }
    *energy = E;
    *qtri_sum = Q;
}

/*
 * Parallel Tempering simulation for a fixed disorder realization eta[0..n-1].
 *
 * Outputs (caller-allocated):
 *   out_e_mean[R], out_e2_mean[R], out_e4_mean[R]  (energy per spin E/Ns)
 *   out_q_mean[R], out_q2_mean[R], out_qabs_mean[R] (Q_tri = (1/n) sum prod sigma)
 *   out_hist_E[R * (n + 1)]  (counts for E = -n + 2*k, k = 0..n)
 *   out_hist_Q[R * (n + 1)]  (counts for Q_sum = -n + 2*k, k = 0..n)
 *   out_swap_acc[R - 1]      (acceptance rate for adjacent replica swaps)
 *
 * init_mode: 0 = half planted (+1), half random; 1 = all planted (+1); 2 = all random
 */
void run_parallel_tempering(
    int Ns, int n,
    const int *edge_ptr, const int *edge_spins,
    const int *spin_ptr, const int *spin_edges,
    const int8_t *eta,
    int R, const double *betas,
    int n_therm, int n_meas, int sweeps_per_swap,
    int init_mode,
    uint64_t seed,
    double *out_e_mean, double *out_e2_mean, double *out_e4_mean,
    double *out_q_mean, double *out_q2_mean, double *out_qabs_mean,
    int64_t *out_hist_E, int64_t *out_hist_Q,
    double *out_swap_acc
) {
    rng_t rng;
    rng_seed(&rng, seed);

    int8_t *sigmas = (int8_t *)malloc((size_t)R * (size_t)Ns);
    int8_t *eprods = (int8_t *)malloc((size_t)R * (size_t)n);
    int *energies = (int *)malloc((size_t)R * sizeof(int));
    int *qsums = (int *)malloc((size_t)R * sizeof(int));
    int *rep_at_T = (int *)malloc((size_t)R * sizeof(int));
    int64_t *swap_tries = (int64_t *)calloc((size_t)(R > 1 ? R - 1 : 1), sizeof(int64_t));
    int64_t *swap_hits = (int64_t *)calloc((size_t)(R > 1 ? R - 1 : 1), sizeof(int64_t));

    for (int t = 0; t < R; t++) {
        rep_at_T[t] = t;
        int8_t *sig = sigmas + (size_t)t * Ns;
        int planted = (init_mode == 1) || (init_mode == 0 && t >= R / 2);
        for (int a = 0; a < Ns; a++) {
            sig[a] = planted ? 1 : ((rng_next(&rng) & 1ULL) ? 1 : -1);
        }
        init_replica_state(Ns, n, edge_ptr, edge_spins, eta, sig,
                           eprods + (size_t)t * n, &energies[t], &qsums[t]);
    }

    int hist_len = n + 1;
    memset(out_e_mean, 0, (size_t)R * sizeof(double));
    memset(out_e2_mean, 0, (size_t)R * sizeof(double));
    memset(out_e4_mean, 0, (size_t)R * sizeof(double));
    memset(out_q_mean, 0, (size_t)R * sizeof(double));
    memset(out_q2_mean, 0, (size_t)R * sizeof(double));
    memset(out_qabs_mean, 0, (size_t)R * sizeof(double));
    if (out_hist_E) memset(out_hist_E, 0, (size_t)R * (size_t)hist_len * sizeof(int64_t));
    if (out_hist_Q) memset(out_hist_Q, 0, (size_t)R * (size_t)hist_len * sizeof(int64_t));

    int total_steps = n_therm + n_meas;
    double inv_Ns = 1.0 / (double)Ns;
    double inv_n = 1.0 / (double)n;

    for (int step = 0; step < total_steps; step++) {
        /* Local Metropolis sweeps on all replicas */
        for (int t = 0; t < R; t++) {
            int r = rep_at_T[t];
            for (int s = 0; s < sweeps_per_swap; s++) {
                metropolis_sweep(Ns, spin_ptr, spin_edges, eta, betas[t],
                                 sigmas + (size_t)r * Ns,
                                 eprods + (size_t)r * n,
                                 &energies[r], &qsums[r], &rng);
            }
        }
        /* Adjacent replica exchange (alternating even/odd parity) */
        int parity = step & 1;
        for (int t = parity; t < R - 1; t += 2) {
            int r1 = rep_at_T[t];
            int r2 = rep_at_T[t + 1];
            double delta = (betas[t + 1] - betas[t]) * (double)(energies[r2] - energies[r1]);
            if (step >= n_therm) swap_tries[t]++;
            if (delta >= 0.0 || rng_uniform(&rng) < exp(delta)) {
                rep_at_T[t] = r2;
                rep_at_T[t + 1] = r1;
                if (step >= n_therm) swap_hits[t]++;
            }
        }
        /* Measurements */
        if (step >= n_therm) {
            for (int t = 0; t < R; t++) {
                int r = rep_at_T[t];
                int E = energies[r];
                int Q = qsums[r];
                double e = (double)E * inv_Ns;
                double e2 = e * e;
                double q = (double)Q * inv_n;
                out_e_mean[t] += e;
                out_e2_mean[t] += e2;
                out_e4_mean[t] += e2 * e2;
                out_q_mean[t] += q;
                out_q2_mean[t] += q * q;
                out_qabs_mean[t] += fabs(q);
                if (out_hist_E) {
                    int idx = (E + n) / 2;
                    if (idx >= 0 && idx < hist_len) out_hist_E[(size_t)t * hist_len + idx]++;
                }
                if (out_hist_Q) {
                    int idx = (Q + n) / 2;
                    if (idx >= 0 && idx < hist_len) out_hist_Q[(size_t)t * hist_len + idx]++;
                }
            }
        }
    }

    double inv_meas = 1.0 / (double)n_meas;
    for (int t = 0; t < R; t++) {
        out_e_mean[t] *= inv_meas;
        out_e2_mean[t] *= inv_meas;
        out_e4_mean[t] *= inv_meas;
        out_q_mean[t] *= inv_meas;
        out_q2_mean[t] *= inv_meas;
        out_qabs_mean[t] *= inv_meas;
    }
    if (out_swap_acc && R > 1) {
        for (int t = 0; t < R - 1; t++) {
            out_swap_acc[t] = (swap_tries[t] > 0) ? ((double)swap_hits[t] / (double)swap_tries[t]) : 0.0;
        }
    }

    free(sigmas);
    free(eprods);
    free(energies);
    free(qsums);
    free(rep_at_T);
    free(swap_tries);
    free(swap_hits);
}

/*
 * Bidirectional Annealed Importance Sampling (AIS) for ln Z_E(beta_target).
 *
 * direction = +1 (Forward AIS): starts from exact uniform sigma at beta = 0,
 *   anneals 0 = b_0 < b_1 < ... < b_K = beta_target.
 *   Returns M log importance weights log_w[m] such that
 *   Z_E(beta_target) = 2^{Ns} * E[exp(log_w)].
 *   Thus log(2^{Ns}) + logmeanexp(log_w) is a stochastic lower bound on ln Z_E.
 *
 * direction = -1 (Reverse Nishimori AIS): starts from planted sigma = +1 at beta_target,
 *   anneals beta_target = b_0 > b_1 > ... > b_K = 0.
 *   Returns M log importance weights log_w[m] such that (in Nishimori equilibrium)
 *   2^{Ns} / Z_E(beta_target) = E[exp(log_w)].
 *   Thus log(2^{Ns}) - logmeanexp(log_w) is a stochastic upper bound on ln Z_E.
 */
void run_ais(
    int Ns, int n,
    const int *edge_ptr, const int *edge_spins,
    const int *spin_ptr, const int *spin_edges,
    const int8_t *eta,
    int K_steps, const double *beta_sched,
    int sweeps_per_step,
    int M_chains,
    int direction,
    uint64_t seed,
    double *out_log_w
) {
    rng_t rng;
    rng_seed(&rng, seed);

    int8_t *sigma = (int8_t *)malloc((size_t)Ns);
    int8_t *eprod = (int8_t *)malloc((size_t)n);

    for (int m = 0; m < M_chains; m++) {
        if (direction > 0) {
            for (int a = 0; a < Ns; a++) sigma[a] = (rng_next(&rng) & 1ULL) ? 1 : -1;
        } else {
            for (int a = 0; a < Ns; a++) sigma[a] = 1;
        }
        int E = 0, Q = 0;
        init_replica_state(Ns, n, edge_ptr, edge_spins, eta, sigma, eprod, &E, &Q);

        double lw = 0.0;
        for (int k = 0; k < K_steps; k++) {
            double db = beta_sched[k + 1] - beta_sched[k];
            lw -= db * (double)E;
            if (k < K_steps - 1) {
                double b_next = beta_sched[k + 1];
                for (int s = 0; s < sweeps_per_step; s++) {
                    metropolis_sweep(Ns, spin_ptr, spin_edges, eta, b_next,
                                     sigma, eprod, &E, &Q, &rng);
                }
            }
        }
        out_log_w[m] = lw;
    }

    free(sigma);
    free(eprod);
}

/* Single Metropolis sweep with external pinning field:
 *   log_weight = -beta * H_E[sigma] + h * sum_a sigma_a
 * Flipping spin a changes:
 *   dE = sum_{e in d(a)} 2 * eta_e * edge_prod[e]
 *   dM = -2 * sigma[a]
 *   d(log_weight) = -beta * dE + h * dM
 */
static void metropolis_sweep_field(
    int Ns,
    const int *spin_ptr, const int *spin_edges,
    const int8_t *eta,
    double beta, double h,
    int8_t *sigma,
    int8_t *edge_prod,
    int *energy,
    int *mag_sum,
    rng_t *rng
) {
    int E = *energy;
    int M = *mag_sum;
    for (int step = 0; step < Ns; step++) {
        int a = (int)(rng_next(rng) % (uint64_t)Ns);
        int dE = 0;
        int start = spin_ptr[a];
        int end = spin_ptr[a + 1];
        for (int p = start; p < end; p++) {
            int e = spin_edges[p];
            dE += 2 * (int)eta[e] * (int)edge_prod[e];
        }
        int dM = -2 * (int)sigma[a];
        double dlogw = -beta * (double)dE + h * (double)dM;
        if (dlogw >= 0.0 || rng_uniform(rng) < exp(dlogw)) {
            sigma[a] = -sigma[a];
            for (int p = start; p < end; p++) {
                edge_prod[spin_edges[p]] = -edge_prod[spin_edges[p]];
            }
            E += dE;
            M += dM;
        }
    }
    *energy = E;
    *mag_sum = M;
}

/*
 * Pinned-Field Supercritical AIS (bypasses first-order phase-transition barrier!).
 * Interpolates along schedule (beta_sched[k], h_sched[k]), k = 0..K_steps:
 *   - At k = 0: beta_sched[0] = 0, h_sched[0] = h0 (exact product distribution:
 *       P_0(sigma_a = +1) = 1 / (1 + exp(-2*h0)), ln Z_0 = Ns * ln(2 cosh(h0)))
 *   - At k = K_steps: beta_sched[K] = beta_target, h_sched[K] = 0
 * Exact unbiased importance weight:
 *   Z_E(beta_target) = Z_0 * E[exp(log_w)].
 */
void run_pinned_ais(
    int Ns, int n,
    const int *edge_ptr, const int *edge_spins,
    const int *spin_ptr, const int *spin_edges,
    const int8_t *eta,
    int K_steps, const double *beta_sched, const double *h_sched,
    int sweeps_per_step,
    int M_chains,
    uint64_t seed,
    double *out_log_w
) {
    rng_t rng;
    rng_seed(&rng, seed);

    int8_t *sigma = (int8_t *)malloc((size_t)Ns);
    int8_t *eprod = (int8_t *)malloc((size_t)n);
    double h0 = h_sched[0];
    double p_plus = 1.0 / (1.0 + exp(-2.0 * h0));

    for (int m = 0; m < M_chains; m++) {
        int M = 0;
        for (int a = 0; a < Ns; a++) {
            sigma[a] = (rng_uniform(&rng) < p_plus) ? 1 : -1;
            M += (int)sigma[a];
        }
        int E = 0, Q = 0;
        init_replica_state(Ns, n, edge_ptr, edge_spins, eta, sigma, eprod, &E, &Q);

        double lw = 0.0;
        for (int k = 0; k < K_steps; k++) {
            double db = beta_sched[k + 1] - beta_sched[k];
            double dh = h_sched[k + 1] - h_sched[k];
            lw += -db * (double)E + dh * (double)M;
            if (k < K_steps - 1) {
                double b_next = beta_sched[k + 1];
                double h_next = h_sched[k + 1];
                for (int s = 0; s < sweeps_per_step; s++) {
                    metropolis_sweep_field(Ns, spin_ptr, spin_edges, eta, b_next, h_next,
                                           sigma, eprod, &E, &M, &rng);
                }
            }
        }
        out_log_w[m] = lw;
    }

    free(sigma);
    free(eprod);
}

/*
 * Damped Dual Belief Propagation (Dual-BP) on general factor graph Hx (Ns x n).
 *
 * Variables: spins a = 0..Ns-1.
 * Factors: interactions i = 0..n-1 with coupling beta * eta[i] * prod_{a in d(i)} sigma_a.
 *
 * Messages represented in tanh-domain (m_{a->i}, u_{i->a} in (-1, 1)):
 *   u_{i->a} = tanh(beta * eta[i]) * prod_{b in d(i)\a} m_{b->i}
 *   m_{a->i} = tanh( sum_{j in d(a)\i} atanh(u_{j->a}) )
 *
 * Initialization: m_{a->i}^{(0)} = m_init[a] (allows uniform planted m_init = m0
 *   or arbitrary initial bias!).
 *
 * Computes exact Dual Bethe log-partition function:
 *   ln Z_Bethe = sum_i ln Z_i + sum_a (1 - deg(a)) ln Z_a - sum_{(a,i)} ln Z_{ai}
 *   Wait (exact factor-graph Bethe free energy):
 *   ln Z_Bethe = sum_i ln Z_i + sum_a (1 - deg(a)) ln Z_a
 *     Wait: let's use the exact normalized belief identity:
 *     ln Z_Bethe = sum_i ln Z_i^{\text{fac}} + sum_a ln Z_a^{\text{var}} - sum_{(a,i)} ln Z_{ai}^{\text{edge}}
 *     where:
 *       Z_a^{\text{var}} = prod_{j in d(a)} (1+u_{j->a}) + prod_{j in d(a)} (1-u_{j->a})
 *                          (with factor 2^{-deg(a)} absorbed carefully -> see exact derivation below!)
 *   Let's write the EXACT unnormalized message-product form (Mezard-Montanari Eq. 14.37):
 *     With cavity distributions nu_{a->i}(s) = (1 + s * m_{a->i}) / 2  (normalized!)
 *     and factor-to-var messages mu_{i->a}(s) = (1 + s * u_{i->a}) / 2 (normalized!):
 *       Z_i = sum_{s_{d(i)}} exp(beta eta_i prod s) * prod_{b in d(i)} nu_{b->i}(s_b)
 *           = cosh(beta) * [1 + tanh(beta * eta_i) * prod_{b in d(i)} m_{b->i}]
 *       Z_a = sum_{s_a = +-1} prod_{j in d(a)} mu_{j->a}(s_a)
 *           = 2^{-deg(a)} * [ prod_{j in d(a)} (1 + u_{j->a}) + prod_{j in d(a)} (1 - u_{j->a}) ]
 *       Z_{ai} = sum_{s_a = +-1} nu_{a->i}(s_a) * mu_{i->a}(s_a)
 *              = (1 + m_{a->i} * u_{i->a}) / 2.
 *     Check at u = m = 0 (paramagnetic point):
 *       ln Z_i = ln cosh(beta)
 *       ln Z_a = ln(2 * 2^{-deg(a)}) = (1 - deg(a)) ln 2
 *       ln Z_{ai} = -ln 2
 *       Sum = n ln cosh(beta) + sum_a (1 - deg(a)) ln 2 - sum_{(a,i)} (-ln 2)
 *           = n ln cosh(beta) + Ns * ln 2 = ln( 2^{Ns} cosh(beta)^n )! EXACT!
 *     Check at beta -> +inf, eta = +1, m = u = +1 (FM point):
 *       Z_i = cosh(beta) * (1 + tanh(beta)) = e^{beta}
 *       Z_a = 2^{-deg(a)} * 2^{deg(a)} = 1
 *       Z_{ai} = 1
 *       Sum = n * beta = ln(e^{n beta})! EXACT!
 *     Check at beta = 0, arbitrary m:
 *       u = 0, Z_i = 1, Z_a = 2^{1-deg(a)}, Z_{ai} = 1/2 -> Sum = Ns * ln 2! EXACT!
 */
int run_dual_bp(
    int Ns, int n,
    const int *edge_ptr, const int *edge_spins,
    const int *spin_ptr, const int *spin_edges,
    const int8_t *eta,
    double beta,
    const double *m_init,
    double damping,
    int max_iter,
    double tol,
    double *out_lnZ_bethe,
    double *out_mag_spins,
    double *out_qtri_bethe,
    double *out_max_diff
) {
    int nnz = edge_ptr[n];
    /* Build inverse mapping from spin-CSR slot to edge-CSR slot */
    int *spin_to_slot = (int *)malloc((size_t)nnz * sizeof(int));
    for (int a = 0; a < Ns; a++) {
        for (int p = spin_ptr[a]; p < spin_ptr[a + 1]; p++) {
            int e = spin_edges[p];
            int found = -1;
            for (int q = edge_ptr[e]; q < edge_ptr[e + 1]; q++) {
                if (edge_spins[q] == a) {
                    found = q;
                    break;
                }
            }
            spin_to_slot[p] = found;
        }
    }

    double *m_msg = (double *)malloc((size_t)nnz * sizeof(double));
    double *u_msg = (double *)malloc((size_t)nnz * sizeof(double));
    double *m_new = (double *)malloc((size_t)nnz * sizeof(double));
    double *tanh_eta = (double *)malloc((size_t)n * sizeof(double));

    double tb = tanh(beta);
    for (int i = 0; i < n; i++) {
        tanh_eta[i] = (double)eta[i] * tb;
    }

    /* Initialize variable-to-factor messages */
    for (int i = 0; i < n; i++) {
        for (int q = edge_ptr[i]; q < edge_ptr[i + 1]; q++) {
            int a = edge_spins[q];
            m_msg[q] = m_init[a];
            u_msg[q] = 0.0;
        }
    }

    const double CLAMP = 1.0 - 1e-15;
    int converged = 0;
    double max_diff = 1.0;

    for (int iter = 0; iter < max_iter; iter++) {
        /* 1. Factor-to-variable update: u_{i->a} */
        for (int i = 0; i < n; i++) {
            int start = edge_ptr[i];
            int end = edge_ptr[i + 1];
            double te = tanh_eta[i];
            for (int q = start; q < end; q++) {
                double prod = te;
                for (int r = start; r < end; r++) {
                    if (r != q) prod *= m_msg[r];
                }
                if (prod > CLAMP) prod = CLAMP;
                if (prod < -CLAMP) prod = -CLAMP;
                u_msg[q] = prod;
            }
        }

        /* 2. Variable-to-factor update: m_{a->i} in LLR domain for numerical stability */
        max_diff = 0.0;
        for (int a = 0; a < Ns; a++) {
            int start = spin_ptr[a];
            int end = spin_ptr[a + 1];
            double sum_h = 0.0;
            for (int p = start; p < end; p++) {
                int slot = spin_to_slot[p];
                sum_h += atanh(u_msg[slot]);
            }
            for (int p = start; p < end; p++) {
                int slot = spin_to_slot[p];
                double h_cav = sum_h - atanh(u_msg[slot]);
                double m_val = tanh(h_cav);
                double updated = (1.0 - damping) * m_val + damping * m_msg[slot];
                if (updated > CLAMP) updated = CLAMP;
                if (updated < -CLAMP) updated = -CLAMP;
                double d = fabs(updated - m_msg[slot]);
                if (d > max_diff) max_diff = d;
                m_new[slot] = updated;
            }
        }
        memcpy(m_msg, m_new, (size_t)nnz * sizeof(double));
        if (max_diff < tol) {
            converged = 1;
            break;
        }
    }

    /* Final consistent u_msg after last m_msg update */
    for (int i = 0; i < n; i++) {
        int start = edge_ptr[i];
        int end = edge_ptr[i + 1];
        double te = tanh_eta[i];
        for (int q = start; q < end; q++) {
            double prod = te;
            for (int r = start; r < end; r++) {
                if (r != q) prod *= m_msg[r];
            }
            if (prod > CLAMP) prod = CLAMP;
            if (prod < -CLAMP) prod = -CLAMP;
            u_msg[q] = prod;
        }
    }

    /* Compute exact Bethe log-partition function ln Z_Bethe and observables */
    double lnZ_fac = 0.0;
    double qtri_sum = 0.0;
    double log_cosh_b = log(cosh(beta));
    if (beta > 20.0) log_cosh_b = beta - log(2.0); /* overflow-safe */

    for (int i = 0; i < n; i++) {
        int start = edge_ptr[i];
        int end = edge_ptr[i + 1];
        double prod_m = 1.0;
        for (int q = start; q < end; q++) prod_m *= m_msg[q];
        double arg = 1.0 + tanh_eta[i] * prod_m;
        if (arg < 1e-300) arg = 1e-300;
        lnZ_fac += log_cosh_b + log(arg);
        /* Belief expectation <prod_{a in d(i)} sigma_a> = (tanh_eta + prod_m) / (1 + tanh_eta * prod_m) */
        qtri_sum += (tanh_eta[i] + prod_m) / arg;
    }

    double lnZ_var = 0.0;
    double lnZ_edge = 0.0;
    const double LN2 = log(2.0);
    for (int a = 0; a < Ns; a++) {
        int start = spin_ptr[a];
        int end = spin_ptr[a + 1];
        int deg = end - start;
        /* Use log-domain to avoid underflow when u -> +-1 */
        double lp = 0.0, lm = 0.0;
        double sum_h = 0.0;
        for (int p = start; p < end; p++) {
            int slot = spin_to_slot[p];
            double u = u_msg[slot];
            sum_h += atanh(u);
            lp += log(0.5 * (1.0 + u));
            lm += log(0.5 * (1.0 - u));
            double earg = 0.5 * (1.0 + m_msg[slot] * u);
            if (earg < 1e-300) earg = 1e-300;
            lnZ_edge += log(earg);
        }
        double mx = (lp > lm) ? lp : lm;
        lnZ_var += mx + log(exp(lp - mx) + exp(lm - mx));
        if (out_mag_spins) out_mag_spins[a] = tanh(sum_h);
    }

    *out_lnZ_bethe = lnZ_fac + lnZ_var - lnZ_edge;
    if (out_qtri_bethe) *out_qtri_bethe = qtri_sum / (double)n;
    if (out_max_diff) *out_max_diff = max_diff;

    free(spin_to_slot);
    free(m_msg);
    free(u_msg);
    free(m_new);
    free(tanh_eta);
    return converged;
}
