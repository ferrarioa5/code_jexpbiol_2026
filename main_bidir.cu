// CUDA Arnold-tongue sweep — BIDIRECTIONALLY COUPLED oscillators.
//
// One unified tool for every oscillator model used in the paper:
//   --model matsuoka   Matsuoka half-centre (continuous ODE, RK4)
//   --model vdp        Van der Pol oscillator (continuous ODE, RK4)
//   --model adex       4-neuron AdEx spiking CPG (forward Euler + bursts)
//
// Two oscillators with mutual coupling K.  Intrinsic (burst) frequencies are
// set symmetrically around f0:
//
//    f1 = f0 + df/2,    f2 = f0 − df/2
//
// via timescale mapping  τ_i = τ_ref · f0 / f_i  (i = 1, 2).
//
// The swept x-axis parameter is df, linearly spaced.  This makes the
// p:q resonance appear at  df = 2(q−p)/(q+p), symmetric about df = 0.
//
// Winding number  W = |Θ_2| / |Θ_1|:
//   matsuoka / vdp : atan2 phase accumulation about the limit-cycle centroid.
//   adex           : burst-onset continuous-phase ratio (burst-count ratio when
//                    the continuous estimate fails).
//
// Compilation:
//   nvcc main_bidir.cu -o bidir_sweep -arch=native --expt-relaxed-constexpr
// (-arch=native targets the installed GPU; arnold_tongues.ipynb uses the same flags.)
//
// Usage:
//   ./bidir_sweep --model matsuoka|vdp|adex [--n-df 256] [--n-K 128]
//                 [--df-min -1.2] [--df-max 1.2] [--K-min 0] [--K-max 0.7]
//                 [--n-trans N] [--n-wind N] [--dt h]
//                 [--mu X] [--outdir PATH] [--quiet]
//
// Note: for --model adex the integration step --dt is in milliseconds and the
// coupling range --K-max is much larger (synaptic current in pA); for the
// continuous models --dt is in seconds.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(expr)                                                      \
    do {                                                                      \
        cudaError_t _err = (expr);                                            \
        if (_err != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s at %s:%d -- %s\n",            \
                         #expr, __FILE__, __LINE__,                           \
                         cudaGetErrorString(_err));                           \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

typedef float  Real;
typedef double Time;

#define MATSUOKA_NEQN 8
#define VDP_NEQN      4
#define TWO_PI_F      6.2831853071795865f

enum ModelKind { MODEL_MATSUOKA = 0, MODEL_VDP = 1, MODEL_ADEX = 2 };

static const char *model_name(int kind) {
    switch (kind) {
        case MODEL_MATSUOKA: return "matsuoka";
        case MODEL_VDP:      return "vdp";
        case MODEL_ADEX:     return "adex";
        default:             return "unknown";
    }
}

// ---------------------------------------------------------------------------
// AdEx neuron parameters (mV, ms, pA, nS, MΩ  — internally consistent)
// ---------------------------------------------------------------------------
//   1 pA · 1 MΩ = 10⁻¹² A · 10⁶ Ω = 10⁻⁶ V = 10⁻³ mV.
// To keep equations consistent we express R_m as mV/pA:  80 MΩ → 0.08 mV/pA,
// so I_ext = 500 pA → 40 mV depolarisation.
#define ADEX_TAU_SCALE 1.0f

#define ADEX_TAU_M     (16.7f * ADEX_TAU_SCALE)    // ms
#define ADEX_R_M        0.08f                       // mV/pA  (= 80 MΩ · 10⁻³)
#define ADEX_V_REST   -70.0f                        // mV
#define ADEX_V_RHEO   -50.0f                        // mV
#define ADEX_V_RESET  -52.0f                        // mV
#define ADEX_V_THRES    0.0f                        // mV
#define ADEX_DELTA_T    2.0f                        // mV
#define ADEX_A_GAIN     0.002f                      // nS
#define ADEX_TAU_W     (180.0f * ADEX_TAU_SCALE)    // ms
#define ADEX_DELTA_W   50.0f                        // pA
#define ADEX_I_EXT    500.0f                        // pA
#define ADEX_TAU_REFR   0.0f                        // ms
#define ADEX_TAU_S     (30.0f * ADEX_TAU_SCALE)     // ms
#define ADEX_J_INTRA  200.0f                        // pA  (absolute value; sign → inhibitory)

#define N_NEURONS       4
#define N_STATE        12          // 4 neurons × (v, w, I_syn)
#define IDX_V(i)       ((i)*3)
#define IDX_W(i)       ((i)*3 + 1)
#define IDX_ISYN(i)    ((i)*3 + 2)

// ---------------------------------------------------------------------------
// Parameter block (constant memory) — superset over all models.
// ---------------------------------------------------------------------------

struct Params {
    int  kind;
    Real tau_ref;           // timescale that gives f0 = 1 Hz autonomously
    Real adapt_ratio;       // tau_a/tau_r  (Matsuoka only)
    Real beta;              // self-inhibition (Matsuoka)
    Real w_intra;           // intra-oscillator inhibition (Matsuoka)
    Real c;                 // tonic drive (Matsuoka)
    Real mu;                // VdP nonlinearity
    Real I_ext;             // VdP external current
    Real f0;                // centre frequency (Hz)
    Time T0;                // autonomous period at f0 (s)
    Real cx, cy;            // centroid of first neuron at df = 0
    Real cx2, cy2;          // centroid of second neuron (Matsuoka only)
    Time h_step;            // integration step (s for ODE models, ms for AdEx)
    int  n_trans;           // transient periods
    int  n_wind;            // measurement periods
};

__constant__ __device__ Params g_par;

// ===========================================================================
// Continuous-ODE models (matsuoka / vdp) — device dynamics
// ===========================================================================

__device__ __forceinline__ Real relu(Real x) { return x > (Real)0 ? x : (Real)0; }

// Both oscillator timescales depend on df:
//   τ_1 = τ_ref * f0 / (f0 + df/2),   τ_2 = τ_ref * f0 / (f0 - df/2)
__device__ void dydt_matsuoka(Time t, const Real *y, Real *F, Real df, Real K) {
    Real f1 = g_par.f0 + df / (Real)2;
    Real f2 = g_par.f0 - df / (Real)2;
    Real tau_r1 = (f1 > (Real)0) ? g_par.tau_ref * g_par.f0 / f1 : g_par.tau_ref;
    Real tau_a1 = tau_r1 * g_par.adapt_ratio;
    Real tau_r2 = (f2 > (Real)0) ? g_par.tau_ref * g_par.f0 / f2 : g_par.tau_ref;
    Real tau_a2 = tau_r2 * g_par.adapt_ratio;

    Real beta = g_par.beta, w_intra = g_par.w_intra, c = g_par.c;

    Real x1A = y[0], v1A = y[1], x2A = y[2], v2A = y[3];
    Real x1B = y[4], v1B = y[5], x2B = y[6], v2B = y[7];

    F[0] = (-x1A - beta * v1A - w_intra * relu(x2A) + c + K * relu(x1B)) / tau_r1;
    F[1] = (-v1A + relu(x1A)) / tau_a1;
    F[2] = (-x2A - beta * v2A - w_intra * relu(x1A) + c) / tau_r1;
    F[3] = (-v2A + relu(x2A)) / tau_a1;

    F[4] = (-x1B - beta * v1B - w_intra * relu(x2B) + c + K * relu(x1A)) / tau_r2;
    F[5] = (-v1B + relu(x1B)) / tau_a2;
    F[6] = (-x2B - beta * v2B - w_intra * relu(x1B) + c) / tau_r2;
    F[7] = (-v2B + relu(x2B)) / tau_a2;
}

__device__ void dydt_vdp(Time t, const Real *y, Real *F, Real df, Real K) {
    Real f1 = g_par.f0 + df / (Real)2;
    Real f2 = g_par.f0 - df / (Real)2;
    Real tau_1 = (f1 > (Real)0) ? g_par.tau_ref * g_par.f0 / f1 : g_par.tau_ref;
    Real tau_2 = (f2 > (Real)0) ? g_par.tau_ref * g_par.f0 / f2 : g_par.tau_ref;

    Real mu = g_par.mu, I = g_par.I_ext;
    Real xA = y[0], yA = y[1];
    Real xB = y[2], yB = y[3];

    F[0] = yA / tau_1;
    F[1] = (mu * ((Real)1 - xA * xA) * yA - xA - K * xB + I) / tau_1;
    F[2] = yB / tau_2;
    F[3] = (mu * ((Real)1 - xB * xB) * yB - xB - K * xA + I) / tau_2;
}

__device__ void rk4(Real *y, Time t, Time dt, Real df, Real K) {
    int neqn = (g_par.kind == MODEL_MATSUOKA) ? MATSUOKA_NEQN : VDP_NEQN;
    Real F[MATSUOKA_NEQN], k1[MATSUOKA_NEQN], k2[MATSUOKA_NEQN],
         k3[MATSUOKA_NEQN], k4[MATSUOKA_NEQN], yt[MATSUOKA_NEQN];
    Real hdt = (Real)dt;

    auto call_dydt = [&](Real *Y, Real *Fout) {
        if (g_par.kind == MODEL_MATSUOKA)
            dydt_matsuoka(t, Y, Fout, df, K);
        else
            dydt_vdp(t, Y, Fout, df, K);
    };

    call_dydt(y, F);
    for (int j=0; j<neqn; ++j) { k1[j] = hdt*F[j]; yt[j] = y[j] + (Real)0.5*k1[j]; }
    call_dydt(yt, F);
    for (int j=0; j<neqn; ++j) { k2[j] = hdt*F[j]; yt[j] = y[j] + (Real)0.5*k2[j]; }
    call_dydt(yt, F);
    for (int j=0; j<neqn; ++j) { k3[j] = hdt*F[j]; yt[j] = y[j] + k3[j]; }
    call_dydt(yt, F);
    for (int j=0; j<neqn; ++j) { k4[j] = hdt*F[j]; }
    for (int j=0; j<neqn; ++j)
        y[j] += (k1[j] + (Real)2*k2[j] + (Real)2*k3[j] + k4[j]) / (Real)6;
}

__device__ void initial_state(Real *y) {
    if (g_par.kind == MODEL_MATSUOKA) {
        y[0] = (Real)0.1;  y[1] = (Real)0.0;
        y[2] = (Real)-0.1; y[3] = (Real)0.0;
        y[4] = (Real)-0.08; y[5] = (Real)0.0;
        y[6] = (Real)0.08;  y[7] = (Real)0.0;
    } else {
        y[0] = (Real)2.0;  y[1] = (Real)0.0;
        y[2] = (Real)-2.0; y[3] = (Real)0.0;
    }
}

// Winding number: W = |Θ_2| / |Θ_1|  via atan2 phase accumulation
__device__ Time winding_number(Real df, Real K) {
    const Time h = g_par.h_step;
    if (h <= 0.0) return 0.0;

    Real y[MATSUOKA_NEQN];
    initial_state(y);

    long n_trans = llround((double)g_par.n_trans * (double)g_par.T0 / h);
    long n_acc   = llround((double)g_par.n_wind  * (double)g_par.T0 / h);
    if (n_acc < 1) return 0.0;

    Time t = 0.0;
    for (long i = 0; i < n_trans; ++i) { rk4(y, t, h, df, K); t += h; }

    int idx_xA = 0, idx_vA = 1;
    int idx_xB = (g_par.kind == MODEL_MATSUOKA) ? 4 : 2;
    int idx_vB = (g_par.kind == MODEL_MATSUOKA) ? 5 : 3;

    Time theta_1 = 0.0, theta_2 = 0.0;
    Real th1_old = atan2f(y[idx_vA] - g_par.cy, y[idx_xA] - g_par.cx);
    Real th2_old = atan2f(y[idx_vB] - g_par.cy, y[idx_xB] - g_par.cx);

    for (long i = 0; i < n_acc; ++i) {
        rk4(y, t, h, df, K); t += h;
        Real th1_new = atan2f(y[idx_vA] - g_par.cy, y[idx_xA] - g_par.cx);
        Real th2_new = atan2f(y[idx_vB] - g_par.cy, y[idx_xB] - g_par.cx);
        theta_1 += (Time)remainderf(th1_new - th1_old, TWO_PI_F);
        theta_2 += (Time)remainderf(th2_new - th2_old, TWO_PI_F);
        th1_old = th1_new;
        th2_old = th2_new;
    }

    if (fabs(theta_1) < 1e-12) return 0.0;
    return fabs(theta_2) / fabs(theta_1);
}

__global__ void bidir_kernel(const Time *__restrict__ gGlobal,
                             Time *__restrict__ windGlobal,
                             int n_df, int n_K) {
    int tid = threadIdx.x + blockDim.x * blockIdx.x;
    int TOTAL = n_df * n_K;
    if (tid >= TOTAL) return;
    Real df = (Real)gGlobal[tid];
    Real K  = (Real)gGlobal[tid + TOTAL];
    windGlobal[tid] = winding_number(df, K);
}

// ===========================================================================
// AdEx spiking model — device dynamics
// ===========================================================================
// Online burst detector: declares a burst onset when the ISI exceeds a fixed
// threshold (30% of the expected burst period), robustly separating the
// intra-burst (~3-8% of period) and inter-burst (~100% of period) clusters.

struct BurstDetector {
    Real last_spike;       // time of previous spike (ms)
    int  n_bursts;         // number of bursts detected in measurement window
    bool started;          // have we entered the measurement window?
    bool have_burst;       // has at least one burst been seen?
    // For continuous (fractional) phase:
    Real first_ts[2];      // times of first two burst onsets in meas. window
    Real last_ts[2];       // times of last  two burst onsets (ring buffer)
    int  first_filled;     // how many of first_ts[] are valid (0,1,2)
};

__device__ void bd_init(BurstDetector *bd) {
    bd->last_spike   = -1e6f;
    bd->n_bursts     = 0;
    bd->started      = false;
    bd->have_burst   = false;
    bd->first_ts[0]  = 0.0f;
    bd->first_ts[1]  = 0.0f;
    bd->last_ts[0]   = 0.0f;
    bd->last_ts[1]   = 0.0f;
    bd->first_filled = 0;
}

__device__ void bd_reset_counters(BurstDetector *bd) {
    bd->n_bursts     = 0;
    bd->started      = true;
    bd->first_ts[0]  = 0.0f;
    bd->first_ts[1]  = 0.0f;
    bd->last_ts[0]   = 0.0f;
    bd->last_ts[1]   = 0.0f;
    bd->first_filled = 0;
}

// Feed a spike event at time t (ms).
__device__ bool bd_feed(BurstDetector *bd, Real t, Real isi_threshold) {
    if (bd->last_spike < -1e5f) {
        bd->last_spike = t;
        return false;
    }
    Real isi = t - bd->last_spike;
    bd->last_spike = t;
    if (isi <= 0.0f) return false;

    // Burst onset: ISI exceeds the fixed threshold
    bool is_burst_onset = (isi > isi_threshold) || !bd->have_burst;
    if (is_burst_onset) {
        bd->have_burst = true;
        if (bd->started) {
            if (bd->first_filled < 2)
                bd->first_ts[bd->first_filled++] = t;
            bd->last_ts[0] = bd->last_ts[1];
            bd->last_ts[1] = t;
            bd->n_bursts++;
            return true;
        }
    }
    return false;
}

// Forward Euler step + spike handling + burst detection.
// Per-oscillator timescale: ts_A for neurons 0,1; ts_B for neurons 2,3.
__device__ void euler_step(Real *state, Real dt,
                            Real ts_A, Real ts_B, Real K,
                            BurstDetector *bdA, BurstDetector *bdB,
                            Real t, Real isi_th_A, Real isi_th_B) {
    // Clamp the exponential argument to prevent single-step Euler blow-up.
    auto safe_exp = [&](Real v) {
        Real arg = (v - ADEX_V_RHEO) / ADEX_DELTA_T;
        if (arg > 5.0f) arg = 5.0f;   // cap at exp(5) ≈ 148
        return ADEX_DELTA_T * expf(arg);
    };

    // --- Oscillator A: neurons 0,1 ---
    Real v0 = state[IDX_V(0)], w0 = state[IDX_W(0)], is0 = state[IDX_ISYN(0)];
    Real v1 = state[IDX_V(1)], w1 = state[IDX_W(1)], is1 = state[IDX_ISYN(1)];

    Real I_tot0 = -w0 + ADEX_I_EXT + is0;
    Real I_tot1 = -w1 + ADEX_I_EXT + is1;

    Real dv0 = ( -(v0 - ADEX_V_REST) + safe_exp(v0) + ADEX_R_M * I_tot0 ) / (ADEX_TAU_M * ts_A);
    Real dw0 = (ADEX_A_GAIN * (v0 - ADEX_V_REST) - w0) / (ADEX_TAU_W * ts_A);
    Real ds0 = -is0 / (ADEX_TAU_S * ts_A);

    Real dv1 = ( -(v1 - ADEX_V_REST) + safe_exp(v1) + ADEX_R_M * I_tot1 ) / (ADEX_TAU_M * ts_A);
    Real dw1 = (ADEX_A_GAIN * (v1 - ADEX_V_REST) - w1) / (ADEX_TAU_W * ts_A);
    Real ds1 = -is1 / (ADEX_TAU_S * ts_A);

    // --- Oscillator B: neurons 2,3 ---
    Real v2 = state[IDX_V(2)], w2 = state[IDX_W(2)], is2 = state[IDX_ISYN(2)];
    Real v3 = state[IDX_V(3)], w3 = state[IDX_W(3)], is3 = state[IDX_ISYN(3)];

    Real I_tot2 = -w2 + ADEX_I_EXT + is2;
    Real I_tot3 = -w3 + ADEX_I_EXT + is3;

    Real dv2 = ( -(v2 - ADEX_V_REST) + safe_exp(v2) + ADEX_R_M * I_tot2 ) / (ADEX_TAU_M * ts_B);
    Real dw2 = (ADEX_A_GAIN * (v2 - ADEX_V_REST) - w2) / (ADEX_TAU_W * ts_B);
    Real ds2 = -is2 / (ADEX_TAU_S * ts_B);

    Real dv3 = ( -(v3 - ADEX_V_REST) + safe_exp(v3) + ADEX_R_M * I_tot3 ) / (ADEX_TAU_M * ts_B);
    Real dw3 = (ADEX_A_GAIN * (v3 - ADEX_V_REST) - w3) / (ADEX_TAU_W * ts_B);
    Real ds3 = -is3 / (ADEX_TAU_S * ts_B);

    // Euler update
    Real new_v0 = v0 + dt * dv0;
    Real new_v1 = v1 + dt * dv1;
    Real new_v2 = v2 + dt * dv2;
    Real new_v3 = v3 + dt * dv3;

    state[IDX_W(0)]    = w0 + dt * dw0;
    state[IDX_ISYN(0)] = is0 + dt * ds0;
    state[IDX_W(1)]    = w1 + dt * dw1;
    state[IDX_ISYN(1)] = is1 + dt * ds1;
    state[IDX_W(2)]    = w2 + dt * dw2;
    state[IDX_ISYN(2)] = is2 + dt * ds2;
    state[IDX_W(3)]    = w3 + dt * dw3;
    state[IDX_ISYN(3)] = is3 + dt * ds3;

    // ---- spike detection and handling ----
    // Intra-oscillator couplings:  (0↔1), (2↔3)  with -J_intra
    // Inter-oscillator couplings:  (0↔3), (1↔2)  with -K
    Real J_intra = -ADEX_J_INTRA;   // inhibitory
    Real J_inter = -fabsf(K);       // inhibitory

    // Neuron 0
    if (new_v0 >= ADEX_V_THRES) {
        new_v0 = ADEX_V_RESET;
        state[IDX_W(0)]    += ADEX_DELTA_W;
        state[IDX_ISYN(1)] += J_intra;    // 0→1  (intra)
        state[IDX_ISYN(3)] += J_inter;    // 0→3  (inter)
        bd_feed(bdA, t, isi_th_A);
    }
    // Neuron 1
    if (new_v1 >= ADEX_V_THRES) {
        new_v1 = ADEX_V_RESET;
        state[IDX_W(1)]    += ADEX_DELTA_W;
        state[IDX_ISYN(0)] += J_intra;    // 1→0  (intra)
        state[IDX_ISYN(2)] += J_inter;    // 1→2  (inter)
    }
    // Neuron 2
    if (new_v2 >= ADEX_V_THRES) {
        new_v2 = ADEX_V_RESET;
        state[IDX_W(2)]    += ADEX_DELTA_W;
        state[IDX_ISYN(3)] += J_intra;    // 2→3  (intra)
        state[IDX_ISYN(1)] += J_inter;    // 2→1  (inter)
        bd_feed(bdB, t, isi_th_B);
    }
    // Neuron 3
    if (new_v3 >= ADEX_V_THRES) {
        new_v3 = ADEX_V_RESET;
        state[IDX_W(3)]    += ADEX_DELTA_W;
        state[IDX_ISYN(2)] += J_intra;    // 3→2  (intra)
        state[IDX_ISYN(0)] += J_inter;    // 3→0  (inter)
    }

    state[IDX_V(0)] = new_v0;
    state[IDX_V(1)] = new_v1;
    state[IDX_V(2)] = new_v2;
    state[IDX_V(3)] = new_v3;
}

__device__ void init_state(Real *state) {
    // Neuron 0: depolarised (will spike first)
    state[IDX_V(0)]   = ADEX_V_RHEO - 1.0f;
    state[IDX_W(0)]   = 0.0f;
    state[IDX_ISYN(0)] = 0.0f;
    // Neuron 1: hyperpolarised
    state[IDX_V(1)]   = ADEX_V_REST - 5.0f;
    state[IDX_W(1)]   = 0.0f;
    state[IDX_ISYN(1)] = 0.0f;
    // Neuron 2: hyperpolarised
    state[IDX_V(2)]   = ADEX_V_REST - 5.0f;
    state[IDX_W(2)]   = 0.0f;
    state[IDX_ISYN(2)] = 0.0f;
    // Neuron 3: depolarised
    state[IDX_V(3)]   = ADEX_V_RHEO - 1.0f;
    state[IDX_W(3)]   = 0.0f;
    state[IDX_ISYN(3)] = 0.0f;
}

__device__ Time winding_number_adex(Real df, Real K) {
    // Timescale factors
    Real f1 = g_par.f0 + df * 0.5f;
    Real f2 = g_par.f0 - df * 0.5f;
    Real ts_A = (f1 > 1e-9f) ? g_par.f0 / f1 : 1.0f;
    Real ts_B = (f2 > 1e-9f) ? g_par.f0 / f2 : 1.0f;

    // Physics-based ISI thresholds: 30% of expected burst period.
    Real isi_th_A = 0.3f * (ts_A / g_par.f0) * 1000.0f;
    Real isi_th_B = 0.3f * (ts_B / g_par.f0) * 1000.0f;

    Real state[N_STATE];
    init_state(state);

    BurstDetector bdA, bdB;
    bd_init(&bdA);
    bd_init(&bdB);

    Time dt     = g_par.h_step;                          // ms
    Time T0     = g_par.T0 * 1000.0;                     // ms  (T0 is in seconds)
    Time t_trans = (Time)g_par.n_trans * T0;
    Time t_total = (Time)(g_par.n_trans + g_par.n_wind) * T0;

    long n_steps = (long)llround(t_total / dt);
    if (n_steps < 1) return 0.0;

    Time t = 0.0;
    for (long step = 0; step < n_steps; ++step) {
        // Enter measurement window?
        if (!bdA.started && t >= t_trans) {
            bd_reset_counters(&bdA);
            bd_reset_counters(&bdB);
        }

        euler_step(state, (Real)dt, ts_A, ts_B, K,
                   &bdA, &bdB, (Real)t,
                   isi_th_A, isi_th_B);

        t += dt;
    }

    if (bdA.n_bursts < 2 || bdB.n_bursts < 2)
        return 0.0;

    // ---- Continuous (fractional) phase via linear interpolation ----
    auto continuous_cycle = [](Real t, BurstDetector *bd) -> Real {
        Real t0, t1;
        int  idx;
        if (t <= bd->first_ts[0]) {
            t0  = bd->first_ts[0];
            t1  = bd->first_ts[1];
            idx = 0;
        } else {
            t0  = bd->last_ts[0];
            t1  = bd->last_ts[1];
            idx = bd->n_bursts - 2;
        }
        if (t1 <= t0) return (Real)NAN;
        return (Real)idx + (t - t0) / (t1 - t0);
    };

    Real phase_A_start = continuous_cycle((Real)t_trans, &bdA);
    Real phase_A_end   = continuous_cycle((Real)t_total,  &bdA);
    Real phase_B_start = continuous_cycle((Real)t_trans, &bdB);
    Real phase_B_end   = continuous_cycle((Real)t_total,  &bdB);

    Real theta_A = phase_A_end - phase_A_start;
    Real theta_B = phase_B_end - phase_B_start;

    // Fallback: if continuous phase failed, use integer burst-count ratio
    if (isnan(theta_A) || isnan(theta_B) || isinf(theta_A) || isinf(theta_B)) {
        if (bdA.n_bursts >= 2 && bdB.n_bursts >= 2)
            return (Time)bdB.n_bursts / (Time)bdA.n_bursts;
        return 0.0;
    }

    if (fabsf(theta_A) < 1e-12f) return 0.0;
    return (Time)(fabsf(theta_B) / fabsf(theta_A));
}

__global__ void bidir_adex_kernel(const Time *__restrict__ gGlobal,
                                  Time *__restrict__ windGlobal,
                                  int n_df, int n_K) {
    int tid = (int)(threadIdx.x + blockDim.x * blockIdx.x);
    int TOTAL = n_df * n_K;
    if (tid >= TOTAL) return;

    Real df = (Real)gGlobal[tid];
    Real K  = (Real)gGlobal[tid + TOTAL];
    windGlobal[tid] = winding_number_adex(df, K);
}

// ===========================================================================
// Host: autonomous reference oscillator at df = 0  (matsuoka / vdp)
// ===========================================================================

static void host_rhs_matsuoka_auto(const double *y, double *F,
                                    double tau_r, double tau_a,
                                    double beta, double w, double c) {
    auto relu_h = [](double x) { return x > 0.0 ? x : 0.0; };
    double x1 = y[0], v1 = y[1], x2 = y[2], v2 = y[3];
    F[0] = (-x1 - beta * v1 - w * relu_h(x2) + c) / tau_r;
    F[1] = (-v1 + relu_h(x1)) / tau_a;
    F[2] = (-x2 - beta * v2 - w * relu_h(x1) + c) / tau_r;
    F[3] = (-v2 + relu_h(x2)) / tau_a;
}
static void host_rhs_vdp_auto(const double *y, double *F,
                               double tau, double mu, double I) {
    double x = y[0], yv = y[1];
    F[0] = yv / tau;
    F[1] = (mu * (1.0 - x * x) * yv - x + I) / tau;
}

static void host_rk4_auto(void (*rhs)(const double*,double*,double,double,double,double,double),
                           double *y, double dt, int neqn,
                           double p1, double p2, double p3, double p4, double p5) {
    double F[8], k1[8], k2[8], k3[8], k4[8], yt[8];
    rhs(y, F, p1, p2, p3, p4, p5);
    for (int j=0; j<neqn; ++j) { k1[j] = dt*F[j]; yt[j] = y[j] + 0.5*k1[j]; }
    rhs(yt, F, p1, p2, p3, p4, p5);
    for (int j=0; j<neqn; ++j) { k2[j] = dt*F[j]; yt[j] = y[j] + 0.5*k2[j]; }
    rhs(yt, F, p1, p2, p3, p4, p5);
    for (int j=0; j<neqn; ++j) { k3[j] = dt*F[j]; yt[j] = y[j] + k3[j]; }
    rhs(yt, F, p1, p2, p3, p4, p5);
    for (int j=0; j<neqn; ++j) { k4[j] = dt*F[j]; }
    for (int j=0; j<neqn; ++j)
        y[j] += (k1[j] + 2.0*k2[j] + 2.0*k3[j] + k4[j]) / 6.0;
}

static void reference_oscillator(int kind,
                                 double tau_ref, double adapt_ratio,
                                 double beta, double w_intra, double c,
                                 double mu, double I_ext,
                                 double dt, double tTransient, double tSample,
                                 double *T_out,
                                 double *cx_out, double *cy_out,
                                 double *cx2_out, double *cy2_out) {
    int neqn = (kind == MODEL_MATSUOKA) ? 4 : 2;
    double y[8] = {0};
    if (kind == MODEL_MATSUOKA)
        { y[0]=0.1; y[1]=0.0; y[2]=-0.1; y[3]=0.0; }
    else
        { y[0]=2.0; y[1]=0.0; }

    int N_trans = (int)std::ceil(tTransient / dt);
    int N_samp  = (int)std::ceil(tSample    / dt);

    void (*rhs)(const double*,double*,double,double,double,double,double) =
        (kind == MODEL_MATSUOKA) ? host_rhs_matsuoka_auto : nullptr;
    auto rhs_vdp_wrap = [](const double *yy, double *F,
                            double p1,double p2,double p3,double p4,double p5) {
        host_rhs_vdp_auto(yy, F, p1, p2, p3);
    };

    for (int i = 0; i < N_trans; ++i) {
        if (kind == MODEL_MATSUOKA)
            host_rk4_auto(rhs, y, dt, neqn, tau_ref, tau_ref*adapt_ratio, beta, w_intra, c);
        else
            host_rk4_auto(rhs_vdp_wrap, y, dt, neqn, tau_ref, mu, I_ext, 0.0, 0.0);
    }

    std::vector<double> xs(N_samp);
    {
        double yl[8]; for (int j=0;j<neqn;++j) yl[j]=y[j];
        for (int i = 0; i < N_samp; ++i) {
            xs[i] = yl[0];
            if (kind == MODEL_MATSUOKA)
                host_rk4_auto(rhs, yl, dt, neqn, tau_ref, tau_ref*adapt_ratio, beta, w_intra, c);
            else
                host_rk4_auto(rhs_vdp_wrap, yl, dt, neqn, tau_ref, mu, I_ext, 0.0, 0.0);
        }
    }

    // positive-going zero crossings
    std::vector<double> crossings;
    for (int i = 1; i < N_samp; ++i) {
        if (xs[i-1] < 0.0 && xs[i] >= 0.0 && xs[i] > xs[i-1]) {
            double frac = (0.0 - xs[i-1]) / (xs[i] - xs[i-1]);
            crossings.push_back((i - 1 + frac) * dt);
        }
    }
    if (crossings.size() < 2) {
        std::fprintf(stderr, "reference_oscillator: too few zero crossings\n");
        std::exit(EXIT_FAILURE);
    }
    std::vector<double> diffs;
    for (size_t i = 1; i < crossings.size(); ++i)
        diffs.push_back(crossings[i] - crossings[i-1]);
    std::sort(diffs.begin(), diffs.end());
    double T = diffs[diffs.size() / 2];
    *T_out = T;
    double t0 = crossings[0];

    {
        double yl[8]; for (int j=0;j<neqn;++j) yl[j]=y[j];
        double tcur = 0.0;
        auto advance = [&]() {
            if (kind == MODEL_MATSUOKA)
                host_rk4_auto(rhs, yl, dt, neqn, tau_ref, tau_ref*adapt_ratio, beta, w_intra, c);
            else
                host_rk4_auto(rhs_vdp_wrap, yl, dt, neqn, tau_ref, mu, I_ext, 0.0, 0.0);
            tcur += dt;
        };
        while (tcur < t0) advance();
        double sx=0, sy=0, sx2=0, sy2=0; int cnt=0;
        while (tcur < t0 + T) {
            sx += yl[0]; sy += yl[1];
            if (kind == MODEL_MATSUOKA) { sx2 += yl[2]; sy2 += yl[3]; }
            ++cnt; advance();
        }
        *cx_out  = (cnt>0) ? sx/cnt  : 0.0;
        *cy_out  = (cnt>0) ? sy/cnt  : 0.0;
        *cx2_out = (cnt>0) ? sx2/cnt : 0.0;
        *cy2_out = (cnt>0) ? sy2/cnt : 0.0;
    }
}

// ===========================================================================
// Host: autonomous burst frequency at df = 0, K = 0  (adex)
// ===========================================================================
// Simulates one 4-neuron CPG on the CPU to measure f0 (burst frequency),
// using a two-cluster adaptive ISI threshold.

struct HostBurstDetector {
    double last_spike;
    double short_isi;
    double long_isi;
    double isi_th;
    int    n_bursts;
    double first_burst;
    double last_burst;
    bool   started;
    bool   have_burst;
};

static void hbd_init(HostBurstDetector *hbd) {
    hbd->last_spike  = -1e6;
    hbd->short_isi   = -1.0;
    hbd->long_isi    = -1.0;
    hbd->isi_th      = 1e6;
    hbd->n_bursts    = 0;
    hbd->first_burst = -1.0;
    hbd->last_burst  = -1.0;
    hbd->started     = false;
    hbd->have_burst  = false;
}

static void hbd_feed(HostBurstDetector *hbd, double t, double fallback_th) {
    if (hbd->last_spike < -1e5) { hbd->last_spike = t; return; }
    double isi = t - hbd->last_spike;
    hbd->last_spike = t;
    if (isi <= 0.0) return;

    if (hbd->short_isi < 0.0) {
        hbd->short_isi = isi;
        hbd->long_isi  = isi * 5.0;
        hbd->isi_th    = isi * 3.0;
    } else {
        const double alpha = 0.1;
        double d_short = fabs(isi - hbd->short_isi);
        double d_long  = fabs(isi - hbd->long_isi);
        if (d_short <= d_long)
            hbd->short_isi = (1.0 - alpha) * hbd->short_isi + alpha * isi;
        else
            hbd->long_isi  = (1.0 - alpha) * hbd->long_isi  + alpha * isi;
        double geom = sqrt(hbd->short_isi * hbd->long_isi);
        hbd->isi_th = fmax(geom, fallback_th);
    }

    bool is_burst_onset = (isi > hbd->isi_th) || !hbd->have_burst;
    if (is_burst_onset) {
        hbd->have_burst = true;
        if (hbd->started) {
            if (hbd->n_bursts == 0) hbd->first_burst = t;
            hbd->last_burst = t;
            hbd->n_bursts++;
        }
    }
}

static void host_euler_step(double *state, double dt, double ts,
                             HostBurstDetector *hbd, double t,
                             double fallback_th) {
    double v0 = state[0], w0 = state[1], is0 = state[2];
    double v1 = state[3], w1 = state[4], is1 = state[5];
    double v2 = state[6], w2 = state[7], is2 = state[8];
    double v3 = state[9], w3 = state[10], is3 = state[11];

    auto safe_exp = [&](double v) {
        double arg = (v - ADEX_V_RHEO) / ADEX_DELTA_T;
        if (arg > 5.0) arg = 5.0;
        return ADEX_DELTA_T * exp(arg);
    };

    auto rhs_v = [&](double v, double I_tot, double ts_eff) {
        double v_lin = -(v - ADEX_V_REST);
        double v_exp = safe_exp(v);
        return (v_lin + v_exp + ADEX_R_M * I_tot) / (ADEX_TAU_M * ts_eff);
    };
    auto rhs_w = [&](double v, double w, double ts_eff) {
        return (ADEX_A_GAIN * (v - ADEX_V_REST) - w) / (ADEX_TAU_W * ts_eff);
    };
    auto rhs_s = [&](double is, double ts_eff) {
        return -is / (ADEX_TAU_S * ts_eff);
    };

    double I0 = -w0 + ADEX_I_EXT + is0;
    double I1 = -w1 + ADEX_I_EXT + is1;
    double I2 = -w2 + ADEX_I_EXT + is2;
    double I3 = -w3 + ADEX_I_EXT + is3;

    double nv0 = v0 + dt * rhs_v(v0, I0, ts);
    double nv1 = v1 + dt * rhs_v(v1, I1, ts);
    double nv2 = v2 + dt * rhs_v(v2, I2, ts);
    double nv3 = v3 + dt * rhs_v(v3, I3, ts);

    state[1]  = w0 + dt * rhs_w(v0, w0, ts);
    state[2]  = is0 + dt * rhs_s(is0, ts);
    state[4]  = w1 + dt * rhs_w(v1, w1, ts);
    state[5]  = is1 + dt * rhs_s(is1, ts);
    state[7]  = w2 + dt * rhs_w(v2, w2, ts);
    state[8]  = is2 + dt * rhs_s(is2, ts);
    state[10] = w3 + dt * rhs_w(v3, w3, ts);
    state[11] = is3 + dt * rhs_s(is3, ts);

    double J_intra = -ADEX_J_INTRA;

    // Neuron 0 (oscillator A) — burst detection on this neuron
    if (nv0 >= ADEX_V_THRES) {
        nv0 = ADEX_V_RESET;  state[1] += ADEX_DELTA_W;
        state[5]  += J_intra;   // 0→1
        hbd_feed(hbd, t, fallback_th);
    }
    if (nv1 >= ADEX_V_THRES) {
        nv1 = ADEX_V_RESET;  state[4] += ADEX_DELTA_W;
        state[2]  += J_intra;   // 1→0
    }
    if (nv2 >= ADEX_V_THRES) {
        nv2 = ADEX_V_RESET;  state[7] += ADEX_DELTA_W;
        state[11] += J_intra;   // 2→3
    }
    if (nv3 >= ADEX_V_THRES) {
        nv3 = ADEX_V_RESET;  state[10] += ADEX_DELTA_W;
        state[8]  += J_intra;   // 3→2
    }

    state[0] = nv0;  state[3] = nv1;
    state[6] = nv2;  state[9] = nv3;
}

static double measure_f0(double dt_ms) {
    double state[12];
    state[0] = ADEX_V_RHEO - 1.0;  state[1] = 0.0;  state[2] = 0.0;
    state[3] = ADEX_V_REST - 5.0;  state[4] = 0.0;  state[5] = 0.0;
    state[6] = ADEX_V_REST - 5.0;  state[7] = 0.0;  state[8] = 0.0;
    state[9] = ADEX_V_RHEO - 1.0;  state[10]= 0.0;  state[11]= 0.0;

    HostBurstDetector hbd;
    hbd_init(&hbd);

    double fallback_th = 2.0 * ADEX_TAU_M;  // 33.4 ms at t_scale=1

    // Transient: let the network settle
    double t_transient = 500.0;   // ms
    long n_trans_steps = (long)std::ceil(t_transient / dt_ms);
    double t = 0.0;
    for (long i = 0; i < n_trans_steps; ++i) {
        host_euler_step(state, dt_ms, 1.0, &hbd, t, fallback_th);
        t += dt_ms;
    }

    // Measurement window
    hbd.started = true;
    hbd.n_bursts = 0;
    hbd.first_burst = -1.0;
    hbd.last_burst  = -1.0;

    double t_measure = 5000.0;   // 5 seconds
    long n_meas_steps = (long)std::ceil(t_measure / dt_ms);
    for (long i = 0; i < n_meas_steps; ++i) {
        host_euler_step(state, dt_ms, 1.0, &hbd, t, fallback_th);
        t += dt_ms;
    }

    if (hbd.n_bursts < 3 || hbd.first_burst < 0.0 || hbd.last_burst <= hbd.first_burst) {
        std::fprintf(stderr, "measure_f0: too few bursts (%d)\n", hbd.n_bursts);
        std::exit(EXIT_FAILURE);
    }

    double T_burst = (hbd.last_burst - hbd.first_burst) / (double)(hbd.n_bursts - 1);  // ms
    return 1000.0 / T_burst;   // Hz
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

struct CLI {
    ModelKind model = MODEL_VDP;
    int  n_df = 256, n_K = 128;
    double df_min = -1.2, df_max = 1.2;
    double K_min  =  0.0, K_max  = 0.7;
    int    n_trans = 80, n_wind = 300;
    double dt = 1e-3;
    bool   dt_set = false;
    double mu = 0.0;
    bool   mu_set = false;
    std::string outdir = ".";
    bool   quiet = false;
};

static void usage() {
    std::cout <<
        "Usage: bidir_sweep [options]\n"
        "  --model matsuoka|vdp|adex\n"
        "  --n-df N            grid along df (default 256)\n"
        "  --n-K  M            grid along K  (default 128)\n"
        "  --df-min X, --df-max X\n"
        "  --K-min X,  --K-max X\n"
        "  --n-trans N         transient periods\n"
        "  --n-wind  N         measurement periods\n"
        "  --dt h              integration step (s for ode models, ms for adex)\n"
        "  --mu X              VdP mu override (default 1.0)\n"
        "  --outdir PATH       output directory (default .)\n"
        "  --quiet\n"
        "  --help\n";
}

static bool parse_real(const char *s, double *out) {
    char *e; double v = std::strtod(s, &e);
    if (e == s || *e != '\0') return false;
    *out = v; return true;
}
static bool parse_int(const char *s, int *out) {
    char *e; long v = std::strtol(s, &e, 10);
    if (e == s || *e != '\0') return false;
    *out = (int)v; return true;
}

static CLI parse_cli(int argc, char **argv) {
    CLI c;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto needs = [&](int n) {
            if (i + n >= argc) {
                std::fprintf(stderr, "missing argument for %s\n", a.c_str());
                usage(); std::exit(EXIT_FAILURE);
            }
        };
        if (a == "--model") {
            needs(1); std::string m = argv[++i];
            if (m == "matsuoka") c.model = MODEL_MATSUOKA;
            else if (m == "vdp") c.model = MODEL_VDP;
            else if (m == "adex") c.model = MODEL_ADEX;
            else { std::fprintf(stderr, "unknown model %s\n", m.c_str()); std::exit(1); }
        }
        else if (a == "--n-df")   { needs(1); parse_int(argv[++i], &c.n_df); }
        else if (a == "--n-K")    { needs(1); parse_int(argv[++i], &c.n_K); }
        else if (a == "--df-min") { needs(1); parse_real(argv[++i], &c.df_min); }
        else if (a == "--df-max") { needs(1); parse_real(argv[++i], &c.df_max); }
        else if (a == "--K-min")  { needs(1); parse_real(argv[++i], &c.K_min); }
        else if (a == "--K-max")  { needs(1); parse_real(argv[++i], &c.K_max); }
        else if (a == "--n-trans"){ needs(1); parse_int(argv[++i], &c.n_trans); }
        else if (a == "--n-wind") { needs(1); parse_int(argv[++i], &c.n_wind); }
        else if (a == "--dt")     { needs(1); parse_real(argv[++i], &c.dt); c.dt_set = true; }
        else if (a == "--mu")     { needs(1); parse_real(argv[++i], &c.mu); c.mu_set = true; }
        else if (a == "--outdir") { needs(1); c.outdir = argv[++i]; }
        else if (a == "--quiet")  { c.quiet = true; }
        else if (a == "--help" || a == "-h") { usage(); std::exit(0); }
        else { std::fprintf(stderr, "unknown option: %s\n", a.c_str()); usage(); std::exit(1); }
    }
    // AdEx integrates in ms; default to a finer step unless the user set one.
    if (c.model == MODEL_ADEX && !c.dt_set) c.dt = 0.01;
    return c;
}

// ---------------------------------------------------------------------------

int main(int argc, char **argv) {
    CLI cli = parse_cli(argc, argv);

    Params par{};
    par.kind     = cli.model;
    par.h_step   = cli.dt;
    par.n_trans  = cli.n_trans;
    par.n_wind   = cli.n_wind;

    if (cli.model == MODEL_ADEX) {
        // Measure autonomous burst frequency on CPU
        if (!cli.quiet)
            std::cout << "Measuring autonomous burst frequency (df=0, K=0) ..."
                      << std::flush;
        double f0 = measure_f0(cli.dt);
        par.f0 = (Real)f0;
        par.T0 = (Time)(1.0 / f0);
        if (!cli.quiet)
            std::cout << " f0 = " << f0 << " Hz,  T0 = " << par.T0 << " s\n";
    } else {
        par.f0 = (Real)1.0;
        if (cli.model == MODEL_MATSUOKA) {
            par.tau_ref     = (Real)0.112;
            par.adapt_ratio = (Real)2.0;
            par.beta        = (Real)2.5;
            par.w_intra     = (Real)2.5;
            par.c           = (Real)1.0;
        } else {
            par.tau_ref = (Real)0.15;
            par.mu      = cli.mu_set ? (Real)cli.mu : (Real)1.0;
            par.I_ext   = (Real)0.0;
        }

        // Autonomous reference oscillator at df = 0
        double T0=0, cx=0, cy=0, cx2=0, cy2=0;
        double tTrans = (cli.model==MODEL_MATSUOKA) ? 20.0 : 30.0;
        double tSamp  = tTrans;
        reference_oscillator(par.kind, par.tau_ref, par.adapt_ratio,
                             par.beta, par.w_intra, par.c,
                             par.mu, par.I_ext,
                             std::min(cli.dt, 1e-4), tTrans, tSamp,
                             &T0, &cx, &cy, &cx2, &cy2);

        par.T0   = T0;
        par.cx   = (Real)cx;   par.cy   = (Real)cy;
        par.cx2  = (Real)cx2;  par.cy2  = (Real)cy2;

        if (!cli.quiet) {
            std::cout << "  τ_ref=" << par.tau_ref << " T0=" << par.T0
                      << " f0=" << par.f0
                      << " centroid=(" << cx << ", " << cy << ")\n";
        }
    }

    if (!cli.quiet) {
        std::cout << "bidir_sweep model=" << model_name(cli.model)
                  << " grid=" << cli.n_df << "x" << cli.n_K
                  << " df in [" << cli.df_min << ", " << cli.df_max << "]"
                  << " K in [" << cli.K_min << ", " << cli.K_max << "]"
                  << " n_trans=" << par.n_trans << " n_wind=" << par.n_wind
                  << " dt=" << par.h_step << "\n";
    }

    CUDA_CHECK(cudaMemcpyToSymbol(g_par, &par, sizeof(par)));

    const int n_df = cli.n_df, n_K = cli.n_K, TOTAL = n_df * n_K;
    auto sample_axis = [](double a, double b, int n, int i) {
        if (n <= 1) return a;
        return a + (double)i / (double)(n - 1) * (b - a);
    };

    std::vector<Time> gHost(TOTAL * 2);
    for (int i = 0; i < n_df; ++i) {
        double df_i = sample_axis(cli.df_min, cli.df_max, n_df, i);
        for (int j = 0; j < n_K; ++j) {
            int idx = i + n_df * j;
            gHost[idx]         = df_i;
            gHost[idx + TOTAL] = sample_axis(cli.K_min, cli.K_max, n_K, j);
        }
    }

    Time *gDev = nullptr, *windDev = nullptr;
    CUDA_CHECK(cudaMalloc(&gDev,    TOTAL * 2 * sizeof(Time)));
    CUDA_CHECK(cudaMalloc(&windDev, TOTAL * sizeof(Time)));
    CUDA_CHECK(cudaMemcpy(gDev, gHost.data(), TOTAL * 2 * sizeof(Time),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(windDev, 0, TOTAL * sizeof(Time)));

    const int N_BLOCK = 128;
    const int N_GRID  = (TOTAL + N_BLOCK - 1) / N_BLOCK;
    if (!cli.quiet)
        std::cout << "Launching " << N_GRID << " blocks x " << N_BLOCK
                  << " threads (" << TOTAL << " points)\n";

    clock_t t0 = clock();
    if (cli.model == MODEL_ADEX)
        bidir_adex_kernel<<<N_GRID, N_BLOCK>>>(gDev, windDev, n_df, n_K);
    else
        bidir_kernel<<<N_GRID, N_BLOCK>>>(gDev, windDev, n_df, n_K);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());
    double elapsed = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
    if (!cli.quiet) std::cout << "Compute time: " << elapsed << "s\n";

    std::vector<Time> windHost(TOTAL);
    CUDA_CHECK(cudaMemcpy(windHost.data(), windDev, TOTAL * sizeof(Time),
                          cudaMemcpyDeviceToHost));

    auto out_path = [&](const char *name) {
        if (cli.outdir.empty() || cli.outdir == ".") return std::string(name);
        return cli.outdir + "/" + name;
    };
    if (!cli.outdir.empty() && cli.outdir != ".") {
        std::error_code ec;
        std::filesystem::create_directories(cli.outdir, ec);
        if (ec) {
            std::fprintf(stderr, "cannot create outdir '%s'\n", cli.outdir.c_str());
            std::exit(EXIT_FAILURE);
        }
    }
    std::ofstream f1(out_path("g1.txt")), f2(out_path("g2.txt")),
                  fw(out_path("winding.txt"));
    for (auto *os : {&f1, &f2, &fw}) {
        os->setf(std::ios::scientific), os->precision(15);
    }
    for (int i = 0; i < n_df; ++i) {
        for (int j = 0; j < n_K; ++j) {
            int idx = i + n_df * j;
            f1 << gHost[idx]         << "\t";
            f2 << gHost[idx + TOTAL] << "\t";
            fw << windHost[idx]      << "\t";
        }
        f1 << "\n"; f2 << "\n"; fw << "\n";
    }

    {
        std::ofstream fm(out_path("meta.txt"));
        if (fm.is_open()) {
            fm.setf(std::ios::scientific); fm.precision(15);
            fm << "model " << model_name(cli.model) << "\n";
            if (cli.model == MODEL_ADEX) {
                fm << "tau_m "   << ADEX_TAU_M   << "\n"
                   << "tau_w "   << ADEX_TAU_W   << "\n"
                   << "tau_s "   << ADEX_TAU_S   << "\n"
                   << "J_intra " << ADEX_J_INTRA << "\n"
                   << "I_ext "   << ADEX_I_EXT   << "\n"
                   << "delta_w " << ADEX_DELTA_W << "\n";
            } else {
                fm << "tau_ref " << par.tau_ref << "\n";
            }
            fm << "T0 "      << par.T0       << "\n"
               << "f0 "      << par.f0       << "\n"
               << "n_trans " << par.n_trans  << "\n"
               << "n_wind "  << par.n_wind   << "\n"
               << "dt "      << par.h_step   << "\n";
            if (cli.model == MODEL_VDP) fm << "mu " << (double)par.mu << "\n";
        }
    }

    CUDA_CHECK(cudaFree(gDev));
    CUDA_CHECK(cudaFree(windDev));

    if (!cli.quiet && cli.outdir != "." && !cli.outdir.empty())
        std::cout << "Output written to " << cli.outdir << "/\n";
    return 0;
}
