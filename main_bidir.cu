// CUDA Arnold-tongue sweep — BIDIRECTIONALLY COUPLED oscillators.
//
// Two oscillators with mutual coupling K.  Intrinsic frequencies are set
// symmetrically around f0 = 1 Hz:
//
//    f1 = f0 + df/2,    f2 = f0 − df/2
//
// via timescale mapping  τ_i = τ_ref · f0 / f_i  (i = 1, 2).
//
// The swept x-axis parameter is df, linearly spaced.  This makes the
// p:q resonance appear at  df = 2(q−p)/(q+p), symmetric about df = 0.
//
// Winding number  W = |Θ_2| / |Θ_1|  measured via atan2 phase accumulation.
//
// Compilation:
//   nvcc main_bidir.cu -o bidir_sweep -arch=sm_89 --expt-relaxed-constexpr
//
// Usage:
//   ./bidir_sweep --model matsuoka|vdp [--n-df 256] [--n-K 128]
//                 [--df-min -0.6] [--df-max 0.6] [--K-min 0] [--K-max 0.7]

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

enum ModelKind { MODEL_MATSUOKA = 0, MODEL_VDP = 1 };

struct Params {
    int  kind;
    Real tau_ref;           // timescale that gives f0 = 1 Hz autonomously
    Real adapt_ratio;       // tau_a/tau_r  (Matsuoka only)
    Real beta;              // self-inhibition (Matsuoka)
    Real w_intra;           // intra-oscillator inhibition (Matsuoka)
    Real c;                 // tonic drive (Matsuoka)
    Real mu;                // VdP nonlinearity
    Real I_ext;             // VdP external current
    Real f0;                // centre frequency  f0 = 1 Hz
    Time T0;                // autonomous period at f0
    Real cx, cy;            // centroid of first neuron at df = 0
    Real cx2, cy2;          // centroid of second neuron (Matsuoka only)
    Time h_step;
    int  n_trans;           // transient periods
    int  n_wind;            // measurement periods
};

__constant__ __device__ Params g_par;

// ---------------------------------------------------------------------------
// Device dynamics  —  symmetric frequency scheme
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Host: autonomous reference oscillator at df = 0
// ---------------------------------------------------------------------------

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
    double mu = 0.0;
    bool   mu_set = false;
    std::string outdir = ".";
    bool   quiet = false;
};

static void usage() {
    std::cout <<
        "Usage: bidir_sweep [options]\n"
        "  --model matsuoka|vdp\n"
        "  --n-df N            grid along df (default 256)\n"
        "  --n-K  M            grid along K  (default 128)\n"
        "  --df-min X, --df-max X\n"
        "  --K-min X,  --K-max X\n"
        "  --n-trans N         transient periods (default 80)\n"
        "  --n-wind  N         measurement periods (default 300)\n"
        "  --dt h              integration step (default 1e-3)\n"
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
        else if (a == "--dt")     { needs(1); parse_real(argv[++i], &c.dt); }
        else if (a == "--mu")     { needs(1); parse_real(argv[++i], &c.mu); c.mu_set = true; }
        else if (a == "--outdir") { needs(1); c.outdir = argv[++i]; }
        else if (a == "--quiet")  { c.quiet = true; }
        else if (a == "--help" || a == "-h") { usage(); std::exit(0); }
        else { std::fprintf(stderr, "unknown option: %s\n", a.c_str()); usage(); std::exit(1); }
    }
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
    par.f0       = (Real)1.0;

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
        std::cout << "bidir_sweep model=" << (cli.model==MODEL_MATSUOKA?"matsuoka":"vdp")
                  << " grid=" << cli.n_df << "x" << cli.n_K
                  << " df in [" << cli.df_min << ", " << cli.df_max << "]"
                  << " K in [" << cli.K_min << ", " << cli.K_max << "]\n"
                  << "  τ_ref=" << par.tau_ref << " T0=" << par.T0
                  << " f0=" << par.f0
                  << " centroid=(" << cx << ", " << cy << ")"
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
            fm << "model " << (cli.model==MODEL_MATSUOKA?"matsuoka":"vdp") << "\n"
               << "tau_ref " << par.tau_ref << "\n"
               << "T0 "      << par.T0       << "\n"
               << "f0 "      << par.f0       << "\n"
               << "n_trans " << par.n_trans  << "\n"
               << "n_wind "  << par.n_wind   << "\n"
               << "dt "      << par.h_step   << "\n";
            if (cli.model == MODEL_VDP) fm << "mu " << (double)par.mu << "\n";
        }
    }

    CUDA_CHECK(cudaFree(gDev));
    CUDA_CHECK(cudaFree(windDev));
    return 0;
}
