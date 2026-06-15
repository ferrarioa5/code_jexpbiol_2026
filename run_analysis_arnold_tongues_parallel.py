"""Parallel Arnold-tongue sweep for a 2-oscillator spiking CPG."""

import numpy as np
import brian2 as b2
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm


N_TRANS            = 200
N_WIND             = 1500
REFERENCE_DURATION = 100.0
REFERENCE_T_SKIP   = 10.0
ADAPT_DT           = True

N_PER_SYSTEM = 4
INTRA_LINKS = [(0, 1), (1, 0), (2, 3), (3, 2)]
INTER_LINKS = [(0, 3), (3, 0), (1, 2), (2, 1)]

RATIONALS = [(1, 3), (1, 2), (2, 3), (1, 1), (3, 2), (2, 1), (3, 1)]
TONGUE_TOL = 0.015


class ParallelSpikingCPG:
    """Batch of independent 4-neuron CPG systems in one Brian2 network."""

    def __init__(
        self,
        t_scale1_vals,
        t_scale2_vals,
        J_inter_vals,
        J_intra=-200 * b2.pA,
        adapt_dt=True,
    ):
        self.t_scale1_vals = positive_1d(t_scale1_vals, "t_scale1_vals")
        self.t_scale2_vals = positive_1d(t_scale2_vals, "t_scale2_vals")

        if len(self.t_scale1_vals) != len(self.t_scale2_vals):
            raise ValueError("t_scale1_vals and t_scale2_vals must have the same length.")

        self.n_systems = len(self.t_scale1_vals)
        self.n_neurons = N_PER_SYSTEM * self.n_systems
        self.J_intra = J_intra
        self.J_inter_vals = broadcast_system_quantity(
            J_inter_vals,
            self.n_systems,
            "J_inter_vals",
        )

        dt = 0.1 * b2.ms
        if adapt_dt:
            dt *= min(self.t_scale1_vals.min(), self.t_scale2_vals.min())
        b2.defaultclock.dt = dt
        b2.prefs.codegen.target = "cython"

        self.params = dict(
            tau_m=16.7 * b2.ms,
            R_m=80 * b2.Mohm,
            V_rest=-70 * b2.mV,
            V_rheo=-50 * b2.mV,
            V_reset=-52 * b2.mV,
            V_thres=0 * b2.mV,
            Delta_T=2 * b2.mV,
            a_gain=2 * b2.nS,
            tau_w=180 * b2.ms,
            delta_w=50 * b2.pA,
            I_ext=500 * b2.pA,
            t_refr=0 * b2.ms,
            tau_s=30 * b2.ms,
        )

        self._build_neurons()
        self._build_synapses()
        self.spikes = b2.SpikeMonitor(self.pop)
        self.net = b2.Network(self.pop, self.syn, self.spikes)

    def _build_neurons(self):
        eqs = """
        t_scale                         : 1      (constant)
        tau_m_eff = tau_m  * t_scale    : second
        tau_w_eff = tau_w  * t_scale    : second
        tau_s_eff = tau_s  * t_scale    : second
        tau_refr  = t_refr * t_scale    : second

        v_lin = - (v - V_rest)                              : volt
        v_exp = + Delta_T * exp((v - V_rheo) / Delta_T)     : volt
        dv/dt = (v_lin + v_exp + R_m * I_tot) / tau_m_eff   : volt (unless refractory)

        I_tot = -w + I_ext + I_syn                          : amp
        dw/dt = (a_gain * (v - V_rest) - w) / tau_w_eff     : amp
        dI_syn/dt = -I_syn / tau_s_eff                      : amp
        """

        self.pop = b2.NeuronGroup(
            N=self.n_neurons,
            model=eqs,
            threshold="v >= V_thres",
            reset="v = V_reset; w += delta_w",
            refractory="tau_refr",
            method="euler",
            namespace=self.params,
        )

        self.pop.t_scale = np.column_stack(
            (
                self.t_scale1_vals,
                self.t_scale1_vals,
                self.t_scale2_vals,
                self.t_scale2_vals,
            )
        ).ravel()

        self.pop.v = [
            self.params["V_rheo"] - 1 * b2.mV,
            self.params["V_rest"] - 5 * b2.mV,
            self.params["V_rest"] - 5 * b2.mV,
            self.params["V_rheo"] - 1 * b2.mV,
        ] * self.n_systems
        self.pop.w = 0 * b2.pA
        self.pop.I_syn = 0 * b2.pA

    def _build_synapses(self):
        self.syn = b2.Synapses(
            source=self.pop,
            target=self.pop,
            model="J_syn : amp",
            on_pre="I_syn_post += J_syn",
        )

        src, trg, weights = [], [], []
        for system, J_inter in enumerate(self.J_inter_vals):
            base = N_PER_SYSTEM * system

            for i, j in INTRA_LINKS:
                src.append(base + i)
                trg.append(base + j)
                weights.append(-abs(self.J_intra))

            for i, j in INTER_LINKS:
                src.append(base + i)
                trg.append(base + j)
                weights.append(-abs(J_inter))

        self.syn.connect(i=src, j=trg)
        self.syn.J_syn = weights

    def run(self, duration, t_skip):
        self.net.run(duration)
        self.bursts_A, self.bursts_B = self._burst_onsets_by_system()
        duration_s = float(duration / b2.second)

        return np.array(
            [
                winding_number(a, b, t0=t_skip, t1=duration_s)
                for a, b in zip(self.bursts_A, self.bursts_B)
            ],
            dtype=float,
        )

    def _burst_onsets_by_system(self):
        spike_trains = self.spikes.spike_trains()
        bursts_A, bursts_B = [], []

        for system in range(self.n_systems):
            start = N_PER_SYSTEM * system
            spikes_A = np.asarray(spike_trains[start] / b2.second, dtype=float)
            spikes_B = np.asarray(spike_trains[start + 2] / b2.second, dtype=float)
            bursts_A.append(burst_onsets(spikes_A))
            bursts_B.append(burst_onsets(spikes_B))

        return bursts_A, bursts_B


def positive_1d(vals, name):
    vals = np.atleast_1d(np.asarray(vals, dtype=float))
    if vals.ndim != 1 or len(vals) == 0:
        raise ValueError(f"{name} must be a non-empty 1D array.")
    if np.any(vals <= 0.0):
        raise ValueError(f"{name} must contain positive values.")
    return vals


def broadcast_system_quantity(vals, n_systems, name):
    try:
        n_vals = len(vals)
    except TypeError:
        return [vals] * n_systems

    if n_vals == n_systems:
        return list(vals)
    if n_vals == 1:
        return [vals[0]] * n_systems
    raise ValueError(f"{name} must be scalar or length {n_systems}.")


def burst_onsets(spike_train):
    spike_train = np.asarray(spike_train, dtype=float)
    if len(spike_train) == 0:
        return np.array([], dtype=float)

    isis = np.sort(np.diff(spike_train))
    isis = isis[isis > 0.0]
    if len(isis) < 2:
        return spike_train[:1]

    split = int(np.argmax(np.diff(np.log(isis))))
    isi_th = np.sqrt(isis[split] * isis[split + 1])
    starts = np.where(np.diff(spike_train) > isi_th)[0] + 1
    return np.array([burst[0] for burst in np.split(spike_train, starts)], dtype=float)


def continuous_cycle(bursts, t):
    bursts = np.asarray(bursts, dtype=float)
    if len(bursts) < 2:
        return np.nan

    idx = int(np.clip(np.searchsorted(bursts, t) - 1, 0, len(bursts) - 2))
    t0, t1 = bursts[idx], bursts[idx + 1]
    if t1 <= t0:
        return np.nan

    return idx + (t - t0) / (t1 - t0)


def winding_number(bursts_A, bursts_B, t0, t1):
    cycles = [
        continuous_cycle(bursts_A, t0),
        continuous_cycle(bursts_A, t1),
        continuous_cycle(bursts_B, t0),
        continuous_cycle(bursts_B, t1),
    ]
    if not np.all(np.isfinite(cycles)):
        return np.nan

    theta_A = cycles[1] - cycles[0]
    theta_B = cycles[3] - cycles[2]
    if abs(theta_A) < 1e-12:
        return np.nan

    return float(abs(theta_B) / abs(theta_A))


def burst_frequency(bursts, t_skip):
    bursts = np.asarray(bursts, dtype=float)
    bursts = bursts[bursts >= t_skip]
    if len(bursts) < 3:
        return np.nan
    return float(1.0 / np.median(np.diff(bursts)))


def measure_reference_frequency():
    cpg = ParallelSpikingCPG(
        t_scale1_vals=[1.0],
        t_scale2_vals=[1.0],
        J_inter_vals=[0.0 * b2.pA],
        adapt_dt=ADAPT_DT,
    )
    cpg.run(REFERENCE_DURATION * b2.second, t_skip=REFERENCE_T_SKIP)

    f_ref = burst_frequency(cpg.bursts_A[0], REFERENCE_T_SKIP)
    if not np.isfinite(f_ref) or f_ref <= 0.0:
        raise RuntimeError("Could not estimate the reference frequency.")
    return f_ref


def time_scales_from_df(df_vals, f_ref):
    """Convert df = f_A - f_B into equal, opposite frequency detuning."""
    df_vals = np.asarray(df_vals, dtype=float)
    f_A = f_ref + 0.5 * df_vals
    f_B = f_ref - 0.5 * df_vals

    if np.any(f_A <= 0.0) or np.any(f_B <= 0.0):
        raise ValueError("All detunings must satisfy f_A > 0 and f_B > 0.")

    return f_ref / f_A, f_ref / f_B


def run_arnold_tongues(
    n_df=21,
    n_K=21,
    K_max=40.0,
    half_width_factor=1.2,
    n_trans=N_TRANS,
    n_wind=N_WIND,
):
    f_ref = measure_reference_frequency()
    half_width = min(half_width_factor * f_ref, 1.9 * f_ref)

    df_vals = np.linspace(-half_width, half_width, n_df)
    K_vals = np.linspace(0.0, K_max, n_K)

    df_grid = np.tile(df_vals, n_K)
    K_grid = np.repeat(K_vals, n_df)
    t_scale1_vals, t_scale2_vals = time_scales_from_df(df_grid, f_ref)

    T_ref = 1.0 / f_ref
    cpg = ParallelSpikingCPG(
        t_scale1_vals=t_scale1_vals,
        t_scale2_vals=t_scale2_vals,
        J_inter_vals=K_grid * b2.pA,
        adapt_dt=ADAPT_DT,
    )
    W = cpg.run(
        duration=(n_trans + n_wind) * T_ref * b2.second,
        t_skip=n_trans * T_ref,
    ).reshape(n_K, n_df)

    return {
        "f_ref": f_ref,
        "df_vals": df_vals,
        "K_vals": K_vals,
        "W": W,
        "half_width": half_width,
    }


def interpolate_winding(df_vals, W, half_width, n_uniform=512):
    df_axis = np.linspace(-half_width, half_width, n_uniform)
    W_axis = np.full((W.shape[0], n_uniform), np.nan)

    order = np.argsort(df_vals)
    x = df_vals[order]

    for i_K, y in enumerate(W[:, order]):
        valid = np.isfinite(x) & np.isfinite(y)
        if np.sum(valid) >= 2:
            W_axis[i_K] = np.interp(df_axis, x[valid], y[valid])

    return df_axis, W_axis


def snap_to_rationals(W, tol=TONGUE_TOL):
    ratios = np.array([p / q for p, q in RATIONALS], dtype=float)
    labels = [f"{p}:{q}" for p, q in RATIONALS]
    snapped = np.full(W.shape, np.nan)
    valid = (W > 0.0) & np.isfinite(W)

    with np.errstate(divide="ignore", invalid="ignore"):
        logW = np.log(W)

    for i, ratio in enumerate(ratios):
        snapped[valid & (np.abs(logW - np.log(ratio)) < tol)] = i

    return snapped, labels


def plot_tongues(df_vals, K_vals, W, f_ref, half_width):
    df_axis, W_axis = interpolate_winding(df_vals, W, half_width)
    snapped, labels = snap_to_rationals(W_axis)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    im0 = axes[0].pcolormesh(
        df_axis,
        K_vals,
        np.clip(W_axis, 0.0, 4.0),
        cmap="gnuplot",
        shading="auto",
        vmin=0.0,
        vmax=4.0,
        rasterized=True,
    )
    fig.colorbar(im0, ax=axes[0], label="$W$")

    cmap = plt.get_cmap("turbo", len(labels))
    norm = BoundaryNorm(np.arange(-0.5, len(labels) + 0.5, 1.0), cmap.N)
    im1 = axes[1].pcolormesh(
        df_axis,
        K_vals,
        np.ma.masked_invalid(snapped),
        cmap=cmap,
        norm=norm,
        shading="auto",
        rasterized=True,
    )
    axes[1].set_facecolor("#eee")

    cbar = fig.colorbar(im1, ax=axes[1], ticks=np.arange(len(labels)))
    cbar.ax.set_yticklabels(labels)
    cbar.set_label("locked ratio $p:q$")

    for ax in axes:
        ax.set_xlim(df_axis.min(), df_axis.max())
        ax.set_xlabel(r"$\Delta f$")
        ax.set_ylabel(r"inter-segment inhibition $K$ (pA)")
        add_ratio_guides(ax, df_axis, f_ref)

    fig.suptitle(
        f"Spiking CPG — bidirectional coupling     $f_{{ref}}$ = {f_ref:.3g} Hz",
        y=1.015,
        fontweight="bold",
    )
    fig.tight_layout(pad=0.4)
    return fig, axes


def add_ratio_guides(ax, df_axis, f_ref):
    for p, q in RATIONALS:
        x_ref = 2.0 * f_ref * (q - p) / (q + p)
        if not df_axis.min() <= x_ref <= df_axis.max():
            continue

        ax.axvline(x_ref, color="k", alpha=0.35, linestyle="--", linewidth=1.2)
        ax.annotate(
            f"{p}:{q}",
            xy=(x_ref, 1.0),
            xycoords=ax.get_xaxis_transform(),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            color="k",
            alpha=0.85,
            annotation_clip=False,
        )


def run_analysis(plot=True, show=True):
    out = run_arnold_tongues(
        n_df              = 101,
        n_K               = 81,
        K_max             = 40.0,
        half_width_factor = 1.2,
        n_trans           = N_TRANS,
        n_wind            = N_WIND,
    )

    print(f"f_ref = {out['f_ref']:.6f} Hz")
    print(f"W shape = {out['W'].shape}")

    if plot:
        out["fig"], out["axes"] = plot_tongues(
            df_vals=out["df_vals"],
            K_vals=out["K_vals"],
            W=out["W"],
            f_ref=out["f_ref"],
            half_width=out["half_width"],
        )
        if show:
            plt.show()

    return out


if __name__ == "__main__":
    run_analysis()
