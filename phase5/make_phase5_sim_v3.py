#!/usr/bin/env python3
"""Phase 5 simulator v3 — selectable input + built-in gain x drive sweep.

Built 2026-12-07, from Saul's comments on the v2 results (see the v3
addendum in phase5-first-step-decision-sheet.md). v2 (see
make_phase5_sim_v2.py) ran ONE operating point (gain 30, drive chosen
by a calibration rule) and found the coherence readout saturated:
the driven subgraph phase-locked globally, all 22 pair coherences
came out 0.985-0.996, and Spearman(S, coherence) = 0.26 vs 0.18
shuffled compared third-decimal noise. Saul's two directions for v3:

  * INPUT AS A SELECTION. Which neurons receive tonic input is a
    named list in this script (INPUT_NEURONS below) that he can edit
    and re-run — not a calibration algorithm choosing for him. The
    drive value is likewise not picked silently: it is an axis of
    the sweep grid (or DEFAULT_DRIVE for a single run). The script
    REPORTS the firing rates every run produces; it never tunes a
    parameter to make a result come out.
  * A BUILT-IN SWEEP. The script itself loops over gain x drive,
    real W and shuffled-W control at every point, and combines the
    results — so the question "over which parameter ranges does the
    readout discriminate, and does S track the sim there?" is answered
    by the run, not by hand-running one point at a time.

What did NOT change from v2: same 12-neuron labelled subgraph (the
transmitter table labels only 12 of the 62 neurons; the other 50 are
held out, not defaulted), same W rebuild from parsed_graph.json with
the Phase 02 rule, verified against resonator-pairs.87ef7c02.post.json,
same signed fast coupling sign(transmitter) x |w| x gain (ACh +1,
Glu -1 by the GluCl convention, GABA -1; dopamine/serotonin/octopamine
modulatory — simulated and driveable, but no fast outgoing coupling),
same RS parameters (0.02/0.2/-65/8) for every simulated neuron, same
protocol per run: dt 0.5 ms (two-half-step v update), exponential
synapses tau_syn 5 ms, T = 3000 ms, first 500 ms discarded, steady
window 500-2000 ms, one perturbation pulse (+15, 10 ms) to FB5U at
t = 2000 ms. S and P never enter the dynamics; W enters only as |w|.

REGIME CLASSIFICATION (defined here, printed in every output).
From the REAL-W run at each grid point:
  * "silent"  — mean steady-window firing rate across the subgraph
    < 1 Hz;
  * "locked"  — mean peak voltage coherence across the 22 reciprocal
    pairs >= 0.98 (the v2 saturation regime: every pair marches in
    step, so pairwise coherence cannot rank pairs);
  * "partial" — otherwise. Partial points are the discriminating
    regime: the network is active but not globally locked, so pair
    coherences can differ and a ranking test has room to work.
Coherence spread at a point = IQR of its 22 pair coherences.

COMBINED STATISTICS. The headline is the mean Spearman(S_post,
coherence) across the PARTIAL points only, real W vs shuffled
control, with the count of partial points. Averaging over locked
points would average the saturation artefact, so if the grid holds
no partial points the script says so plainly instead. Per pair:
"standout fraction" = fraction of partial points where the pair
ranks in the top 5 by coherence, plus its mean coherence rank and
mean coherence across partial points. (Fallback, labelled wherever
used: if there are no partial points, per-pair statistics are
computed over all non-silent points.)

Outputs (into output/ beside this script):
  * phase5-sim-v3-sweep.csv — one row per grid point.
  * phase5-sim-v3-pairs.csv — per reciprocal pair, combined stats.
  * phase5-sim-v3-regime-map.png — gain x drive regime map.
  * phase5-sim-v3-dashboard.html — standalone dashboard: parameters
    and headline header, regime map as a table, per-pair table, and
    a trace viewer over a few representative runs (dropdown).

Usage:  python3 make_phase5_sim_v3.py            (full sweep)
        python3 make_phase5_sim_v3.py --single   (one run at
        DEFAULT_GAIN / DEFAULT_DRIVE, dashboard only)

Paths: data files are located via EIGEN_RUN_DIR if set, else the
repo-compare copy on this VM; transmitters.json is looked for beside
this script first, then in ~/workspace/your_files/. Outputs always go
to output/ beside this script. No /home/hatch paths are written into
any output.
"""

import csv
import json
import math
import os
import sys

import numpy as np

# --------------------------------------------------------------------- paths
HERE = os.path.dirname(os.path.abspath(__file__))
_RUN_DIR = os.environ.get(
    "EIGEN_RUN_DIR",
    os.path.expanduser(
        "~/workspace/repo-compare/shaul-eigen-decomp/data/processed/"
        "hDelta_ABH_FB_15pre_001_merged_data_v1"))
PARSED_GRAPH = os.path.join(_RUN_DIR, "parsed_graph.json")
RESONATOR_PAIRS = os.path.expanduser(
    "~/workspace/user/files/resonator-pairs.87ef7c02.post.json")
_TX_CANDIDATES = [os.path.join(HERE, "transmitters.json"),
                  os.path.expanduser("~/workspace/your_files/transmitters.json")]
TRANSMITTERS = next((p for p in _TX_CANDIDATES if os.path.exists(p)),
                    _TX_CANDIDATES[-1])
OUTDIR = os.path.join(HERE, "output")

# --------------------------------------------------------------------- input selection
# INPUT — EDIT THIS LIST to choose which neurons receive the tonic
# input drive. Names must be neurons of the labelled subgraph (the
# script warns about any that are not). The default is Saul's
# PFR -> hDelta assumption: the six hDeltaH neurons are the input
# population of the circuit, so they are driven as one population.
# The drive STRENGTH is not chosen here: it is an axis of the sweep
# grid below (or DEFAULT_DRIVE for a --single run). Every run reports
# the firing rates it actually produced.
INPUT_NEURONS = ["hDeltaH1", "hDeltaH2", "hDeltaH3",
                 "hDeltaH4", "hDeltaH7", "hDeltaH8"]

# --------------------------------------------------------------------- frozen knobs
ALPHA = 1.0          # Phase 02 unification, as published
EPS = 0.1            # Phase 02 unification, as published
TAU_SYN = 5.0        # ms, synaptic-current decay
DT = 0.5             # ms integration step (half-step v update, as v2)
RS = dict(a=0.02, b=0.2, c=-65.0, d=8.0)   # regular spiking, every neuron
SIGN = {"acetylcholine": +1.0, "glutamate": -1.0, "gaba": -1.0}
# dopamine / serotonin / octopamine: no fast sign (modulatory, as v1/v2)

GAINS = [10.0, 20.0, 30.0, 60.0, 100.0]    # sweep axis: coupling gain
DRIVES = [2.0, 4.0, 6.0, 10.0, 16.0]       # sweep axis: input drive
DEFAULT_GAIN = 30.0    # for --single runs (the v2 operating point)
DEFAULT_DRIVE = 6.0    # for --single runs (the v2 operating point)

T_TOTAL = 3000.0     # ms
T_TRANSIENT = 500.0  # ms discarded
STEADY = (500.0, 2000.0)   # ms, spectra/coherence window
PULSE_T = 2000.0     # ms
PULSE_MS = 10.0      # ms
PULSE_I = 15.0       # extra current units, on top of the steady state
PULSE_TARGET = "FB5U"
PERT_WINDOW = (2000.0, 2300.0)  # ms, post-pulse spike-count window
BAND = (2.0, 80.0)   # Hz, spectral/coherence band
SANITY_T = 2000.0    # ms for the drive-0 sanity run

LOCKED_COH = 0.98    # regime threshold: mean pair coherence >= -> locked
SILENT_HZ = 1.0      # regime threshold: mean rate < -> silent


# --------------------------------------------------------------------- data
def load_w():
    """Rebuild W from parsed pairs; verify against the resonator-pairs file.

    Same code as v1/v2; the max error is returned for reporting.
    """
    pg = json.load(open(PARSED_GRAPH))
    neurons = [n["neuron_id"] for n in pg["neurons"]]
    idx = {n: i for i, n in enumerate(neurons)}
    n = len(neurons)
    W = np.zeros((n, n))  # W[to, from]
    for p in pg["pairs"]:
        pre, post = p["pre_z"], p["post_z"]
        s = (abs(pre) + abs(post)) / 2.0
        w = s * math.tanh(ALPHA * math.log(post / (pre + EPS)))
        W[idx[p["target"]], idx[p["source"]]] = w
    rp = json.load(open(RESONATOR_PAIRS))
    max_err = 0.0
    for pr in rp["pairs"]:
        max_err = max(max_err,
                      abs(W[idx[pr["b"]], idx[pr["a"]]] - pr["w_ab"]),
                      abs(W[idx[pr["a"]], idx[pr["b"]]] - pr["w_ba"]))
    return neurons, idx, W, rp, max_err


def labelled_subgraph(neurons, idx, W):
    """The 12 neurons the transmitter table labels, and their coupling.

    Same as v1/v2: C[to, from] = sign(tx[from]) * |w|; modulatory -> 0.
    """
    tx = json.load(open(TRANSMITTERS))
    labelled = [n for n in neurons if n in tx]
    missing = [n for n in neurons if n not in tx]
    li = [idx[n] for n in labelled]
    sub_w = W[np.ix_(li, li)]
    C = np.zeros_like(sub_w)
    for j, name in enumerate(labelled):
        sgn = SIGN.get(tx[name], 0.0)
        C[:, j] = sgn * np.abs(sub_w[:, j])
    return labelled, missing, tx, sub_w, C


def shuffled_coupling(C, seed=7):
    """v1/v2's control: same coupling values, wiring randomised (seed 7)."""
    rng = np.random.default_rng(seed)
    mask = ~np.eye(C.shape[0], dtype=bool)
    out = np.zeros_like(C)
    out[mask] = rng.permutation(C[mask])
    return out


# --------------------------------------------------------------------- simulator
def run_network(C, gain, drive, driven_idx, T=T_TOTAL, pulse_idx=None):
    """One Izhikevich run of the labelled subgraph. Identical to v2.

    drive: constant current applied to driven_idx for the whole run.
    pulse: at PULSE_T, PULSE_I extra current for PULSE_MS on pulse_idx.
    Returns (spike times per neuron [ms], v trace [n, steps]).
    Synaptic current: exponential kernel, tau_syn, incremented by C on
    spikes, gain applied at use — the v1/v2 convention.
    """
    n = C.shape[0]
    steps = int(T / DT)
    v = np.full(n, -65.0)
    u = np.full(n, RS["b"] * -65.0)
    i_syn = np.zeros(n)
    decay = math.exp(-DT / TAU_SYN)
    spikes = [[] for _ in range(n)]
    v_trace = np.zeros((n, steps))
    pulse_steps = (int(PULSE_T / DT), int((PULSE_T + PULSE_MS) / DT))
    for t in range(steps):
        i_ext = np.zeros(n)
        if driven_idx:
            i_ext[driven_idx] = drive
        if pulse_idx is not None and pulse_steps[0] <= t < pulse_steps[1]:
            i_ext[pulse_idx] += PULSE_I
        i_tot = i_ext + gain * i_syn
        # two half-steps for v (Izhikevich's reference scheme at dt 0.5-1)
        for _ in range(2):
            v = v + 0.5 * DT * (0.04 * v * v + 5.0 * v + 140.0 - u + i_tot)
        u = u + DT * RS["a"] * (RS["b"] * v - u)
        fired = v >= 30.0
        if np.any(fired):
            for j in np.where(fired)[0]:
                spikes[j].append(t * DT)
            i_syn = i_syn + C[:, fired].sum(axis=1)
            v[fired] = RS["c"]
            u[fired] = u[fired] + RS["d"]
        i_syn = i_syn * decay
        v_trace[:, t] = v
    return [np.array(s) for s in spikes], v_trace


def window_rate(spike_times, t0, t1):
    """Mean firing rate (Hz) of one neuron's spikes inside [t0, t1)."""
    n = int(np.sum((spike_times >= t0) & (spike_times < t1)))
    return n / ((t1 - t0) / 1000.0)


# --------------------------------------------------------------------- readouts
def rankdata(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def dominant_peak(v_window, dt=DT):
    """Dominant FFT peak of a voltage window inside BAND. Returns (f0, power)."""
    x = v_window - np.mean(v_window)
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), d=dt / 1000.0)
    power = np.abs(X) ** 2
    band = (freqs >= BAND[0]) & (freqs <= BAND[1])
    if not np.any(band) or float(np.max(power[band])) <= 0.0:
        return float("nan"), 0.0
    k = np.argmax(np.where(band, power, -np.inf))
    return float(freqs[k]), float(power[k])


def welch_coherence(x, y, dt=DT, nperseg=512):
    """Magnitude-squared coherence (manual Welch). Returns (freqs, coh)."""
    fs = 1000.0 / dt
    win = np.hanning(nperseg)
    step = nperseg // 2
    Pxx = Pyy = Pxy = None
    cnt = 0
    for s in range(0, len(x) - nperseg + 1, step):
        xs = (x[s:s + nperseg] - np.mean(x[s:s + nperseg])) * win
        ys = (y[s:s + nperseg] - np.mean(y[s:s + nperseg])) * win
        X = np.fft.rfft(xs)
        Y = np.fft.rfft(ys)
        if Pxx is None:
            Pxx = np.abs(X) ** 2
            Pyy = np.abs(Y) ** 2
            Pxy = X * np.conj(Y)
        else:
            Pxx += np.abs(X) ** 2
            Pyy += np.abs(Y) ** 2
            Pxy += X * np.conj(Y)
        cnt += 1
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    denom = Pxx * Pyy
    coh = np.where(denom > 0, np.abs(Pxy) ** 2 / np.maximum(denom, 1e-300), 0.0)
    return freqs, coh


def pair_coherence(v_trace, i, j, s0, s1):
    """Peak coherence in BAND between two neurons' steady-window traces."""
    freqs, coh = welch_coherence(v_trace[i, s0:s1], v_trace[j, s0:s1])
    band = (freqs >= BAND[0]) & (freqs <= BAND[1])
    k = np.argmax(np.where(band, coh, -np.inf))
    return float(coh[k]), float(freqs[k])


def envelope_decay(v_trace_row):
    """1/e decay time of the post-pulse voltage-response envelope.

    Same as v2. Returns (decay_ms or None, peak_mV).
    """
    base0, base1 = int(1900.0 / DT), int(2000.0 / DT)
    baseline = float(np.mean(v_trace_row[base0:base1]))
    p0, p1 = int(PERT_WINDOW[0] / DT), int(PERT_WINDOW[1] / DT)
    resp = np.abs(v_trace_row[p0:p1] - baseline)
    k = int(10.0 / DT)
    env = np.convolve(resp, np.ones(k) / k, mode="same")
    head = int(150.0 / DT)
    pk = int(np.argmax(env[:head]))
    peak = float(env[pk])
    if peak < 1.0:
        return None, peak
    below = np.where(env[pk:] < peak / math.e)[0]
    if len(below) == 0:
        return None, peak
    return float(below[0] * DT), peak


def analyse_run(C, gain, drive, driven_idx, pulse_idx, pair_ij, li,
                want_trace=False):
    """Run one network (real or shuffled C) and compute the v2 readouts.

    Returns a dict: rates, f0s, net_f0, mean_rate, coh (per pair),
    coh_freq (per pair), pert (max |excess|, FB5U excess, decay times
    for FB5U and hDeltaH7). With want_trace, also spikes and v_trace.
    """
    spikes, v_trace = run_network(C, gain, drive, driven_idx,
                                  pulse_idx=pulse_idx)
    s0, s1 = int(STEADY[0] / DT), int(STEADY[1] / DT)
    rates = np.array([window_rate(s, *STEADY) for s in spikes])
    f0s = []
    for i in range(C.shape[0]):
        f0, _ = dominant_peak(v_trace[i, s0:s1])
        f0s.append(f0)
    finite_f0 = [f for f in f0s if not math.isnan(f)]
    net_f0 = float(np.median(finite_f0)) if finite_f0 else float("nan")
    coh, coh_freq = [], []
    for (i, j) in pair_ij:
        c, cf = pair_coherence(v_trace, i, j, s0, s1)
        coh.append(c)
        coh_freq.append(cf)
    if float(np.sum(rates)) == 0.0:
        # No spikes anywhere in the steady window: there is no rhythm
        # whose coherence or spectrum could rank pairs. The traces are
        # DC settling (and real vs shuffled runs are literally identical
        # here, since coupling acts only through spikes), so coherence
        # and f0 are undefined — not the 1.0 / 2 Hz artefacts the raw
        # numbers would otherwise report from numerical residue.
        coh = [float("nan")] * len(pair_ij)
        coh_freq = [float("nan")] * len(pair_ij)
        f0s = [float("nan")] * C.shape[0]
        net_f0 = float("nan")
    dur = (PERT_WINDOW[1] - PERT_WINDOW[0]) / 1000.0
    excess = []
    for i in range(C.shape[0]):
        cnt = int(np.sum((spikes[i] >= PERT_WINDOW[0]) &
                         (spikes[i] < PERT_WINDOW[1])))
        excess.append(cnt - rates[i] * dur)
    dec = {}
    for target in (PULSE_TARGET, "hDeltaH7"):
        if target in li:
            dec[target] = envelope_decay(v_trace[li[target]])
    out = dict(rates=rates, f0s=f0s, net_f0=net_f0,
               mean_rate=float(np.mean(rates)),
               coh=np.array(coh), coh_freq=np.array(coh_freq),
               pert=dict(max_abs_excess=float(np.max(np.abs(excess))),
                         fb5u_excess=float(excess[li[PULSE_TARGET]]),
                         decay=dec))
    if want_trace:
        out["spikes"] = spikes
        out["v_trace"] = v_trace
    return out


def classify_regime(mean_rate, mean_coh):
    """Regime of a grid point, from its REAL-W run (see module header)."""
    if mean_rate < SILENT_HZ:
        return "silent"
    if mean_coh >= LOCKED_COH:
        return "locked"
    return "partial"


# --------------------------------------------------------------------- regime map
BG = "#1E1E1E"; INK = "#D4D4D4"; MUT = "#9A9A9A"; GRID = "#3A3A3A"
BLUE = "#569CD6"; TEAL = "#4EC9B0"; PUR = "#C586C0"; YEL = "#DCDCAA"
REGIME_COLORS = {"silent": "#404040", "partial": "#4EC9B0",
                 "locked": "#C586C0"}
REGIME_TEXT = {"silent": "#9A9A9A", "partial": "#10241F", "locked": "#2A1530"}


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{nd}f}"


def make_regime_map(grid, path):
    """grid: dict (gain, drive) -> sweep-row dict. Dark-style heatmap."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    gains = sorted({g for (g, d) in grid})
    drives = sorted({d for (g, d) in grid})
    codes = {"silent": 0, "partial": 1, "locked": 2}
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([REGIME_COLORS["silent"], REGIME_COLORS["partial"],
                           REGIME_COLORS["locked"]])
    M = np.zeros((len(gains), len(drives)))
    for gi, g in enumerate(gains):
        for di, d in enumerate(drives):
            M[gi, di] = codes[grid[(g, d)]["regime"]]
    fig, ax = plt.subplots(figsize=(10.5, 6.4), dpi=150)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.imshow(M, cmap=cmap, vmin=0, vmax=2, aspect="auto")
    for gi, g in enumerate(gains):
        for di, d in enumerate(drives):
            r = grid[(g, d)]
            ax.text(di, gi, f"{r['regime']}\nρ = {fmt(r['rho_S_real'])}",
                    ha="center", va="center", fontsize=10.5,
                    color=REGIME_TEXT[r["regime"]], fontweight="bold")
    ax.set_xticks(range(len(drives)))
    ax.set_xticklabels([f"{d:g}" for d in drives], color=INK)
    ax.set_yticks(range(len(gains)))
    ax.set_yticklabels([f"{g:g}" for g in gains], color=INK)
    ax.set_xlabel("input drive (current units, to the INPUT_NEURONS selection)",
                  color=INK)
    ax.set_ylabel("coupling gain γ (× |w|)", color=INK)
    ax.set_title("Phase 5 sim v3 — regime map\n"
                 f"input selection: {', '.join(INPUT_NEURONS)} (tonic drive)\n"
                 "cell text: regime + Spearman(S_post, coherence), real W",
                 color=INK, fontsize=13, fontweight="bold")
    ax.tick_params(colors=MUT)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.legend(handles=[Patch(facecolor=REGIME_COLORS[k], label=k)
                       for k in ("silent", "partial", "locked")],
              loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3,
              facecolor=BG, edgecolor=GRID, labelcolor=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


# --------------------------------------------------------------------- dashboard
PALETTE = ["#569CD6", "#4EC9B0", "#DCDCAA", "#C586C0", "#E8A33D", "#9CDCFE",
           "#F44747", "#B5CEA8", "#D7BA7D", "#808080", "#CE9178", "#4FC1FF"]
CLASS_LABEL = {"acetylcholine": "acetylcholine (ACh, +)",
               "glutamate": "glutamate (Glu, −)",
               "gaba": "GABA (−)",
               "dopamine": "dopamine (modulatory — no fast coupling)",
               "serotonin": "serotonin (modulatory — no fast coupling)",
               "octopamine": "octopamine (modulatory — no fast coupling)"}

DASH_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Phase 5 sim v3 — sweep dashboard</title>
<style>
 body{background:#111214;color:#D4D4D4;font-family:system-ui,sans-serif;
      margin:18px;max-width:1240px}
 h1{font-size:20px;margin:0 0 4px} h2{font-size:15px;margin:18px 0 6px;color:#9CDCFE}
 .sub{color:#9A9A9A;font-size:13px;margin:0 0 10px;line-height:1.5}
 .panel{background:#1E1E1E;border:1px solid #3A3A3A;border-radius:6px;
        padding:10px 12px;margin-bottom:12px}
 .cols{display:flex;gap:14px;flex-wrap:wrap}
 .side{flex:0 0 300px} .main{flex:1 1 640px;min-width:320px}
 table{border-collapse:collapse;font-size:12.5px}
 th,td{border-bottom:1px solid #3A3A3A;padding:3px 8px;text-align:right}
 th{color:#9CDCFE} td:first-child,th:first-child{text-align:left}
 .grp{margin-bottom:10px} .grp b{color:#DCDCAA;font-size:13px}
 label{display:block;font-size:12.5px;padding:1px 0;cursor:pointer}
 button{background:#2D2D30;color:#D4D4D4;border:1px solid #3A3A3A;
        border-radius:4px;padding:2px 9px;margin:2px 2px 2px 0;cursor:pointer;
        font-size:12px}
 button:hover{background:#3A3A3D}
 .chip{border-color:#C586C0;color:#E3B8E8}
 select{background:#2D2D30;color:#D4D4D4;border:1px solid #3A3A3A;
        border-radius:4px;padding:3px 6px;font-size:12.5px}
 canvas{display:block;width:100%}
 .note{color:#9A9A9A;font-size:12px;line-height:1.5}
 td.regime{font-weight:bold}
</style></head><body>
<h1>Phase 5 simulator v3 — selectable input, built-in gain × drive sweep</h1>
<p class="sub">%%HEADER%%</p>
<div class="panel"><h2 style="margin-top:2px">Parameters, input selection &amp; regime definitions</h2>
<p class="note">%%PARAMS%%</p></div>
<div class="panel"><h2 style="margin-top:2px">Regime map — Spearman(S_post, coherence) per grid point (real W)</h2>
%%REGIME_TABLE%%
<p class="note">Rows: coupling gain γ. Columns: input drive. Cell colour =
regime of the real-W run at that point (see definitions above).</p></div>
<div class="cols">
 <div class="panel side"><h2 style="margin-top:2px">Neurons on the chart</h2>
 %%CONTROLS%%
 <p class="note">Quick-select — top-5 S pairs:</p><div>%%CHIPS%%</div>
 </div>
 <div class="panel main">
  <p class="note" style="margin-top:2px">Representative run:
  <select id="runsel" onchange="setRun(this.value)">%%RUN_OPTIONS%%</select></p>
  <p class="note" id="runinfo">%%RUN_INFO%%</p>
  <canvas id="chart" height="380"></canvas>
  <canvas id="raster" height="190"></canvas>
  <p class="note">Voltage traces (top) and spike raster (bottom) of the
  selected representative run, shared time axis 0–3000 ms. Purple line =
  the perturbation pulse to FB5U at 2000 ms (+15 units, 10 ms) on top of
  the steady state. Traces downsampled to 1 point/ms.</p>
 </div>
</div>
<div class="panel"><h2 style="margin-top:2px">Reciprocal pairs — combined statistics</h2>
<p class="note">%%PAIR_BASIS%%</p>
%%PAIR_TABLE%%</div>
<script>
const DATA = %%DATA%%;
const cv = document.getElementById('chart'), cx = cv.getContext('2d');
const rv = document.getElementById('raster'), rx = rv.getContext('2d');
const CH = {chart:380, raster:190};
function fitCanvas(c){ const r=c.getBoundingClientRect();
  const H = CH[c.id];
  c.style.height = H+'px';
  c.width=Math.round(r.width*2); c.height=H*2;
  c.getContext('2d').setTransform(2,0,0,2,0,0);
  return {w:r.width, h:H}; }
let cur = 0;
function setRun(k){ cur = +k;
  document.getElementById('runinfo').textContent = DATA.runs[cur].info;
  draw(); }
function selected(){ const s=[];
  document.querySelectorAll('input[data-n]').forEach(b=>{ if(b.checked) s.push(+b.dataset.n); });
  return s; }
function draw(){
  const RUN = DATA.runs[cur];
  const sel = selected();
  let g = fitCanvas(cv); const W=g.w, H=g.h;
  const L=46, R=8, T=8, B=22, pw=W-L-R, ph=H-T-B;
  const t2x = t => L + pw*t/DATA.tmax;
  const v2y = v => T + ph*(40-v)/140;
  cx.clearRect(0,0,W,H);
  cx.strokeStyle='#3A3A3A'; cx.fillStyle='#9A9A9A'; cx.font='11px system-ui';
  for(let v=-80; v<=40; v+=40){ cx.beginPath(); cx.moveTo(L,v2y(v)); cx.lineTo(W-R,v2y(v)); cx.stroke();
    cx.fillText(v+'', 8, v2y(v)+4); }
  for(let t=0; t<=DATA.tmax; t+=500){ cx.fillText(t+'', t2x(t)-8, H-6); }
  cx.strokeStyle='#C586C0'; cx.setLineDash([5,4]); cx.beginPath();
  cx.moveTo(t2x(DATA.pulseT), T); cx.lineTo(t2x(DATA.pulseT), T+ph); cx.stroke();
  cx.setLineDash([]);
  sel.forEach(i=>{ const tr=RUN.traces[i];
    cx.strokeStyle=DATA.neurons[i].color; cx.lineWidth=1.1; cx.beginPath();
    for(let k=0;k<tr.length;k++){ const x=t2x(k), y=v2y(tr[k]);
      if(k===0) cx.moveTo(x,y); else cx.lineTo(x,y); }
    cx.stroke(); });
  cx.lineWidth=1;
  let r = fitCanvas(rv); const RW=r.w, RH=r.h;
  const rowH = (RH-26)/DATA.neurons.length;
  rx.clearRect(0,0,RW,RH);
  rx.fillStyle='#9A9A9A'; rx.font='11px system-ui';
  for(let t=0; t<=DATA.tmax; t+=500) rx.fillText(t+'', L + (RW-L-R)*t/DATA.tmax - 8, RH-6);
  rx.strokeStyle='#C586C0'; rx.setLineDash([5,4]); rx.beginPath();
  const px = L + (RW-L-R)*DATA.pulseT/DATA.tmax;
  rx.moveTo(px, 4); rx.lineTo(px, RH-22); rx.stroke(); rx.setLineDash([]);
  sel.forEach(i=>{ const y = 6 + i*rowH;
    rx.strokeStyle=DATA.neurons[i].color; rx.beginPath();
    RUN.spikes[i].forEach(t=>{ const x=L+(RW-L-R)*t/DATA.tmax;
      rx.moveTo(x, y); rx.lineTo(x, y+rowH-3); });
    rx.stroke();
    rx.fillStyle=DATA.neurons[i].color;
    rx.fillText(DATA.neurons[i].name, 2, y+rowH-4); });
}
document.querySelectorAll('input[data-n]').forEach(b=> b.addEventListener('change', draw));
function setSel(list){ document.querySelectorAll('input[data-n]').forEach(b=>{
  b.checked = list.includes(+b.dataset.n); }); draw(); }
function setClass(cls, on){ document.querySelectorAll('input[data-n]').forEach(b=>{
  if(DATA.neurons[+b.dataset.n].cls===cls) b.checked=on; }); draw(); }
window.addEventListener('resize', draw);
draw();
</script>
</body></html>
"""


def build_dashboard(path, labelled, tx, headline, pair_basis, pair_rows,
                    grid, rep_runs, top5_pairs):
    groups = {}
    for i, name in enumerate(labelled):
        groups.setdefault(tx[name], []).append(i)
    controls = []
    for cls, members in groups.items():
        controls.append(f'<div class="grp"><b>{CLASS_LABEL.get(cls, cls)}</b> '
                        f'<button onclick="setClass(\'{cls}\',true)">all</button>'
                        f'<button onclick="setClass(\'{cls}\',false)">none</button>')
        for i in members:
            controls.append(
                f'<label><input type="checkbox" data-n="{i}" checked> '
                f'<span style="color:{PALETTE[i % len(PALETTE)]}">■</span> '
                f'{labelled[i]}</label>')
        controls.append('</div>')
    chips = []
    li = {n: i for i, n in enumerate(labelled)}
    for r in top5_pairs:
        a, b = li[r["a"]], li[r["b"]]
        chips.append(f'<button class="chip" onclick="setSel([{a},{b}])">'
                     f'S#{r["S_rank"]} {r["pair"]}</button>')
    chips.append('<button onclick="setSel(DATA.neurons.map((_,i)=>i))">all neurons</button>')
    chips.append('<button onclick="setSel([])">none</button>')

    # Regime map as an HTML table: gain rows (high at top), drive columns.
    g_rows = sorted({g for (g, d) in grid}, reverse=True)
    d_cols = sorted({d for (g, d) in grid})
    rt = ['<table><tr><th>gain \\ drive</th>' +
          "".join(f"<th>{d:g}</th>" for d in d_cols) + "</tr>"]
    for g in g_rows:
        rt.append(f"<tr><th>{g:g}</th>")
        for d in d_cols:
            r = grid[(g, d)]
            rt.append(f'<td class="regime" style="background:{REGIME_COLORS[r["regime"]]};'
                      f'color:{REGIME_TEXT[r["regime"]]}">{r["regime"]}<br>'
                      f'ρ = {fmt(r["rho_S_real"])}</td>')
        rt.append("</tr>")
    rt.append("</table>")

    qtab = ['<table><tr><th>pair</th><th>S_post</th><th>S rank</th><th>G</th>'
            '<th>E_post</th><th>standout fraction</th>'
            '<th>mean coherence rank</th><th>mean coherence</th></tr>']
    for r in pair_rows:
        qtab.append(f'<tr><td>{r["pair"]}</td><td>{r["S_post"]:.3f}</td>'
                    f'<td>{r["S_rank"]}</td><td>{r["G"]:.3f}</td>'
                    f'<td>{r["E_post"]:.3f}</td>'
                    f'<td>{fmt(r["standout_fraction"], 2)}</td>'
                    f'<td>{fmt(r["mean_coh_rank"], 1)}</td>'
                    f'<td>{fmt(r["mean_coherence"], 3)}</td></tr>')
    qtab.append('</table>')

    params = (
        "Model: Izhikevich simple model, regular-spiking parameters for every "
        "neuron (a=0.02, b=0.2, c=−65, d=8) — integrators by design, so any "
        "resonance is loop-born. dt = 0.5 ms, two-half-step voltage update. "
        "Coupling: sign(transmitter of source) × |w| × gain γ; ACh +1, "
        "Glu −1 (GluCl convention), GABA −1; dopamine/serotonin/octopamine "
        "neurons are simulated and receive fast input but send NO fast "
        "coupling (modulatory, parameter-side only). Synapses: exponential "
        f"current, tau_syn = {TAU_SYN:g} ms. INPUT SELECTION (editable list "
        "at the top of the script): tonic constant current to "
        f"{', '.join(INPUT_NEURONS)} — Saul's PFR→hDelta assumption, the "
        "hDelta population driven as one. The drive strength is NOT "
        "calibrated or chosen silently: it is an axis of the sweep. Sweep: "
        f"gain γ ∈ {{{', '.join(f'{g:g}' for g in g_rows)}}} × drive ∈ "
        f"{{{', '.join(f'{d:g}' for d in d_cols)}}} = "
        f"{len(grid)} points, real W and shuffled-W control "
        "(off-diagonal coupling values permuted, seed 7) at every point. "
        "Protocol per run: 3000 ms; 500 ms transient discarded; steady "
        "window 500–2000 ms for spectra and coherence; at 2000 ms one extra "
        "pulse (+15 units, 10 ms) to FB5U; response read to 3000 ms. "
        "REGIME DEFINITIONS (from the real-W run at each point): silent = "
        "mean steady-window rate across the subgraph &lt; 1 Hz; locked = "
        "mean peak pair coherence ≥ 0.98; otherwise partial. Coherence "
        "spread = IQR of the 22 pair coherences. W rebuilt from the "
        "62-neuron hDelta run's parsed_graph.json with the Phase 02 rule "
        "and verified against the resonator-pairs file. COVERAGE CAVEAT: "
        "the transmitter table labels only 12 of the 62 neurons, so this "
        "is the 12-neuron labelled subgraph (22 reciprocal pairs); the "
        "other 50 neurons are held out, not defaulted. S and P are "
        "readouts compared afterwards — they never enter the dynamics.")

    run_options = []
    runs_data = []
    for k, rep in enumerate(rep_runs):
        run_options.append(f'<option value="{k}">{rep["label"]}</option>')
        down = rep["v_trace"][:, ::2]  # 0.5 ms -> 1 point per ms
        runs_data.append({
            "label": rep["label"], "info": rep["info"],
            "traces": [[round(float(x), 1) for x in down[i]]
                       for i in range(len(labelled))],
            "spikes": [[round(float(t), 1) for t in s]
                       for s in rep["spikes"]],
        })
    data = {
        "tmax": 3000,
        "pulseT": PULSE_T,
        "neurons": [{"name": n, "cls": tx[n],
                     "color": PALETTE[i % len(PALETTE)]}
                    for i, n in enumerate(labelled)],
        "runs": runs_data,
    }
    html = (DASH_TEMPLATE
            .replace("%%HEADER%%", headline)
            .replace("%%PARAMS%%", params)
            .replace("%%REGIME_TABLE%%", "\n".join(rt))
            .replace("%%CONTROLS%%", "\n".join(controls))
            .replace("%%CHIPS%%", "\n".join(chips))
            .replace("%%RUN_OPTIONS%%", "\n".join(run_options))
            .replace("%%RUN_INFO%%", rep_runs[0]["info"] if rep_runs else "")
            .replace("%%PAIR_BASIS%%", pair_basis)
            .replace("%%PAIR_TABLE%%", "\n".join(qtab))
            .replace("%%DATA%%", json.dumps(data)))
    with open(path, "w") as f:
        f.write(html)
    return len(html.encode("utf-8"))


# --------------------------------------------------------------------- main
def main():
    single = "--single" in sys.argv
    gains = [DEFAULT_GAIN] if single else GAINS
    drives = [DEFAULT_DRIVE] if single else DRIVES
    os.makedirs(OUTDIR, exist_ok=True)
    neurons, idx, W, rp, max_err = load_w()
    print(f"W rebuilt from parsed_graph.json: {len(neurons)} neurons, "
          f"max |w| error vs resonator file = {max_err:.3e}")
    assert max_err < 1e-12, f"W rebuild disagrees with resonator file: {max_err}"

    labelled, missing, tx, sub_w, C = labelled_subgraph(neurons, idx, W)
    li = {n: i for i, n in enumerate(labelled)}
    print(f"transmitter coverage: {len(labelled)}/62 labelled; "
          f"{len(missing)} held out (no label, no invented sign)")
    print(f"labelled subgraph: {len(labelled)} neurons, "
          f"{int(np.count_nonzero(sub_w))} directed edges")
    for n in labelled:
        print(f"    {n:16s} {tx[n]}")

    driven, absent = [], []
    for n in INPUT_NEURONS:
        (driven.append(li[n]) if n in li else absent.append(n))
    if absent:
        print(f"WARNING: INPUT_NEURONS not in the labelled subgraph "
              f"(no transmitter label — cannot be driven): {absent}")
    print(f"input selection (tonic drive): {[labelled[i] for i in driven]}")

    pulse_idx = li[PULSE_TARGET]

    # Sanity: drive 0 -> driven neurons silent or near-silent.
    spikes0, _ = run_network(C, DEFAULT_GAIN, 0.0, driven, T=SANITY_T)
    n0 = [int(np.sum((s >= T_TRANSIENT) & (s < SANITY_T))) for s in spikes0]
    print(f"sanity (drive 0): spikes per neuron after transient = {n0} "
          f"(total {sum(n0)}; expect 0 or near 0)")

    # Reciprocal pairs inside the subgraph.
    pair_recs = [pr for pr in rp["pairs"]
                 if pr["a"] in tx and pr["b"] in tx]
    pair_recs.sort(key=lambda p: p["S_post_rank"])
    pair_ij = [(li[pr["a"]], li[pr["b"]]) for pr in pair_recs]
    S_vals = [pr["S_post"] for pr in pair_recs]
    G_vals = [pr["G"] for pr in pair_recs]
    print(f"reciprocal pairs in subgraph: {len(pair_recs)}")

    C_shuf = shuffled_coupling(C, seed=7)

    # ---------------------------------------------------------------- sweep
    import time
    t_start = time.time()
    grid = {}
    for gain in gains:
        for drive in drives:
            real = analyse_run(C, gain, drive, driven, pulse_idx,
                               pair_ij, li)
            shuf = analyse_run(C_shuf, gain, drive, driven, pulse_idx,
                               pair_ij, li)
            if np.any(np.isfinite(real["coh"])):
                mean_coh = float(np.nanmean(real["coh"]))
                spread = float(np.nanpercentile(real["coh"], 75) -
                               np.nanpercentile(real["coh"], 25))
            else:
                mean_coh = spread = float("nan")
            regime = classify_regime(real["mean_rate"], mean_coh)
            row = dict(gain=gain, drive=drive, regime=regime,
                       mean_rate=real["mean_rate"], net_f0=real["net_f0"],
                       mean_coh=mean_coh, spread=spread,
                       rho_S_real=spearman(S_vals, real["coh"]),
                       rho_S_shuf=spearman(S_vals, shuf["coh"]),
                       rho_G_real=spearman(G_vals, real["coh"]),
                       coh=real["coh"], coh_shuf=shuf["coh"],
                       rates=real["rates"], pert=real["pert"])
            grid[(gain, drive)] = row
            print(f"  gain {gain:6.1f} drive {drive:5.1f}: {regime:7s} "
                  f"mean rate {real['mean_rate']:6.1f} Hz, "
                  f"f0 {fmt(real['net_f0'], 1)} Hz, mean coh {mean_coh:.3f}, "
                  f"spread {spread:.3f}, rho(S) real "
                  f"{fmt(row['rho_S_real'])} / shuf {fmt(row['rho_S_shuf'])}")
    print(f"sweep: {len(grid)} points in {time.time() - t_start:.0f} s")

    # ------------------------------------------------------- combined stats
    partial_keys = [k for k, r in grid.items() if r["regime"] == "partial"]
    nonsilent_keys = [k for k, r in grid.items() if r["regime"] != "silent"]
    if partial_keys:
        basis_keys = partial_keys
        basis_label = f"the {len(partial_keys)} partial (discriminating) grid points"
        mean_rho_real = float(np.mean([grid[k]["rho_S_real"]
                                       for k in partial_keys]))
        mean_rho_shuf = float(np.mean([grid[k]["rho_S_shuf"]
                                       for k in partial_keys]))
        headline = (f"Headline: across {len(partial_keys)} partial "
                    f"(discriminating) grid points, mean Spearman(S_post, "
                    f"coherence) = {mean_rho_real:.2f} on the real W vs "
                    f"{mean_rho_shuf:.2f} on the shuffled control. "
                    f"({len(nonsilent_keys) - len(partial_keys)} locked and "
                    f"{len(grid) - len(nonsilent_keys)} silent points are "
                    f"excluded from that average — in the locked regime the "
                    f"coherence readout saturates and cannot rank pairs.)")
    else:
        basis_keys = nonsilent_keys
        basis_label = (f"FALLBACK: no partial points in this grid — per-pair "
                       f"statistics computed over the "
                       f"{len(nonsilent_keys)} non-silent points")
        headline = ("Headline: NO partial (discriminating) grid points — "
                    "every non-silent point in the sweep is locked, so the "
                    "coherence readout saturates across the whole grid and "
                    "no honest combined Spearman is reported. Per-pair "
                    "statistics below use the labelled fallback (all "
                    "non-silent points).")
        mean_rho_real = mean_rho_shuf = float("nan")
    print(headline)

    pair_rows = []
    for pi, pr in enumerate(pair_recs):
        ranks, cohs = [], []
        standout = 0
        for k in basis_keys:
            rk = rankdata(-grid[k]["coh"])
            ranks.append(rk[pi])
            cohs.append(grid[k]["coh"][pi])
            if rk[pi] <= 5:
                standout += 1
        pair_rows.append(dict(
            pair=pr["pair"], a=pr["a"], b=pr["b"], S_post=pr["S_post"],
            G=pr["G"], E_post=pr["E_post"], S_rank=pr["S_post_rank"],
            standout_fraction=(standout / len(basis_keys)
                               if basis_keys else float("nan")),
            mean_coh_rank=float(np.mean(ranks)) if ranks else float("nan"),
            mean_coherence=float(np.mean(cohs)) if cohs else float("nan")))
    by_standout = sorted(pair_rows, key=lambda r: -r["standout_fraction"])
    print(f"per-pair basis: {basis_label}")
    print("top-5 pairs by standout fraction: " +
          ", ".join(f"{r['pair']} ({r['standout_fraction']:.2f}, "
                    f"S rank {r['S_rank']})" for r in by_standout[:5]))
    print("top-5 pairs by S:               " +
          ", ".join(f"{r['pair']} (standout {r['standout_fraction']:.2f})"
                    for r in pair_rows[:5]))

    # ------------------------------------------------- representative runs
    rep_labels = {}

    def tag(key, label):
        if key in grid:
            rep_labels.setdefault(key, []).append(label)

    tag((DEFAULT_GAIN, DEFAULT_DRIVE), "v2 operating point")
    if partial_keys:
        disc = max(partial_keys, key=lambda k: grid[k]["spread"])
        tag(disc, "most discriminating partial point (largest coherence spread)")
    locked_keys = [k for k, r in grid.items() if r["regime"] == "locked"]
    if locked_keys:
        tag(sorted(locked_keys)[-1], "locked point")
    silent_keys = [k for k, r in grid.items() if r["regime"] == "silent"]
    if silent_keys:
        tag(min(silent_keys, key=lambda k: grid[k]["mean_rate"]),
            "silent point")
    rep_runs = []
    for key in [(DEFAULT_GAIN, DEFAULT_DRIVE)] + [k for k in rep_labels
                                                  if k != (DEFAULT_GAIN,
                                                           DEFAULT_DRIVE)]:
        if key not in rep_labels:
            continue
        g, d = key
        r = grid[key]
        full = analyse_run(C, g, d, driven, pulse_idx, pair_ij, li,
                           want_trace=True)
        info = (f"gain γ = {g:g}, drive = {d:g} — regime {r['regime']}; "
                f"mean rate {r['mean_rate']:.1f} Hz; network f0 "
                f"{fmt(r['net_f0'], 1)} Hz; mean coherence "
                f"{fmt(r['mean_coh'], 3)} (spread {fmt(r['spread'], 3)}); "
                f"Spearman(S, coherence) = {fmt(r['rho_S_real'])} "
                f"(shuffled {fmt(r['rho_S_shuf'])}).")
        rep_runs.append(dict(label=" · ".join(rep_labels[key]) +
                             f" — gain {g:g}, drive {d:g} ({r['regime']})",
                             info=info, spikes=full["spikes"],
                             v_trace=full["v_trace"]))
        print(f"representative run: {rep_runs[-1]['label']}")

    # Perturbation summary at the v2 operating point (printed, not hidden).
    if (DEFAULT_GAIN, DEFAULT_DRIVE) in grid:
        pert = grid[(DEFAULT_GAIN, DEFAULT_DRIVE)]["pert"]
        dec = "; ".join(
            f"{t}: decay {('%.0f ms' % v[0]) if v[0] is not None else 'not fittable'}"
            f" (peak {v[1]:.1f} mV)" for t, v in pert["decay"].items())
        print(f"perturbation at the v2 operating point: max |excess| "
              f"{pert['max_abs_excess']:.1f} spikes, FB5U excess "
              f"{pert['fb5u_excess']:+.1f}; envelope decay — {dec}")

    # ---------------------------------------------------------------- outputs
    sweep_path = os.path.join(OUTDIR, "phase5-sim-v3-sweep.csv")
    with open(sweep_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gain", "drive", "regime", "mean_rate_hz",
                    "network_f0_hz", "mean_coherence", "coherence_spread_iqr",
                    "spearman_S_real", "spearman_S_shuffled",
                    "spearman_G_real"])
        for gain in gains:
            for drive in drives:
                r = grid[(gain, drive)]
                w.writerow([f"{gain:g}", f"{drive:g}", r["regime"],
                            f"{r['mean_rate']:.2f}", fmt(r["net_f0"], 2),
                            fmt(r["mean_coh"], 4), fmt(r["spread"], 4),
                            fmt(r["rho_S_real"]), fmt(r["rho_S_shuf"]),
                            fmt(r["rho_G_real"])])
    print(f"wrote {sweep_path} ({len(grid)} rows)")

    pairs_path = os.path.join(OUTDIR, "phase5-sim-v3-pairs.csv")
    with open(pairs_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "a", "b", "S_post", "G", "E_post", "S_rank",
                    "standout_fraction", "mean_coh_rank", "mean_coherence",
                    "basis"])
        for r in pair_rows:
            w.writerow([r["pair"], r["a"], r["b"], f"{r['S_post']:.4f}",
                        f"{r['G']:.4f}", f"{r['E_post']:.4f}", r["S_rank"],
                        fmt(r["standout_fraction"], 3),
                        fmt(r["mean_coh_rank"], 2),
                        fmt(r["mean_coherence"], 4),
                        "partial" if partial_keys else "fallback-nonsilent"])
    print(f"wrote {pairs_path} ({len(pair_rows)} rows)")

    if not single:
        png_path = os.path.join(OUTDIR, "phase5-sim-v3-regime-map.png")
        make_regime_map(grid, png_path)
        print(f"wrote {png_path}")

    html_path = os.path.join(OUTDIR, "phase5-sim-v3-dashboard.html")
    nbytes = build_dashboard(html_path, labelled, tx, headline,
                             f"Per-pair combined statistics are computed over "
                             f"{basis_label}. Standout fraction = fraction "
                             f"of those points where the pair ranks in the "
                             f"top 5 by coherence.",
                             pair_rows, grid, rep_runs, pair_rows[:5])
    print(f"wrote {html_path} ({nbytes} bytes)")
    print(f"total elapsed: {time.time() - t_start:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
