#!/usr/bin/env python3
"""Phase 5 simulator v2 — Izhikevich network on a driven steady state.

Built 2026-12-07, from Saul's Dec 7 protocol correction (see the v2
addendum in phase5-first-step-decision-sheet.md). What changed from v1
(make_phase5_sim_core.py — read its docstring for the v1 results):

  * The headline protocol is no longer single-neuron kicks into a
    quiescent network (v1's ringing readout was ~0 everywhere — a pulse
    into a resting RS network cannot ring; that was a protocol limit,
    not a finding about S).
  * ONE declared input assumption replaces the kicks: tonic drive to
    ALL hDelta neurons in the subgraph. Saul's reason, from his work
    with Bruno: the hDelta neurons (A, I and H) resonate with FB5/FB4,
    but the true input arrives via PFR -> hDelta — PFR is a major
    integration point, input feeds back into hDelta via PFR once
    movement occurs, and hDelta outputs via PFL. So the hDelta
    population is the input layer of the real circuit, and v2 drives
    it as one population and reads the ongoing activity.
  * Readouts are ongoing-activity measures on the driven steady state:
    per-neuron spectra (f0), per-pair voltage coherence, and a single
    perturbation (a brief pulse to FB5U at t = 2000 ms) whose decay is
    timed on top of the steady state. The parameter sweep then runs
    against this fixed input (later step, not in v2).
  * Saul's wording rule: these are simulation RUNS of one network.
    The word "layer" is not used for them (CNN connotation).

What did NOT change from v1: same 12-neuron labelled subgraph (the
transmitter table labels only 12 of the 62 neurons; the other 50 are
held out, not defaulted), same W rebuild from parsed_graph.json with
the Phase 02 rule, verified against resonator-pairs.87ef7c02.post.json,
same signed fast coupling sign(transmitter) x |w| x gain (ACh +1,
Glu -1 by the GluCl convention, GABA -1; dopamine/serotonin/octopamine
modulatory — simulated and driveable, but no fast outgoing coupling),
same RS parameters (0.02/0.2/-65/8) for every simulated neuron —
deliberately integrators, so any resonance is loop-born. S and P never
enter the dynamics; W enters only as |w|.

Protocol (v2, frozen for this run):
  * gain 30 (v1's informative value), tau_syn 5 ms, dt 0.5 ms.
  * Drive: constant current to all six hDeltaH (ACh) neurons, chosen
    by a calibration grid (smallest drive with driven-hDelta mean rate
    10-40 Hz, FB5-Glu mean rate > 1 Hz, no neuron above 80 Hz).
  * T = 3000 ms. First 500 ms discarded as transient. Steady window
    500-2000 ms for spectra/coherence. At t = 2000 ms a single extra
    pulse (+15 current units, 10 ms) goes to FB5U on top of the steady
    state; response recorded to 3000 ms.
  * Shuffled-W control: same shuffle as v1 (off-diagonal coupling
    values permuted, seed 7), same gain, same calibrated drive.

Integration note: dt is 0.5 ms here (v1 used 0.25), so the voltage
update uses the two-half-step scheme from Izhikevich's reference code
rather than v1's plain Euler step. Everything else mirrors v1.

Outputs (into output/ beside this script):
  * phase5-sim-v2-pairs.csv — 22 reciprocal pairs: S_post, G, E_post,
    S rank, peak coherence (real + shuffled), coherence-peak frequency,
    pair-score rank.
  * phase5-sim-v2-s-vs-coherence.png — S vs peak coherence, real and
    shuffled panels, Spearman in the titles, top-5 S pairs labelled.
  * phase5-sim-v2-dashboard.html — standalone readout dashboard
    (parameters header, all-neuron trace chart with class checkboxes,
    spike raster, per-neuron and pair tables).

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

# --------------------------------------------------------------------- frozen knobs
ALPHA = 1.0          # Phase 02 unification, as published
EPS = 0.1            # Phase 02 unification, as published
GAIN = 30.0          # global coupling gain on |w| (v1's informative value)
TAU_SYN = 5.0        # ms, synaptic-current decay
DT = 0.5             # ms integration step (half-step v update, see docstring)
RS = dict(a=0.02, b=0.2, c=-65.0, d=8.0)   # regular spiking, every neuron
SIGN = {"acetylcholine": +1.0, "glutamate": -1.0, "gaba": -1.0}
# dopamine / serotonin / octopamine: no fast sign (modulatory, as v1)

T_TOTAL = 3000.0     # ms
T_TRANSIENT = 500.0  # ms discarded
STEADY = (500.0, 2000.0)   # ms, spectra/coherence window
PULSE_T = 2000.0     # ms
PULSE_MS = 10.0      # ms
PULSE_I = 15.0       # extra current units, on top of the steady state
PULSE_TARGET = "FB5U"
PERT_WINDOW = (2000.0, 2300.0)  # ms, post-pulse spike-count window
BAND = (2.0, 80.0)   # Hz, spectral/coherence band
DRIVE_GRID = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0,
              24.0, 28.0, 32.0, 36.0, 40.0]
CAL_T = 2000.0       # ms per calibration run


# --------------------------------------------------------------------- data
def load_w():
    """Rebuild W from parsed pairs; verify against the resonator-pairs file.

    Same code as v1, except the max error is returned for reporting.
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

    Same as v1: C[to, from] = sign(tx[from]) * |w|; modulatory -> 0.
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
    """v1's control: same coupling values, wiring randomised (fixed seed)."""
    rng = np.random.default_rng(seed)
    mask = ~np.eye(C.shape[0], dtype=bool)
    out = np.zeros_like(C)
    out[mask] = rng.permutation(C[mask])
    return out


# --------------------------------------------------------------------- simulator
def run_network(C, gain, drive, driven_idx, T=T_TOTAL, pulse_idx=None):
    """One Izhikevich run of the labelled subgraph.

    drive: constant current applied to driven_idx for the whole run.
    pulse: at PULSE_T, PULSE_I extra current for PULSE_MS on pulse_idx.
    Returns (spike times per neuron [ms], v trace [n, steps]).
    Synaptic current: exponential kernel, tau_syn, incremented by C on
    spikes, gain applied at use — the v1 convention.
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


def calibrate(C, driven_idx, fb5_idx):
    """Smallest grid drive meeting the three rate criteria, else closest.

    Criteria (rates over the steady window of a CAL_T run):
      (a) driven-hDelta mean rate in [10, 40] Hz
      (b) FB5 (Glu) mean rate > 1 Hz
      (c) no neuron above 80 Hz
    Returns (drive, rates_per_neuron, satisfied_all, report_rows).
    """
    report = []
    best = None
    for drive in DRIVE_GRID:
        spikes, _ = run_network(C, GAIN, drive, driven_idx, T=CAL_T)
        rates = np.array([window_rate(s, T_TRANSIENT, CAL_T) for s in spikes])
        d_mean = float(np.mean(rates[driven_idx]))
        f_mean = float(np.mean(rates[fb5_idx])) if fb5_idx else 0.0
        mx = float(np.max(rates))
        pen = 0.0
        if not (10.0 <= d_mean <= 40.0):
            pen += min(abs(d_mean - 10.0), abs(d_mean - 40.0)) / 10.0
        if not (f_mean > 1.0):
            pen += (1.0 - f_mean)
        if not (mx <= 80.0):
            pen += (mx - 80.0) / 80.0
        report.append((drive, d_mean, f_mean, mx, pen))
        if pen == 0.0:
            return drive, rates, True, report
        if best is None or pen < best[0]:
            best = (pen, drive, rates)
    return best[1], best[2], False, report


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
    if not np.any(band):
        return float("nan"), float("nan")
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

    Response = v - (mean v over 1900-2000 ms); envelope = 10 ms moving
    average of |response| over PERT_WINDOW. Returns (decay_ms or None,
    peak_mV). decay None means the envelope never fell to 1/e of its
    peak inside the window, or the response was too small to read.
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


# --------------------------------------------------------------------- chart
BG = "#1E1E1E"; INK = "#D4D4D4"; MUT = "#9A9A9A"; GRID = "#3A3A3A"
BLUE = "#569CD6"; TEAL = "#4EC9B0"; PUR = "#C586C0"; YEL = "#DCDCAA"
ORANGE = "#E8A33D"; GREY = "#8A97A5"


def make_chart(rows, rho_s, rho_s_shuf, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = [r["S_post"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.6), dpi=150,
                             sharex=True, sharey=True)
    fig.patch.set_facecolor(BG)
    offsets = {1: (-5, -30, "right"), 2: (-5, 10, "right"),
               3: (-5, -15, "right"), 4: (-5, 25, "right"),
               5: (-5, -45, "right")}
    for ax, key, rho, title, col in (
            (axes[0], "coh_real", rho_s, "real W", TEAL),
            (axes[1], "coh_shuffled", rho_s_shuf, "shuffled-W control", GREY)):
        ax.set_facecolor(BG)
        ax.scatter(xs, [r[key] for r in rows], c=col, s=58, zorder=4)
        for r in rows:
            if r["S_rank"] <= 5:
                dx, dy, ha = offsets[r["S_rank"]]
                ax.annotate(f"#{r['S_rank']} {r['pair']}",
                            (r["S_post"], r[key]), color=YEL, fontsize=8.5,
                            xytext=(dx, dy), textcoords="offset points",
                            ha=ha)
        ax.set_title(f"{title} — Spearman(S, coherence) = {rho:.2f}",
                     color=INK, fontsize=13)
        ax.set_xlabel("S_post (probing measure — prediction, not an input)",
                      color=INK)
        ax.tick_params(colors=MUT)
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.grid(True, color=GRID, lw=0.5, alpha=0.6)
        ax.set_ylim(-0.04, 1.04)
    axes[0].set_ylabel("peak voltage coherence, 2–80 Hz (pair score)",
                       color=INK)
    fig.suptitle("Phase 5 sim v2 — does S predict pair coherence on the "
                 "driven steady state? (gain 30, hDelta drive)",
                 color=INK, fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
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
<title>Phase 5 sim v2 — readout dashboard</title>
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
 canvas{display:block;width:100%}
 .note{color:#9A9A9A;font-size:12px;line-height:1.5}
</style></head><body>
<h1>Phase 5 simulator v2 — driven steady state (PFR&rarr;hDelta input)</h1>
<p class="sub">%%HEADER%%</p>
<div class="panel"><h2 style="margin-top:2px">Parameters &amp; assumptions</h2>
<p class="note">%%PARAMS%%</p></div>
<div class="cols">
 <div class="panel side"><h2 style="margin-top:2px">Neurons on the chart</h2>
 %%CONTROLS%%
 <p class="note">Quick-select — top-5 S pairs:</p><div>%%CHIPS%%</div>
 </div>
 <div class="panel main">
  <canvas id="chart" height="380"></canvas>
  <canvas id="raster" height="190"></canvas>
  <p class="note">Voltage traces (top) and spike raster (bottom), shared time
  axis 0–3000 ms. Purple line = the perturbation pulse to FB5U at 2000 ms
  (+15 units, 10 ms) on top of the steady state. Traces downsampled to
  1 point/ms.</p>
 </div>
</div>
<div class="cols">
 <div class="panel"><h2 style="margin-top:2px">Per-neuron readout (steady window 500–2000 ms)</h2>
 %%NEURON_TABLE%%</div>
 <div class="panel"><h2 style="margin-top:2px">Perturbation readout (pulse at 2000 ms)</h2>
 %%PERT_TABLE%%</div>
</div>
<div class="panel"><h2 style="margin-top:2px">Reciprocal pairs — S vs coherence</h2>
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
function selected(){ const s=[];
  document.querySelectorAll('input[data-n]').forEach(b=>{ if(b.checked) s.push(+b.dataset.n); });
  return s; }
function draw(){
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
  sel.forEach(i=>{ const tr=DATA.traces[i];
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
    DATA.spikes[i].forEach(t=>{ const x=L+(RW-L-R)*t/DATA.tmax;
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


def build_dashboard(path, labelled, tx, drive, drive_ok, rates, f0s,
                    rows, rho, pert_rows, spikes, v_trace, top5_pairs):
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

    ntab = ['<table><tr><th>neuron</th><th>class</th><th>mean rate (Hz)</th>'
            '<th>f0 (Hz)</th></tr>']
    for i, name in enumerate(labelled):
        ntab.append(f'<tr><td>{name}</td><td>{tx[name]}</td>'
                    f'<td>{rates[i]:.1f}</td><td>{f0s[i]:.1f}</td></tr>')
    ntab.append('</table>')

    ptab = ['<table><tr><th>neuron</th><th>spikes 2000–2300 ms</th>'
            '<th>expected from steady rate</th><th>excess</th></tr>']
    for name, cnt, exp in pert_rows:
        ptab.append(f'<tr><td>{name}</td><td>{cnt}</td><td>{exp:.1f}</td>'
                    f'<td>{cnt - exp:+.1f}</td></tr>')
    ptab.append('</table>')

    qtab = ['<table><tr><th>pair</th><th>S_post</th><th>S rank</th><th>G</th>'
            '<th>E_post</th><th>coherence</th><th>at (Hz)</th>'
            '<th>coherence (shuffled)</th><th>score rank</th></tr>']
    for r in rows:
        qtab.append(f'<tr><td>{r["pair"]}</td><td>{r["S_post"]:.3f}</td>'
                    f'<td>{r["S_rank"]}</td><td>{r["G"]:.3f}</td>'
                    f'<td>{r["E_post"]:.3f}</td><td>{r["coh_real"]:.3f}</td>'
                    f'<td>{r["coh_freq_real"]:.1f}</td>'
                    f'<td>{r["coh_shuffled"]:.3f}</td>'
                    f'<td>{r["score_rank"]}</td></tr>')
    qtab.append('</table>')

    driven = [n for n in labelled if tx[n] == "acetylcholine"]
    header = (f"Headline: Spearman(S_post, pair coherence) = {rho['S_real']:.2f} "
              f"on the real W vs {rho['S_shuf']:.2f} on the shuffled control; "
              f"Spearman(G, coherence) = {rho['G_real']:.2f}. "
              f"Network f0 (median of per-neuron dominant peaks) = "
              f"{rho['net_f0']:.1f} Hz. Calibration "
              f"{'met' if drive_ok else 'did NOT fully meet'} the three rate "
              f"criteria at drive {drive:g} (see per-neuron table).")
    params = (
        "Model: Izhikevich simple model, regular-spiking parameters for every "
        "neuron (a=0.02, b=0.2, c=−65, d=8) — integrators by design, so any "
        "resonance is loop-born. dt = 0.5 ms, two-half-step voltage update. "
        f"Coupling: sign(transmitter of source) × |w| × gain {GAIN:g}; "
        "ACh +1, Glu −1 (GluCl convention), GABA −1; dopamine/serotonin/"
        "octopamine neurons are simulated and receive fast input but send NO "
        "fast coupling (modulatory, parameter-side only). Synapses: "
        f"exponential current, tau_syn = {TAU_SYN:g} ms. Input assumption "
        "(Saul, from the PFR→hDelta circuit): tonic constant current to ALL "
        f"hDelta neurons in the subgraph ({', '.join(driven)}) — one declared "
        f"input, drive = {drive:g} current units, chosen by calibration "
        "(smallest drive with driven-hDelta mean rate 10–40 Hz, FB5-Glu mean "
        "rate &gt; 1 Hz, no neuron above 80 Hz). Protocol: 3000 ms run; "
        "500 ms transient discarded; steady window 500–2000 ms for spectra "
        "and coherence; at 2000 ms one extra pulse (+15 units, 10 ms) to "
        "FB5U; response read to 3000 ms. W rebuilt from the 62-neuron "
        "hDelta run's parsed_graph.json with the Phase 02 rule and verified "
        "against the resonator-pairs file. COVERAGE CAVEAT: the transmitter "
        "table labels only 12 of the 62 neurons, so this is the 12-neuron "
        "labelled subgraph (22 reciprocal pairs); the other 50 neurons are "
        "held out, not defaulted. S and P are readouts compared afterwards — "
        "they never enter the dynamics.")

    down = v_trace[:, ::2]  # 0.5 ms -> 1 point per ms
    data = {
        "tmax": 3000,
        "pulseT": PULSE_T,
        "neurons": [{"name": n, "cls": tx[n],
                     "color": PALETTE[i % len(PALETTE)]}
                    for i, n in enumerate(labelled)],
        "traces": [[round(float(x), 1) for x in down[i]]
                   for i in range(len(labelled))],
        "spikes": [[round(float(t), 1) for t in s] for s in spikes],
    }
    html = (DASH_TEMPLATE
            .replace("%%HEADER%%", header)
            .replace("%%PARAMS%%", params)
            .replace("%%CONTROLS%%", "\n".join(controls))
            .replace("%%CHIPS%%", "\n".join(chips))
            .replace("%%NEURON_TABLE%%", "\n".join(ntab))
            .replace("%%PERT_TABLE%%", "\n".join(ptab))
            .replace("%%PAIR_TABLE%%", "\n".join(qtab))
            .replace("%%DATA%%", json.dumps(data)))
    with open(path, "w") as f:
        f.write(html)
    return len(html.encode("utf-8"))


# --------------------------------------------------------------------- main
def main():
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

    driven = [li[n] for n in labelled if tx[n] == "acetylcholine"]
    assert all(labelled[i].startswith("hDelta") for i in driven)
    fb5 = [li[n] for n in labelled
           if n.startswith("FB5") and tx[n] == "glutamate"]
    print(f"input population (tonic drive): "
          f"{[labelled[i] for i in driven]}")
    print(f"FB5 (Glu) readout set for calibration: "
          f"{[labelled[i] for i in fb5]}")

    # Sanity: drive 0 -> driven neurons silent or near-silent.
    spikes0, _ = run_network(C, GAIN, 0.0, driven, T=CAL_T)
    n0 = [int(np.sum((s >= T_TRANSIENT) & (s < CAL_T))) for s in spikes0]
    print(f"sanity (drive 0): spikes per neuron after transient = {n0} "
          f"(total {sum(n0)}; expect 0 or near 0)")

    # Calibration.
    drive, cal_rates, drive_ok, report = calibrate(C, driven, fb5)
    for d, dm, fm, mx, pen in report:
        print(f"    cal drive {d:5.1f}: hDelta mean {dm:5.1f} Hz, "
              f"FB5-Glu mean {fm:5.1f} Hz, max {mx:5.1f} Hz, penalty {pen:.2f}")
    print(f"calibration: drive = {drive:g} "
          f"({'all three criteria met' if drive_ok else 'NO grid point met all three — closest chosen, rates reported as-is'})")

    # Main runs: real W and shuffled control, same drive, same pulse.
    pulse_idx = li[PULSE_TARGET]
    spikes, v_trace = run_network(C, GAIN, drive, driven, pulse_idx=pulse_idx)
    C_shuf = shuffled_coupling(C, seed=7)
    spikes_s, v_shuf = run_network(C_shuf, GAIN, drive, driven,
                                   pulse_idx=pulse_idx)

    s0, s1 = int(STEADY[0] / DT), int(STEADY[1] / DT)
    rates = np.array([window_rate(s, *STEADY) for s in spikes])
    f0s, pows = [], []
    for i in range(len(labelled)):
        f0, pw = dominant_peak(v_trace[i, s0:s1])
        f0s.append(f0)
        pows.append(pw)
    net_f0 = float(np.median(f0s))
    print(f"steady state (real W): rates "
          f"{ {labelled[i]: round(float(rates[i]), 1) for i in range(len(labelled))} }")
    print(f"per-neuron f0 (Hz): "
          f"{ {labelled[i]: round(f0s[i], 1) for i in range(len(labelled))} }")
    print(f"network f0 (median) = {net_f0:.1f} Hz")

    # Reciprocal pairs inside the subgraph.
    pair_recs = [pr for pr in rp["pairs"]
                 if pr["a"] in tx and pr["b"] in tx]
    pair_recs.sort(key=lambda p: p["S_post_rank"])
    print(f"reciprocal pairs in subgraph: {len(pair_recs)}")
    rows = []
    for pr in pair_recs:
        i, j = li[pr["a"]], li[pr["b"]]
        coh, cf = pair_coherence(v_trace, i, j, s0, s1)
        coh_s, _ = pair_coherence(v_shuf, i, j, s0, s1)
        rows.append(dict(pair=pr["pair"], a=pr["a"], b=pr["b"],
                         S_post=pr["S_post"], G=pr["G"],
                         E_post=pr["E_post"], S_rank=pr["S_post_rank"],
                         coh_real=coh, coh_freq_real=cf, coh_shuffled=coh_s))
    coh_ranks = rankdata([-r["coh_real"] for r in rows])
    for r, rk in zip(rows, coh_ranks):
        r["score_rank"] = int(rk)

    rho = dict(
        S_real=spearman([r["S_post"] for r in rows],
                        [r["coh_real"] for r in rows]),
        S_shuf=spearman([r["S_post"] for r in rows],
                        [r["coh_shuffled"] for r in rows]),
        G_real=spearman([r["G"] for r in rows],
                        [r["coh_real"] for r in rows]),
        G_shuf=spearman([r["G"] for r in rows],
                        [r["coh_shuffled"] for r in rows]),
        net_f0=net_f0)
    print(f"Spearman(S_post, coherence): real {rho['S_real']:.2f}, "
          f"shuffled {rho['S_shuf']:.2f}")
    print(f"Spearman(G, coherence):      real {rho['G_real']:.2f}, "
          f"shuffled {rho['G_shuf']:.2f}")
    by_coh = sorted(rows, key=lambda r: -r["coh_real"])[:5]
    print("top-5 pairs by coherence: " +
          ", ".join(f"{r['pair']} ({r['coh_real']:.2f}, S rank {r['S_rank']})"
                    for r in by_coh))
    print("top-5 pairs by S:         " +
          ", ".join(f"{r['pair']} (S {r['S_post']:.3f}, coh {r['coh_real']:.2f})"
                    for r in rows[:5]))

    # Perturbation readout.
    dur = (PERT_WINDOW[1] - PERT_WINDOW[0]) / 1000.0
    pert_rows = []
    for i, name in enumerate(labelled):
        cnt = int(np.sum((spikes[i] >= PERT_WINDOW[0]) &
                         (spikes[i] < PERT_WINDOW[1])))
        pert_rows.append((name, cnt, rates[i] * dur))
    print("perturbation (spikes 2000-2300 ms vs expected from steady rate):")
    for name, cnt, exp in pert_rows:
        print(f"    {name:16s} {cnt:3d} vs {exp:5.1f}  (excess {cnt - exp:+.1f})")
    for target in (PULSE_TARGET, "hDeltaH7"):
        dec, peak = envelope_decay(v_trace[li[target]])
        msg = (f"{dec:.0f} ms" if dec is not None else
               "could not be fit (envelope never fell to 1/e of peak "
               "inside 300 ms, or response < 1 mV)")
        print(f"envelope decay after pulse, {target}: peak |response| "
              f"{peak:.1f} mV, decay time = {msg}")

    # Outputs.
    csv_path = os.path.join(OUTDIR, "phase5-sim-v2-pairs.csv")
    fields = ["pair", "a", "b", "S_post", "G", "E_post", "S_rank",
              "coh_real", "coh_freq_real", "coh_shuffled", "score_rank"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})
    print(f"wrote {csv_path} ({len(rows)} rows)")

    png_path = os.path.join(OUTDIR, "phase5-sim-v2-s-vs-coherence.png")
    make_chart(rows, rho["S_real"], rho["S_shuf"], png_path)
    print(f"wrote {png_path}")

    html_path = os.path.join(OUTDIR, "phase5-sim-v2-dashboard.html")
    nbytes = build_dashboard(html_path, labelled, tx, drive, drive_ok,
                             rates, f0s, rows, rho, pert_rows, spikes,
                             v_trace, rows[:5])
    print(f"wrote {html_path} ({nbytes} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
