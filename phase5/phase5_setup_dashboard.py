#!/usr/bin/env python3
"""Phase 5 simulation SETUP dashboard — run your own variants.

Saul, 2026-12-11: an interactive local web app to run Phase 5
simulation variants himself (PyCharm, machine MM) and iterate
versions with Bruno, interpreting PCI per run against the v8 grid.

HOW TO RUN
    python phase5_setup_dashboard.py
Starts a server on http://127.0.0.1:8765 (auto-increments if the
port is busy), prints the URL and opens your browser.
    python phase5_setup_dashboard.py --no-browser   (do not open)
    python phase5_setup_dashboard.py --port 9000

Dependencies: numpy + Python standard library only. No pip installs.

DATA FILES NEEDED (not embedded in this script):
    parsed_graph.json       (417-neuron prepost3 parsed graph)
    transmitters_417.json   (transmitter label per neuron)
Point the script at the dataset FOLDER and it picks the files itself:
    python phase5_setup_dashboard.py --data-dir <folder>
    (e.g. the hDeltaA_hDeltaH_hDeltaI_prepost3_merged_all pipeline
    output folder; transmitters_417.json is then also searched beside
    this script, since it does not live in the pipeline folder.)
The loaded files' full paths are printed at startup and shown in the
page header, so a wrong-folder mix-up is visible, not silent.
Searched in order: env vars PHASE5_PARSED_GRAPH / PHASE5_TRANSMITTERS,
--data-dir / $PHASE5_DATA_DIR folder,
beside this script, ./data/, ../data/raw_dot/. If a file is missing
the page (and the terminal) names it and lists where it was looked
for. Run outputs are written to output/ beside this script.

SIMULATION CORE: adapted from make_phase5_sim_v8.py (Phase 5 v8,
2026-12-10) — W build, Izhikevich RS network, monoamine tone ->
b modulation, bump input, suffix-automaton LZ76 PCI. Self-contained
on purpose: this file does not import the v8 script.

One run = 3000 ms, dt 0.5 ms. Windows (same as v8 PCI):
baseline 500 -> 2000 ms, perturbation starts 2000 ms,
response 2000 -> 3000 ms. PCI readout is FIXED (ACh neurons only,
k = 2, 4 ms bins) so every run is comparable to the v8 PCI grid.
Every other knob is declared in the UI; defaults = v8 operating
point (gain 20, drive 10, bump, FB5U pulse, delta_b 0, noise 0).
"""
import argparse
import json
import math
import os
import re
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

# ------------------------------------------------------------------ paths
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "output")


DATA_DIR = None  # set from --data-dir / $PHASE5_DATA_DIR in main()


def find_data_file(filename, env_var):
    """Search env var, --data-dir folder, beside script, ./data/,
    ../data/raw_dot/. The folder route is the normal one: give the
    script the dataset folder, it chooses the required files."""
    tried = []
    env = os.environ.get(env_var)
    if env:
        tried.append(env + "  (from $" + env_var + ")")
        if os.path.isfile(env):
            return env, tried
    folders = []
    if DATA_DIR:
        folders.append(DATA_DIR)
    folders += [HERE, os.path.join(HERE, "data"),
                os.path.join(HERE, "..", "data", "raw_dot")]
    for cand in (os.path.join(d, filename) for d in folders):
        cand = os.path.normpath(cand)
        tried.append(cand)
        if os.path.isfile(cand):
            return cand, tried
    return None, tried


# ------------------------------------------------- two-patch bump positions
# APPROXIMATE / DECLARED (Saul's morphology screenshots, 2026-12-08):
# each hDeltaH neuron has two arbor patches in the layer; the patch
# pair marches along the layer as the column rises, antipodal
# Ck <-> Ck+4. Positions are in column units (C1 = 1 ... C8 = 8).
# Edit freely — these are declared approximations, not measurements.
PATCH_POSITIONS = {
    1: (1.0, 5.5),
    2: (2.0, 6.5),
    3: (3.0, 7.5),
    4: (4.0, 8.5),
    5: (0.5, 5.0),
    6: (1.5, 6.0),
    7: (2.5, 7.0),
    8: (3.5, 8.0),
}

# ------------------------------------------------------------ frozen knobs
ALPHA = 1.0          # Phase 02 unification, as published
EPS = 0.1            # Phase 02 unification, as published
TAU_SYN = 5.0        # ms, synaptic-current decay
DT = 0.5             # ms integration step (two half-steps for v)
RS = dict(a=0.02, b=0.2, c=-65.0, d=8.0)   # regular spiking, all neurons
B0 = RS["b"]         # b_j = B0 + delta_b * m_j
SIGN = {"acetylcholine": +1.0, "glutamate": -1.0, "gaba": -1.0}
MONO = {"dopamine", "serotonin", "octopamine"}  # modulate b, no fast sign
TAU_M = 250.0                       # ms, monoamine tone time constant
TONE_Q = 1.0 / (20.0 * TAU_M / 1000.0)   # per-spike tone increment = 0.2

T_TOTAL = 3000.0
STEADY = (500.0, 2000.0)     # baseline window 500 -> 2000 ms
PERT_T = 2000.0              # perturbation start (fixed, PCI comparability)
PCI_RESP = (2000.0, 3000.0)  # response window 2000 -> 3000 ms
PCI_K = 2.0                  # FIXED: baseline SDs
PCI_BIN_MS = 4.0             # FIXED: time bin
BAND = (2.0, 80.0)           # Hz, coherence band (regime label)
LOCKED_COH = 0.98
SILENT_HZ = 1.0
FB4Y_NAMES = ["FB4Y(EB/NO1)_L_1", "FB4Y(EB/NO1)_L_2",
              "FB4Y(EB/NO1)_R_1", "FB4Y(EB/NO1)_R_2"]

DEFAULT_CONFIG = dict(
    gain=20.0, drive=10.0, delta_b=0.0,
    noise_sigma=0.0, noise_seed=1,
    input_mode="bump",            # bump | flat | none
    bump_centre=4.5,              # column units; 4.5 = between C4 and C5
    bump_sigma=1.5,               # column units
    two_patch="off",              # off | max | sum
    pert_mode="pulse",            # none | pulse | fb4y_single | fb4y_all
    pert_neuron=FB4Y_NAMES[0],
    pert_amp=15.0,                # extra current units (episode v8 used 10)
    pert_dur=10.0,                # ms (episode default 1000)
    save_traces_csv=False,
)


# ---------------------------------------------------------------- network
class Network:
    """417-neuron network built exactly as in make_phase5_sim_v8.py."""

    def __init__(self, parsed_graph_path, transmitters_path):
        pg = json.load(open(parsed_graph_path))
        neurons = [n["neuron_id"] for n in pg["neurons"]]
        idx = {n: i for i, n in enumerate(neurons)}
        n = len(neurons)
        W = np.zeros((n, n))  # W[to, from]
        for p in pg["pairs"]:
            pre, post = p["pre_z"], p["post_z"]
            s_ = (abs(pre) + abs(post)) / 2.0
            W[idx[p["target"]], idx[p["source"]]] = s_ * math.tanh(
                ALPHA * math.log(post / (pre + EPS)))
        tx = json.load(open(transmitters_path))
        classes = {}
        for name in neurons:
            if name in tx:
                classes[name] = tx[name]
            elif name.startswith("FB") and "DAN" not in name:
                # Saul's adopted default: unlabelled FB, non-DAN ->
                # assumed glutamate (flagged in the UI meta).
                classes[name] = "glutamate"
        self.names = [nm for nm in neurons if nm in classes]
        self.classes = classes
        self.assumed = [nm for nm in self.names if nm not in tx]
        self.li = {nm: i for i, nm in enumerate(self.names)}
        li = [idx[nm] for nm in self.names]
        self.sub_w = W[np.ix_(li, li)]
        m = len(self.names)
        self.C = np.zeros_like(self.sub_w)
        self.mono_in = np.zeros_like(self.sub_w)
        for j, name in enumerate(self.names):
            self.C[:, j] = SIGN.get(classes[name], 0.0) * np.abs(
                self.sub_w[:, j])
            if classes[name] in MONO:
                self.mono_in[:, j] = (self.sub_w[:, j] != 0.0).astype(float)
        # reciprocal pairs (regime coherence, as v8)
        nz = self.sub_w != 0.0
        self.pair_ij = [(i, j) for i in range(m) for j in range(i + 1, m)
                        if nz[i, j] and nz[j, i]]
        self.ach_idx = [i for i, nm in enumerate(self.names)
                        if classes[nm] == "acetylcholine"]
        self.hdelta_h = sorted(
            (nm for nm in self.names if nm.startswith("hDeltaH")),
            key=lambda nm: int(re.search(r"_C(\d+)_", nm).group(1)))
        self.fb5u = [nm for nm in self.names if nm.startswith("FB5U")]
        self.fb4y = [nm for nm in FB4Y_NAMES if nm in self.li]
        # adjacency for + downstream / + upstream buttons
        self.down = [[int(j) for j in np.where(nz[:, i])[0]]
                     for i in range(m)]
        self.up = [[int(j) for j in np.where(nz[i, :])[0]]
                   for i in range(m)]
        self.families = [family_of(nm) for nm in self.names]


def family_of(name):
    """Neuron family = name up to the first underscore instance tag."""
    base = name.split("_")[0]
    return base


# -------------------------------------------------------------- simulator
def run_network(net, cfg, driven_idx, drive_weights, pert_idx):
    """One 3000 ms Izhikevich run (v8 core + optional Gaussian noise).

    Noise (Idea B): independent Gaussian current, sigma per neuron
    per step, added to every neuron; seeded for reproducibility.
    sigma = 0 reproduces v8 exactly.
    Returns (spike times per neuron [ms], v trace [n, steps]).
    """
    C, mono_in = net.C, net.mono_in
    n = C.shape[0]
    steps = int(T_TOTAL / DT)
    v = np.full(n, -65.0)
    u = np.full(n, B0 * -65.0)
    i_syn = np.zeros(n)
    decay = math.exp(-DT / TAU_SYN)
    m_tone = np.zeros(n)
    m_decay = math.exp(-DT / TAU_M)
    spikes = [[] for _ in range(n)]
    v_trace = np.zeros((n, steps))
    pert_steps = (int(PERT_T / DT),
                  int(min(PERT_T + cfg["pert_dur"], T_TOTAL) / DT))
    rng = (np.random.default_rng(int(cfg["noise_seed"]))
           if cfg["noise_sigma"] > 0 else None)
    for t in range(steps):
        i_ext = np.zeros(n)
        if driven_idx:
            i_ext[driven_idx] = cfg["drive"] * drive_weights
        if pert_idx and pert_steps[0] <= t < pert_steps[1]:
            i_ext[pert_idx] += cfg["pert_amp"]
        if rng is not None:
            i_ext = i_ext + rng.normal(0.0, cfg["noise_sigma"], n)
        b_vec = B0 + cfg["delta_b"] * m_tone
        i_tot = i_ext + cfg["gain"] * i_syn
        for _ in range(2):  # two half-steps for v (Izhikevich scheme)
            v = v + 0.5 * DT * (0.04 * v * v + 5.0 * v + 140.0 - u + i_tot)
        u = u + DT * RS["a"] * (b_vec * v - u)
        fired = v >= 30.0
        if np.any(fired):
            for j in np.where(fired)[0]:
                spikes[j].append(t * DT)
            i_syn = i_syn + C[:, fired].sum(axis=1)
            v[fired] = RS["c"]
            u[fired] = u[fired] + RS["d"]
            m_tone = m_tone + mono_in[:, fired].sum(axis=1) * TONE_Q
        m_tone = m_tone * m_decay
        i_syn = i_syn * decay
        v_trace[:, t] = v
    return [np.array(s) for s in spikes], v_trace


def drive_profile(net, cfg):
    """(driven_idx, weights) for the chosen input mode.

    Bump weights are peak-normalised (drive = peak current, as v8)
    in every bump variant, including two-patch.
    """
    if cfg["input_mode"] == "none":
        return [], np.zeros(0)
    names = net.hdelta_h
    driven = [net.li[nm] for nm in names]
    if cfg["input_mode"] == "flat":
        return driven, np.ones(len(names))
    centre, sigma = cfg["bump_centre"], max(cfg["bump_sigma"], 0.05)
    cols = [int(re.search(r"_C(\d+)_", nm).group(1)) for nm in names]

    def gauss(x):
        return math.exp(-((x - centre) ** 2) / (2.0 * sigma ** 2))

    if cfg["two_patch"] == "off":
        w = np.array([gauss(c) for c in cols])
    else:
        w = []
        for c in cols:
            p1, p2 = PATCH_POSITIONS[c]
            g1, g2 = gauss(p1), gauss(p2)
            w.append(max(g1, g2) if cfg["two_patch"] == "max"
                     else min(1.0, g1 + g2))
        w = np.array(w)
    if w.max() > 0:
        w = w / w.max()
    return driven, w


def pert_indices(net, cfg):
    mode = cfg["pert_mode"]
    if mode == "none":
        return []
    if mode == "pulse":
        return [net.li[nm] for nm in net.fb5u]
    if mode == "fb4y_single":
        return [net.li[cfg["pert_neuron"]]] if cfg["pert_neuron"] in net.li \
            else []
    if mode == "fb4y_all":
        return [net.li[nm] for nm in net.fb4y]
    return []


# --------------------------------------------------------------------- PCI
def lz76_complexity(s):
    """LZ76 phrase count of a bytes object of 0/1 values (Kaspar &
    Schuster parsing), suffix-automaton implementation copied from
    make_phase5_sim_v8.py (verified there against brute force)."""
    nxt = [{}]
    link = [-1]
    length = [0]
    min_end = [10 ** 9]
    last = 0
    for i, c in enumerate(s):
        cur = len(nxt)
        nxt.append({})
        link.append(0)
        length.append(length[last] + 1)
        min_end.append(i)
        p = last
        while p != -1 and c not in nxt[p]:
            nxt[p][c] = cur
            p = link[p]
        if p == -1:
            link[cur] = 0
        else:
            q = nxt[p][c]
            if length[p] + 1 == length[q]:
                link[cur] = q
            else:
                clone = len(nxt)
                nxt.append(dict(nxt[q]))
                link.append(link[q])
                length.append(length[p] + 1)
                min_end.append(10 ** 9)
                while p != -1 and nxt[p].get(c) == q:
                    nxt[p][c] = clone
                    p = link[p]
                link[q] = link[cur] = clone
        last = cur
    for v in sorted(range(len(nxt)), key=lambda v: -length[v]):
        p = link[v]
        if p >= 0 and min_end[v] < min_end[p]:
            min_end[p] = min_end[v]
    count = 0
    state = 0
    for i, c in enumerate(s):
        ns = nxt[state].get(c)
        if ns is None or min_end[ns] > i - 1:
            count += 1
            state = 0
        else:
            state = ns
    if state != 0:
        count += 1
    return count


def pci_from_trace(net, v_trace):
    """Simulation-analogue PCI, FIXED readout (v8 codex [15]).

    ACh neurons only; baseline 500 -> 2000 ms, response
    2000 -> 3000 ms; 4 ms bins; active when bin-mean voltage
    exceeds baseline mean + 2 baseline SDs (population SD).
    PCI = c / c_max, c_max = L*H/log2(L*H), H = binary entropy
    of the density p. Returns dict(pci, p, c, c_max, H)."""
    ach = net.ach_idx
    spb = int(PCI_BIN_MS / DT)
    base = v_trace[ach][:, int(STEADY[0] / DT):int(STEADY[1] / DT)]
    resp = v_trace[ach][:, int(PCI_RESP[0] / DT):int(PCI_RESP[1] / DT)]
    base = base[:, :base.shape[1] // spb * spb]
    resp = resp[:, :resp.shape[1] // spb * spb]
    bb = base.reshape(len(ach), -1, spb).mean(axis=2)
    rb = resp.reshape(len(ach), -1, spb).mean(axis=2)
    mu = bb.mean(axis=1, keepdims=True)
    sd = bb.std(axis=1, keepdims=True)
    binary = rb > mu + PCI_K * sd
    p = float(binary.mean())
    L = binary.size
    if p <= 0.0 or p >= 1.0:
        return dict(pci=0.0, p=p, c=0, c_max=0.0, H=0.0)
    H = -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)
    if L * H <= 1.0:
        return dict(pci=0.0, p=p, c=0, c_max=0.0, H=H)
    c = lz76_complexity(binary.astype(np.uint8).tobytes())
    c_max = L * H / math.log2(L * H)
    return dict(pci=c / c_max, p=p, c=int(c), c_max=c_max, H=H)


# ---------------------------------------------------------------- readouts
def window_rate(spike_times, t0, t1):
    n = int(np.sum((spike_times >= t0) & (spike_times < t1)))
    return n / ((t1 - t0) / 1000.0)


def mean_pair_coherence(net, v_trace):
    """Mean peak BAND coherence over reciprocal pairs, steady window
    (v8 pair_coherences math). NaN if no steady-window spikes."""
    nperseg = 512
    s0, s1 = int(STEADY[0] / DT), int(STEADY[1] / DT)
    x = v_trace[:, s0:s1]
    win = np.hanning(nperseg)
    step = nperseg // 2
    starts = list(range(0, x.shape[1] - nperseg + 1, step))
    segs = np.stack([x[:, s:s + nperseg] for s in starts], axis=1)
    segs = (segs - segs.mean(axis=2, keepdims=True)) * win
    X = np.fft.rfft(segs, axis=2)
    Pxx = np.sum(np.abs(X) ** 2, axis=1)
    freqs = np.fft.rfftfreq(nperseg, d=DT / 1000.0)
    band = (freqs >= BAND[0]) & (freqs <= BAND[1])
    coh = np.empty(len(net.pair_ij))
    for k, (i, j) in enumerate(net.pair_ij):
        Pxy = np.sum(X[i] * np.conj(X[j]), axis=0)
        denom = Pxx[i] * Pxx[j]
        c = np.where(denom > 0,
                     np.abs(Pxy) ** 2 / np.maximum(denom, 1e-300), 0.0)
        coh[k] = c[band].max() if band.any() else 0.0
    return float(np.mean(coh)) if len(coh) else float("nan")


def classify_regime(mean_rate, mean_coh):
    if mean_rate < SILENT_HZ:
        return "silent"
    if mean_coh == mean_coh and mean_coh >= LOCKED_COH:  # not NaN
        return "locked"
    return "partial"


def sanitise_config(raw):
    cfg = dict(DEFAULT_CONFIG)
    if isinstance(raw, dict):
        for k in cfg:
            if k in raw:
                cfg[k] = raw[k]
    def num(k, lo, hi):
        try:
            cfg[k] = min(hi, max(lo, float(cfg[k])))
        except (TypeError, ValueError):
            cfg[k] = DEFAULT_CONFIG[k]
    num("gain", 0.0, 300.0)
    num("drive", 0.0, 60.0)
    num("delta_b", -0.5, 0.5)
    num("noise_sigma", 0.0, 50.0)
    num("bump_centre", -2.0, 11.0)
    num("bump_sigma", 0.1, 10.0)
    num("pert_amp", -100.0, 200.0)
    num("pert_dur", 0.5, 1000.0)
    try:
        cfg["noise_seed"] = int(cfg["noise_seed"])
    except (TypeError, ValueError):
        cfg["noise_seed"] = 1
    if cfg["input_mode"] not in ("bump", "flat", "none"):
        cfg["input_mode"] = "bump"
    if cfg["two_patch"] not in ("off", "max", "sum"):
        cfg["two_patch"] = "off"
    if cfg["pert_mode"] not in ("none", "pulse", "fb4y_single", "fb4y_all"):
        cfg["pert_mode"] = "pulse"
    if cfg["pert_neuron"] not in FB4Y_NAMES:
        cfg["pert_neuron"] = FB4Y_NAMES[0]
    cfg["save_traces_csv"] = bool(cfg["save_traces_csv"])
    return cfg


def execute_run(net, cfg, save=True):
    """Run one configuration; return JSON-able result dict."""
    driven, weights = drive_profile(net, cfg)
    pert = pert_indices(net, cfg)
    t_start = time.time()
    spikes, v_trace = run_network(net, cfg, driven, weights, pert)
    rates = np.array([window_rate(s, *STEADY) for s in spikes])
    mean_rate = float(np.mean(rates))
    mean_coh = (mean_pair_coherence(net, v_trace)
                if rates.sum() > 0 else float("nan"))
    pci = pci_from_trace(net, v_trace)
    fam = {}
    for i, f in enumerate(net.families):
        fam.setdefault(f, []).append(rates[i])
    family_rates = [dict(family=f, n=len(v), mean_rate=float(np.mean(v)))
                    for f, v in sorted(fam.items())]
    headline = dict(
        pci=pci["pci"], p=pci["p"], c=pci["c"], c_max=pci["c_max"],
        H=pci["H"], mean_rate=mean_rate,
        mean_coherence=(None if mean_coh != mean_coh else mean_coh),
        regime=classify_regime(mean_rate, mean_coh),
        active_neurons=int(np.sum(rates >= 1.0)),
        n_neurons=len(net.names),
        runtime_s=round(time.time() - t_start, 2),
    )
    # traces downsampled to 2 ms for transfer (stated in UI)
    ds = v_trace[:, ::4]
    result = dict(
        config=cfg, headline=headline, family_rates=family_rates,
        rates=[round(float(r), 3) for r in rates],
        driven=[net.names[i] for i in driven],
        drive_weights=[round(float(w), 4) for w in weights],
        perturbed=[net.names[i] for i in pert],
        traces=[[round(float(x), 1) for x in row] for row in ds],
        trace_dt_ms=2.0,
        spikes=[[round(float(t), 1) for t in s] for s in spikes],
    )
    if not save:
        result["saved_to"] = None
        return result
    # auto-save run record
    os.makedirs(OUTDIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    rec_path = os.path.join(OUTDIR, f"run-{stamp}.json")
    suffix = 1
    while os.path.exists(rec_path):
        suffix += 1
        rec_path = os.path.join(OUTDIR, f"run-{stamp}-{suffix}.json")
    with open(rec_path, "w") as f:
        json.dump(dict(config=cfg, headline=headline,
                       family_rates=family_rates,
                       driven=result["driven"],
                       drive_weights=result["drive_weights"],
                       perturbed=result["perturbed"]), f, indent=1)
    result["saved_to"] = os.path.basename(rec_path)
    if cfg["save_traces_csv"]:
        csv_path = rec_path.replace(".json", "-traces.csv")
        with open(csv_path, "w") as f:
            f.write("time_ms," + ",".join(net.names) + "\n")
            for t_i in range(ds.shape[1]):
                f.write(f"{t_i * 2.0:.0f}," +
                        ",".join(f"{x:.1f}" for x in ds[:, t_i]) + "\n")
        result["traces_csv"] = os.path.basename(csv_path)
    return result


# -------------------------------------------------------------------- page
PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Phase 5 simulation setup</title>
<style>
 body{background:#1E1E1E;color:#D4D4D4;font-family:-apple-system,"Segoe UI",
      Roboto,Helvetica,Arial,sans-serif;margin:18px auto;max-width:1280px;
      padding:0 14px}
 h1{font-size:20px;color:#DCDCAA} h2{font-size:15px;color:#4EC9B0;
      margin:14px 0 6px}
 .panel{background:#252526;border:1px solid #3A3A3A;border-radius:6px;
        padding:12px 16px;margin:12px 0}
 .cols{display:flex;gap:14px;align-items:flex-start}
 .side{flex:0 0 330px;max-height:92vh;overflow:auto}
 .main{flex:1 1 auto;min-width:0}
 .note{color:#9A9A9A;font-size:12px;line-height:1.5}
 label{font-size:12.5px}
 .ctl{margin:8px 0}
 .ctl label{display:block;color:#DCDCAA;margin-bottom:2px}
 input[type=number]{width:76px;background:#2D2D30;color:#D4D4D4;
      border:1px solid #3A3A3A;border-radius:4px;padding:3px 6px}
 input[type=range]{width:150px;vertical-align:middle}
 select{background:#2D2D30;color:#D4D4D4;border:1px solid #3A3A3A;
      border-radius:4px;padding:3px 6px;max-width:100%}
 button{background:#2D2D30;color:#D4D4D4;border:1px solid #3A3A3A;
      border-radius:4px;padding:4px 10px;margin:2px 2px 2px 0;cursor:pointer;
      font-size:12.5px}
 button:hover{background:#3A3A3D}
 button.run{background:#0E639C;color:#FFFFFF;font-size:15px;
      padding:8px 26px;border:none}
 button.run:disabled{background:#3A3A3A;color:#9A9A9A}
 .cards{display:flex;flex-wrap:wrap;gap:10px}
 .card{background:#1E1E1E;border:1px solid #3A3A3A;border-radius:6px;
      padding:8px 14px;min-width:105px}
 .card .v{font-size:21px;font-weight:bold}
 .card .k{font-size:11px;color:#9A9A9A}
 table{border-collapse:collapse;font-size:12.5px}
 td,th{padding:2px 10px 2px 0;text-align:right}
 th{color:#DCDCAA} td:first-child,th:first-child{text-align:left}
 canvas{display:block;width:100%;background:#1E1E1E}
 details{margin:4px 0} summary{cursor:pointer;color:#DCDCAA;font-size:12.5px}
 .chk label{display:block;font-size:12px;padding:1px 0;cursor:pointer}
 .hist div{padding:4px 6px;border-bottom:1px solid #3A3A3A;cursor:pointer;
      font-size:12.5px}
 .hist div:hover{background:#2D2D30}
 .err{color:#F44747;white-space:pre-wrap}
</style></head><body>
<h1>Phase 5 simulation setup — 417-neuron prepost3 network</h1>
<p class="note" id="meta-line">loading network…</p>
<div class="cols">
<div class="panel side">
 <h2 style="margin-top:2px">Controls (all declared)</h2>
 <div class="ctl"><label>Coupling gain γ (1 -&gt; 150)</label>
  <input type="range" id="gain-r" min="1" max="150" step="1" value="20">
  <input type="number" id="gain" value="20" step="1"></div>
 <div class="ctl"><label>Input drive (0 -&gt; 24; peak current)</label>
  <input type="range" id="drive-r" min="0" max="24" step="0.5" value="10">
  <input type="number" id="drive" value="10" step="0.5"></div>
 <div class="ctl"><label>Δb monoamine -&gt; b modulation</label>
  <button onclick="setDb(0)">0</button><button onclick="setDb(0.03)">0.03</button>
  <button onclick="setDb(0.06)">0.06</button>
  <input type="number" id="delta_b" value="0" step="0.01"></div>
 <div class="ctl"><label>Background noise σ (Idea B; 0 = off)</label>
  <input type="number" id="noise_sigma" value="0" step="0.5" min="0">
  seed <input type="number" id="noise_seed" value="1" step="1"></div>
 <h2>Input (tonic, whole run)</h2>
 <div class="ctl">
  <label><input type="radio" name="input_mode" value="bump" checked>
   Gaussian bump over hDeltaH columns C1 -&gt; C8</label>
  <label><input type="radio" name="input_mode" value="flat">
   Flat hDeltaH (all weight 1)</label>
  <label><input type="radio" name="input_mode" value="none">
   None</label></div>
 <div class="ctl"><label>Bump centre (column units; 4.5 = between C4 and C5)</label>
  <input type="number" id="bump_centre" value="4.5" step="0.25"></div>
 <div class="ctl"><label>Bump width σ (column units)</label>
  <input type="number" id="bump_sigma" value="1.5" step="0.25" min="0.1"></div>
 <div class="ctl"><label>Two-patch bump (patch positions approximate/declared,
  editable as PATCH_POSITIONS in the script)</label>
  <label><input type="radio" name="two_patch" value="off" checked>
   Off (v8 behaviour: column position)</label>
  <label><input type="radio" name="two_patch" value="max">
   Max of the two patches</label>
  <label><input type="radio" name="two_patch" value="sum">
   Sum of patches, capped at 1</label>
  <p class="note">Weights peak-normalised in every bump variant
  (drive = peak current, as v8).</p></div>
 <h2>Perturbation (starts 2000 ms, fixed)</h2>
 <div class="ctl">
  <label><input type="radio" name="pert_mode" value="none"> None</label>
  <label><input type="radio" name="pert_mode" value="pulse" checked>
   FB5U pulse (v8 default)</label>
  <label><input type="radio" name="pert_mode" value="fb4y_single">
   FB4Y episode, single instance</label>
  <label><input type="radio" name="pert_mode" value="fb4y_all">
   All 4 FB4Y combined</label></div>
 <div class="ctl"><label>FB4Y instance (single mode)</label>
  <select id="pert_neuron"></select></div>
 <div class="ctl"><label>Amplitude (extra current units)</label>
  <input type="number" id="pert_amp" value="15" step="1"></div>
 <div class="ctl"><label>Duration (ms; window 2000 -&gt; 2000+duration)</label>
  <input type="number" id="pert_dur" value="10" step="10" min="0.5" max="1000"></div>
 <div class="ctl"><label><input type="checkbox" id="save_traces_csv">
  Also save traces CSV (2 ms, large file)</label></div>
 <h2>Representative runs</h2>
 <div class="ctl"><label>Preset (fills controls and runs; the setup
  dashboard's equivalent of the v8 dashboard run drop-down)</label>
  <select id="preset" onchange="runPreset()">
   <option value="">— choose a preset —</option>
   <option value="anchor">Anchor: γ20 drive16, FB5U pulse, Δb 0 (PCI 0.374)</option>
   <option value="drive2">Drive-2 collapse: γ20 drive2, FB5U pulse, Δb 0 (PCI 0.018)</option>
   <option value="ep_L1">FB4Y_L_1 episode: γ20 drive10, Δb 0.06</option>
   <option value="ep_L2">FB4Y_L_2 episode: γ20 drive10, Δb 0.06</option>
   <option value="ep_R1">FB4Y_R_1 episode: γ20 drive10, Δb 0.06</option>
   <option value="ep_R2">FB4Y_R_2 episode: γ20 drive10, Δb 0.06</option>
   <option value="ep_all">All 4 FB4Y combined: γ20 drive10, Δb 0.06</option>
   <option value="ep_all0">All 4 FB4Y combined, Δb 0 control: γ20 drive10</option>
  </select>
  <p class="note">Episode timing here: stimulation 2000 -&gt; 3000 ms
  (setup-dashboard window), not the v8 episode window
  1500 -&gt; 2500 ms — same neurons and dose, shifted window, so PCI
  stays comparable with the grid.</p></div>
 <button class="run" id="run-btn" onclick="doRun()">RUN</button>
 <p class="note" id="run-status"></p>
 <p class="err" id="run-err"></p>
 <h2>Run history</h2>
 <p class="note">Every run is auto-saved as JSON in output/ beside the script; saved runs from earlier sessions load here too. <b>View dashboard</b> re-runs that exact config (deterministic, seed included) and shows its full dashboard without saving a duplicate; <b>load config</b> only fills the controls.</p>
 <div class="hist" id="history"></div>
</div>
<div class="main">
 <div class="panel"><h2 style="margin-top:2px">Headline</h2>
  <div class="cards" id="cards"><p class="note">No run yet — press RUN.
  Defaults reproduce the v8 operating point (gain 20, drive 10).</p></div>
  <p class="note">PCI readout is FIXED for comparability with the v8 grid:
  ACh neurons only (166), baseline 500 -&gt; 2000 ms, response
  2000 -&gt; 3000 ms, k = 2, 4 ms bins, LZ76 entropy-normalised.
  Regime label uses the v8 definition (mean rate &lt; 1 Hz = silent;
  mean pair coherence ≥ 0.98 = locked) — under revision at 417 scope,
  treat as a label, not a verdict.</p>
  <canvas id="pci-strip" height="64"></canvas>
  <p class="note">PCI context (v8 grid): drive-2 collapse ≈ 0.02 at every
  gain; high-drive plateau ≈ 0.35; peak cell 0.374 (gain 20, drive 16)
  is a plateau, not a special point. PCI tracks drive more than regime.</p>
 </div>
 <div class="panel"><h2 style="margin-top:2px">Voltage traces + spike raster</h2>
  <div>
   <button onclick="addRel('down')">+ downstream</button>
   <button onclick="addRel('up')">+ upstream</button>
   <button onclick="selAll()">all</button>
   <button onclick="selNone()">none</button>
   <span class="note" id="sel-info"></span>
  </div>
  <canvas id="chart" height="340"></canvas>
  <canvas id="raster" height="190"></canvas>
  <p class="note" id="raster-info">Traces transferred at 2 ms resolution
  (analysis at full 0.5 ms). Purple band = perturbation window.
  Raster lists selected neurons that spiked, sorted by spike count.</p>
  <div id="checkboxes"></div>
 </div>
 <div class="panel"><h2 style="margin-top:2px">Firing rates by family
  (steady window 500 -&gt; 2000 ms)</h2>
  <div id="family-table"><p class="note">No run yet.</p></div>
 </div>
</div>
</div>
<script>
"use strict";
const PALETTE = ["#F44747","#4EC9B0","#569CD6","#DCDCAA","#C586C0","#CE9178",
  "#B5CEA8","#FFD700","#FF8000","#00FFFF","#FF00FF","#9CDCFE"];
let META = null, RUN = null, selected = new Set(), history = [];
const $ = id => document.getElementById(id);

function setDb(v){ $("delta_b").value = v; }
function bindPair(r, n){
  $(r).addEventListener("input", () => { $(n).value = $(r).value; });
  $(n).addEventListener("input", () => { $(r).value = $(n).value; });
}
bindPair("gain-r","gain"); bindPair("drive-r","drive");
document.querySelectorAll("input[name=pert_mode]").forEach(r =>
  r.addEventListener("change", () => {
    if (r.value === "pulse"){ $("pert_amp").value = 15; $("pert_dur").value = 10; }
    if (r.value === "fb4y_single" || r.value === "fb4y_all"){
      $("pert_amp").value = 10; $("pert_dur").value = 1000; }
  }));

function readConfig(){
  const radio = name =>
    document.querySelector("input[name="+name+"]:checked").value;
  return {
    gain: parseFloat($("gain").value), drive: parseFloat($("drive").value),
    delta_b: parseFloat($("delta_b").value),
    noise_sigma: parseFloat($("noise_sigma").value),
    noise_seed: parseInt($("noise_seed").value, 10),
    input_mode: radio("input_mode"),
    bump_centre: parseFloat($("bump_centre").value),
    bump_sigma: parseFloat($("bump_sigma").value),
    two_patch: radio("two_patch"),
    pert_mode: radio("pert_mode"), pert_neuron: $("pert_neuron").value,
    pert_amp: parseFloat($("pert_amp").value),
    pert_dur: parseFloat($("pert_dur").value),
    save_traces_csv: $("save_traces_csv").checked
  };
}
function writeConfig(c){
  $("gain").value = c.gain; $("gain-r").value = c.gain;
  $("drive").value = c.drive; $("drive-r").value = c.drive;
  $("delta_b").value = c.delta_b;
  $("noise_sigma").value = c.noise_sigma; $("noise_seed").value = c.noise_seed;
  $("bump_centre").value = c.bump_centre; $("bump_sigma").value = c.bump_sigma;
  $("pert_neuron").value = c.pert_neuron;
  $("pert_amp").value = c.pert_amp; $("pert_dur").value = c.pert_dur;
  $("save_traces_csv").checked = !!c.save_traces_csv;
  for (const name of ["input_mode","two_patch","pert_mode"])
    document.querySelectorAll("input[name="+name+"]").forEach(r =>
      r.checked = (r.value === c[name]));
}

async function doRun(){
  const btn = $("run-btn");
  btn.disabled = true; $("run-err").textContent = "";
  $("run-status").textContent = "running…";
  try {
    const resp = await fetch("/api/run", {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({config: readConfig(), save: true})});
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || resp.status);
    RUN = data; viewing = 0;
    history.unshift(data); renderHistory(); renderResults();
    $("run-status").textContent = "done in " + data.headline.runtime_s +
      " s; saved output/" + data.saved_to +
      (data.traces_csv ? " + " + data.traces_csv : "");
  } catch (e) {
    $("run-err").textContent = "Run failed: " + e.message;
    $("run-status").textContent = "";
  } finally { btn.disabled = false; }
}

let viewing = -1;
function renderHistory(){
  $("history").innerHTML = history.map((h, i) => {
    const c = h.config;
    return "<div" + (i === viewing ? " style='outline:1px solid #C586C0'" : "") +
      ">PCI " + h.headline.pci.toFixed(3) + " · γ " + c.gain +
      " drive " + c.drive + " Δb " + c.delta_b +
      " σ<sub>noise</sub> " + c.noise_sigma + " " + c.input_mode + "/" +
      c.two_patch + " " + c.pert_mode + " · " + h.headline.regime +
      (h.saved_to ? " · " + h.saved_to : "") +
      " <button onclick='viewHist(" + i + ")'>view dashboard</button>" +
      " <button onclick='reloadHist(" + i + ")'>load config</button></div>";
  }).join("") || "<div>no runs yet</div>";
}
function reloadHist(i){ writeConfig(history[i].config); }
function runPreset(){
  const v = $("preset").value;
  if (!v) return;
  const base = {gain: 20, drive: 10, delta_b: 0, noise_sigma: 0,
    noise_seed: 1, input_mode: "bump", bump_centre: 4.5, bump_sigma: 1.5,
    two_patch: "off", pert_mode: "pulse", pert_neuron: META.fb4y[0],
    pert_amp: 15, pert_dur: 10, save_traces_csv: false};
  const ep = {pert_mode: "fb4y_single", pert_amp: 10, pert_dur: 1000,
    delta_b: 0.06};
  const fb4y = suf => META.fb4y.find(n => n.endsWith(suf)) || META.fb4y[0];
  const P = {
    anchor: {...base, drive: 16},
    drive2: {...base, drive: 2},
    ep_L1: {...base, ...ep, pert_neuron: fb4y("L_1")},
    ep_L2: {...base, ...ep, pert_neuron: fb4y("L_2")},
    ep_R1: {...base, ...ep, pert_neuron: fb4y("R_1")},
    ep_R2: {...base, ...ep, pert_neuron: fb4y("R_2")},
    ep_all: {...base, ...ep, pert_mode: "fb4y_all"},
    ep_all0: {...base, ...ep, pert_mode: "fb4y_all", delta_b: 0},
  };
  writeConfig(P[v]);
  doRun();
}
async function viewHist(i){
  const h = history[i];
  writeConfig(h.config);
  if (h.traces){           // full result already in memory (this session)
    RUN = h; viewing = i; renderHistory(); renderResults();
    $("run-status").textContent = "viewing " + (h.saved_to || "session run");
    window.scrollTo({top: 0, behavior: "smooth"});
    return;
  }
  // saved run from an earlier session: re-run exact config, no duplicate save
  $("run-status").textContent = "re-running " + h.saved_to + " …";
  try {
    const resp = await fetch("/api/run", {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({config: h.config, save: false})});
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || resp.status);
    data.saved_to = h.saved_to;
    history[i] = data; RUN = data; viewing = i;
    renderHistory(); renderResults();
    $("run-status").textContent = "viewing " + h.saved_to +
      " (re-run reproduced PCI " + data.headline.pci.toFixed(3) + ")";
    window.scrollTo({top: 0, behavior: "smooth"});
  } catch (e) {
    $("run-err").textContent = "View failed: " + e.message;
  }
}

function card(k, v, colour){
  return "<div class='card'><div class='v' style='color:" + colour + "'>" +
    v + "</div><div class='k'>" + k + "</div></div>";
}
function renderResults(){
  const h = RUN.headline;
  $("cards").innerHTML =
    card("PCI (ACh readout)", h.pci.toFixed(3), "#C586C0") +
    card("density p", h.p.toFixed(4), "#CE9178") +
    card("phrases c / c_max", h.c + " / " + h.c_max.toFixed(0), "#DCDCAA") +
    card("mean rate (Hz)", h.mean_rate.toFixed(2), "#4EC9B0") +
    card("active ≥1 Hz", h.active_neurons + " / " + h.n_neurons, "#569CD6") +
    card("regime (v8 def.)", h.regime, "#FFD700") +
    card("mean coherence", h.mean_coherence === null ? "—" :
      h.mean_coherence.toFixed(3), "#F44747");
  $("family-table").innerHTML = "<table><tr><th>family</th><th>n</th>" +
    "<th>mean rate (Hz)</th></tr>" + RUN.family_rates.map(f =>
      "<tr><td>" + f.family + "</td><td>" + f.n + "</td><td>" +
      f.mean_rate.toFixed(2) + "</td></tr>").join("") + "</table>";
  // default selection: perturbed + driven (bump) neurons
  selected = new Set();
  for (const nm of RUN.perturbed.concat(RUN.driven))
    selected.add(META.names.indexOf(nm));
  syncCheckboxes(); drawAll(); drawStrip();
}

function drawStrip(){
  const cv = $("pci-strip"), ctx = cv.getContext("2d");
  const W = cv.clientWidth || 800; cv.width = W; cv.height = 64;
  const x0 = 30, x1 = W - 30, ymax = 0.45;
  const X = v => x0 + (x1 - x0) * v / ymax;
  ctx.fillStyle = "#1E1E1E"; ctx.fillRect(0, 0, W, 64);
  ctx.strokeStyle = "#3A3A3A"; ctx.beginPath();
  ctx.moveTo(x0, 34); ctx.lineTo(x1, 34); ctx.stroke();
  ctx.font = "11px sans-serif"; ctx.fillStyle = "#9A9A9A";
  for (const v of [0, 0.1, 0.2, 0.3, 0.4]){
    ctx.fillText(v.toFixed(1), X(v) - 8, 52);
    ctx.beginPath(); ctx.moveTo(X(v), 30); ctx.lineTo(X(v), 38); ctx.stroke();
  }
  const mark = (v, label, colour, y) => {
    ctx.strokeStyle = colour; ctx.beginPath();
    ctx.moveTo(X(v), 18); ctx.lineTo(X(v), 34); ctx.stroke();
    ctx.fillStyle = colour; ctx.fillText(label, X(v) - 26, y);
  };
  mark(0.02, "drive-2 ≈0.02", "#9A9A9A", 14);
  mark(0.35, "plateau ≈0.35", "#4EC9B0", 14);
  if (RUN){
    const v = RUN.headline.pci;
    ctx.fillStyle = "#C586C0";
    ctx.beginPath(); ctx.arc(X(Math.min(v, ymax)), 34, 6, 0, 7); ctx.fill();
    ctx.fillText("this run " + v.toFixed(3), X(Math.min(v, ymax)) - 30, 62);
  }
}

function drawAll(){ drawChart(); drawRaster();
  $("sel-info").textContent = selected.size + " neurons selected"; }
function drawChart(){
  const cv = $("chart"), ctx = cv.getContext("2d");
  const W = cv.clientWidth || 800, H = 340;
  cv.width = W; cv.height = H;
  ctx.fillStyle = "#1E1E1E"; ctx.fillRect(0, 0, W, H);
  if (!RUN) return;
  const x0 = 44, x1 = W - 8, y0 = 8, y1 = H - 26;
  const X = t => x0 + (x1 - x0) * t / 3000;
  const Y = v => y1 - (y1 - y0) * (v + 95) / 140;   // -95 -> 45 mV
  // perturbation window
  ctx.fillStyle = "rgba(197,134,192,0.13)";
  ctx.fillRect(X(2000), y0, X(2000 + RUN.config.pert_dur) - X(2000), y1 - y0);
  ctx.strokeStyle = "#3A3A3A"; ctx.fillStyle = "#9A9A9A";
  ctx.font = "11px sans-serif";
  for (const t of [0, 500, 1000, 1500, 2000, 2500, 3000]){
    ctx.fillText(String(t), X(t) - 10, H - 8);
    ctx.beginPath(); ctx.moveTo(X(t), y0); ctx.lineTo(X(t), y1); ctx.stroke();
  }
  for (const v of [-80, -40, 0, 40]){
    ctx.fillText(String(v), 8, Y(v) + 4);
    ctx.beginPath(); ctx.moveTo(x0, Y(v)); ctx.lineTo(x1, Y(v)); ctx.stroke();
  }
  ctx.fillText("ms", x1 - 18, H - 8);
  let ci = 0;
  for (const i of selected){
    const tr = RUN.traces[i];
    ctx.strokeStyle = PALETTE[ci++ % PALETTE.length];
    ctx.globalAlpha = selected.size > 40 ? 0.45 : 0.9;
    ctx.beginPath();
    for (let k = 0; k < tr.length; k++){
      const px = X(k * RUN.trace_dt_ms), py = Y(tr[k]);
      if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
}
function drawRaster(){
  const cv = $("raster"), ctx = cv.getContext("2d");
  const W = cv.clientWidth || 800;
  if (!RUN){ cv.height = 40; return; }
  let rows = [...selected].filter(i => RUN.spikes[i].length > 0)
    .sort((a, b) => RUN.spikes[b].length - RUN.spikes[a].length);
  const total = rows.length;
  rows = rows.slice(0, 38);
  const H = Math.max(40, rows.length * 13 + 24);
  cv.width = W; cv.height = H;
  ctx.fillStyle = "#1E1E1E"; ctx.fillRect(0, 0, W, H);
  const x0 = 170, x1 = W - 8;
  const X = t => x0 + (x1 - x0) * t / 3000;
  ctx.fillStyle = "rgba(197,134,192,0.13)";
  ctx.fillRect(X(2000), 0, X(2000 + RUN.config.pert_dur) - X(2000), H - 18);
  ctx.font = "10.5px sans-serif";
  rows.forEach((i, r) => {
    const y = 12 + r * 13;
    ctx.fillStyle = PALETTE[[...selected].indexOf(i) % PALETTE.length];
    ctx.fillText(META.names[i], 4, y + 3);
    for (const t of RUN.spikes[i])
      ctx.fillRect(X(t), y - 4, 1.6, 9);
  });
  ctx.fillStyle = "#9A9A9A";
  for (const t of [0, 1000, 2000, 3000]) ctx.fillText(String(t), X(t) - 10, H - 4);
  $("raster-info").textContent = total + " of " + selected.size +
    " selected neurons spiked" + (total > 38 ?
    " (raster shows top 38 by spike count)" : "") +
    "; traces at 2 ms resolution; purple band = perturbation window " +
    "2000 -> " + (2000 + RUN.config.pert_dur) + " ms.";
}

function syncCheckboxes(){
  document.querySelectorAll(".chk input[type=checkbox]").forEach(cb =>
    cb.checked = selected.has(parseInt(cb.value, 10)));
}
function addRel(dir){
  if (!META) return;
  const add = new Set(selected);
  for (const i of selected)
    for (const j of (dir === "down" ? META.down[i] : META.up[i])) add.add(j);
  selected = add; syncCheckboxes(); drawAll();
}
function selAll(){ selected = new Set(META.names.map((_, i) => i));
  syncCheckboxes(); drawAll(); }
function selNone(){ selected = new Set(); syncCheckboxes(); drawAll(); }

async function init(){
  const resp = await fetch("/api/meta");
  const data = await resp.json();
  if (!resp.ok){
    $("meta-line").innerHTML = "<span class='err'>" + data.error + "</span>";
    $("run-btn").disabled = true; return;
  }
  META = data;
  $("meta-line").textContent = META.names.length + " neurons, " +
    META.n_edges + " directed edges, " + META.n_ach + " ACh readout; data: " +
    META.data_files.join(" + ") +
    (META.assumed.length ? "; assumed-glutamate: " +
      META.assumed.join(", ") : "");
  $("pert_neuron").innerHTML = META.fb4y.map(n =>
    "<option>" + n + "</option>").join("");
  const groups = {};
  META.names.forEach((nm, i) => {
    (groups[META.classes[nm]] = groups[META.classes[nm]] || []).push(i);
  });
  $("checkboxes").innerHTML = Object.keys(groups).sort().map(cls =>
    "<details><summary>" + cls + " (" + groups[cls].length + ")</summary>" +
    "<div class='chk'>" + groups[cls].map(i =>
      "<label><input type='checkbox' value='" + i + "'> " +
      META.names[i] + "</label>").join("") + "</div></details>").join("");
  document.querySelectorAll(".chk input[type=checkbox]").forEach(cb =>
    cb.addEventListener("change", () => {
      const i = parseInt(cb.value, 10);
      if (cb.checked) selected.add(i); else selected.delete(i);
      drawAll();
    }));
  drawStrip();
  try {
    const hr = await fetch("/api/history");
    if (hr.ok){ history = await hr.json(); renderHistory(); }
  } catch (e) { /* history is a convenience, never block the dashboard */ }
}
window.addEventListener("resize", () => { drawAll(); drawStrip(); });
init();
</script></body></html>
"""


# ------------------------------------------------------------------ server
STATE = {"net": None, "error": None, "data_files": []}


def load_state():
    pg_path, pg_tried = find_data_file("parsed_graph.json",
                                       "PHASE5_PARSED_GRAPH")
    tx_path, tx_tried = find_data_file("transmitters_417.json",
                                       "PHASE5_TRANSMITTERS")
    missing = []
    if pg_path is None:
        missing.append("Missing data file: parsed_graph.json\nLooked in:\n  "
                       + "\n  ".join(pg_tried))
    if tx_path is None:
        missing.append("Missing data file: transmitters_417.json\nLooked in:\n  "
                       + "\n  ".join(tx_tried))
    if missing:
        STATE["error"] = ("\n\n".join(missing) +
                          "\n\nPoint --data-dir at the dataset folder, or put "
                          "both files beside phase5_setup_dashboard.py "
                          "(or in ./data/, or set the env vars) and restart.")
        return
    STATE["net"] = Network(pg_path, tx_path)
    STATE["data_files"] = [os.path.abspath(pg_path),
                           os.path.abspath(tx_path)]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # keep the PyCharm console clean

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif self.path == "/api/history":
            recs = []
            if os.path.isdir(OUTDIR):
                for fn in sorted(os.listdir(OUTDIR), reverse=True):
                    if fn.startswith("run-") and fn.endswith(".json"):
                        try:
                            with open(os.path.join(OUTDIR, fn)) as f:
                                rec = json.load(f)
                            rec["saved_to"] = fn
                            recs.append(rec)
                        except Exception:
                            pass
            self._send(200, json.dumps(recs))
        elif self.path == "/api/meta":
            if STATE["error"]:
                self._send(500, json.dumps({"error": STATE["error"]}))
                return
            net = STATE["net"]
            self._send(200, json.dumps(dict(
                names=net.names, classes=net.classes,
                assumed=net.assumed, fb4y=net.fb4y,
                down=net.down, up=net.up,
                n_edges=int(np.count_nonzero(net.sub_w)),
                n_ach=len(net.ach_idx),
                data_files=STATE["data_files"],
                default_config=DEFAULT_CONFIG)))
        else:
            self._send(404, json.dumps({"error": "not found: " + self.path}))

    def do_POST(self):
        if self.path != "/api/run":
            self._send(404, json.dumps({"error": "not found: " + self.path}))
            return
        if STATE["error"]:
            self._send(500, json.dumps({"error": STATE["error"]}))
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = json.loads(self.rfile.read(length) or b"{}")
            save = True
            if isinstance(raw, dict) and "config" in raw:
                save = bool(raw.get("save", True))
                raw = raw["config"]
            cfg = sanitise_config(raw)
            result = execute_run(STATE["net"], cfg, save=save)
            self._send(200, json.dumps(result))
        except Exception as exc:  # surface, never hang the UI
            import traceback
            traceback.print_exc()
            self._send(500, json.dumps(
                {"error": f"{type(exc).__name__}: {exc}"}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default=os.environ.get("PHASE5_DATA_DIR"),
                    help="dataset folder containing parsed_graph.json "
                         "(e.g. hDeltaA_hDeltaH_hDeltaI_prepost3_merged_all "
                         "pipeline output); the script picks the required "
                         "files from it")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true",
                    help="do not open the browser (testing)")
    args = ap.parse_args(argv)
    global DATA_DIR
    DATA_DIR = args.data_dir
    load_state()
    if STATE["error"]:
        print(STATE["error"], file=sys.stderr)
        print("\nServing the error page anyway so the browser shows it.",
              file=sys.stderr)
    else:
        net = STATE["net"]
        print(f"network: {len(net.names)} neurons, "
              f"{int(np.count_nonzero(net.sub_w))} directed edges, "
              f"{len(net.ach_idx)} ACh readout neurons")
        for f in STATE["data_files"]:
            print(f"loaded: {f}")
    server = None
    port = args.port
    for _ in range(50):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            port += 1
    if server is None:
        print(f"could not bind a port near {args.port}", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{port}/"
    print(f"Phase 5 setup dashboard: {url}")
    print("Ctrl+C to stop. Run outputs -> output/ beside this script.")
    if not args.no_browser:
        threading.Timer(0.6, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
