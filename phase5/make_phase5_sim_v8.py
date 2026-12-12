#!/usr/bin/env python3
"""Phase 5 simulator v8 — the v7 protocol on the 417-neuron prepost3 dataset.

v8 (2026-12-10, Saul's decisions) changes the DATA and the
perturbation queue, not the protocol. The network is the full
417-neuron fine-grained dataset (hDeltaA/hDeltaH/hDeltaI NOI,
partners FB[45] + PF/NR + PFL[23], pre+post, >3 synapses;
6,926 directed pairs, 1,157 reciprocal). Declared adaptations:

  * TRANSMITTERS: transmitters_417.json labels all 417 instances
    (341 Codex aggregation, 67 family-match, 4 identity (FB4L DAN),
    2 literature (FB5H), 3 assumed-glutamate (FB4B, FB5K x2);
    per-entry provenance in transmitters_417.provenance.json).
    Monoamine instances number 65, 45 of them PFR_a/PFR_b dopamine
    ring neurons; they send no fast current and modulate b if
    recruited, but are NOT in the perturbation queue (below).
  * PERTURB QUEUE = the 4 FB4Y instances ONLY (Saul, 2026-12-10):
    FB4Y(EB/NO1)_L_1, _L_2, _R_1, _R_2, one by one, same 9 grid
    points x DELTA_B as v7. One representative episode run per
    FB4Y instance in the dashboard.
  * S computed in-script from the parsed pairs (same definitions:
    S_post = G x E_post over the 1,157 reciprocal pairs); no
    external resonator-pairs file.
  * DASHBOARD: v7 dashboard ported (sorting, colour-coded pairs
    table, spike-only raster, 14-entry MathML codex) plus
    "+ downstream" / "+ upstream" selection buttons (Saul,
    2026-12-10): add all postsynaptic targets / presynaptic
    sources of the current selection; repeatable for 2-hop
    expansion. Stored traces downsampled to 1 point / 4 ms,
    rounded to 0.1 mV, to keep the 417-neuron dashboard usable.
  * PCI GRID (Saul, 2026-12-10): a simulation-analogue
    Perturbational Complexity Index, one value per gain x drive
    grid point, shown in its own panel beside the regime map —
    deliberately the ONLY PCI number in the dashboard (no PCI
    column in the perturbation table: a second PCI number would
    need its relation to the grid explained). Perturbation = the
    existing FB5U pulse at 2000 ms in each real-W sweep run;
    readout = the 166 acetylcholine neurons only (the
    Bruno-facing readout: cholinergic recordings). Voltage
    binarised per neuron against its 500-2000 ms baseline
    (bin mean > baseline mean + k*SD, k = 2, 4 ms bins, response
    window 2000-3000 ms), Lempel-Ziv (LZ76) phrase count of the
    binary matrix flattened neuron-by-neuron, Casali-style
    normalisation by L*H/log2(L*H). Threshold/bin-width
    sensitivity (k in {1.5, 3}, bins {2, 8} ms) goes to the
    sweep CSV only. See codex entry [15].

Everything else — bump over hDeltaH columns C1-C8, sweep grid,
episode protocol, readouts (raw + activity-gated Spearman),
shuffled control, regime definitions, FB5U pulse — is v7 verbatim.

Paths (edit these lines, or set the env vars, to run elsewhere):
  PHASE5_PARSED_GRAPH  default: parsed_graph.json beside this script
  PHASE5_TRANSMITTERS  default: transmitters_417.json beside it
Outputs go to output/ beside this script. No absolute paths are
written into any output.

--- the v6 header, retained for provenance ---
Phase 5 simulator v6 — v5 with a vector bump input (hDeltaH).

Built 2026-12-07, from the design Saul settled the same evening (see
the v4 addendum in phase5-first-step-decision-sheet.md). v3 (see
make_phase5_sim_v3.py) swept gain x drive over the 12-neuron labelled
subgraph and found, in the partial band where the coherence readout
can discriminate, that S does not beat the shuffled control
(mean Spearman 0.12 real vs 0.15 shuffled over 9 partial points).
Saul's judgement: until the transmitter table covers the network,
the simulation is not comparable to the full 127-pair analysis, so
v4 widens the network and adds the monoamine mechanism. Three
changes from v3, everything else inherited:

  * DATA-DRIVEN NETWORK WITH A DECLARED DEFAULT. The simulated
    network is every neuron of the 62-neuron hDelta dataset that has
    a transmitter label, PLUS Saul's adopted default rule: any
    still-unlabelled neuron whose name starts with "FB" and whose
    name does not contain "DAN" is assigned glutamate and flagged
    ASSUMED (the great majority of FB neurons are glutamatergic;
    DAN-named neurons are dopaminergic by identity and are the
    carve-out). Explicit labels always win. hDeltaA/B unknowns stay
    excluded — there is no majority claim for them. With today's
    table: 12 labelled + 24 assumed = 36 simulated neurons, 26
    excluded, 58 of the 127 reciprocal pairs testable. Every output
    header carries this accounting, with the assumed names listed.

  * MONOAMINE -> b MODULATION (the point of v4). Saul's convention,
    of the same standing as glutamate-inhibitory / ACh-excitatory:
    dopamine, serotonin and octopamine neurons send NO fast current;
    instead they modulate their postsynaptic partners' recovery
    sensitivity b (the Gs -> cAMP -> HCN standard direction: tone
    raises b). Each neuron j carries a tone variable m_j: a leaky
    integral of the summed spike train of j's monoaminergic
    presynaptic partners (partners = neurons with a nonzero W edge
    into j; the tone is NOT weighted by |w|), time constant
    TAU_M = 250 ms, implemented as: each step m_j decays by
    exp(-dt / TAU_M), and each monoaminergic input spike that step
    adds TONE_Q = 1 / (20 Hz x TAU_M) = 0.2, so a steady 20 Hz
    total input rate gives m_j = 1 (m_j = r / 20 Hz for steady rate
    r). Neuron j integrates with b_j = 0.2 + DELTA_B * m_j, applied
    at every step. DELTA_B is a sweep axis {0, 0.03, 0.06}; at
    DELTA_B = 0 the monoamine neurons are inert downstream — the
    built-in control. The falsifiable content: with W held fixed,
    changing tone must move a target's f0 and damping together.

  * PERTURBATION = STIMULATE THE MONOAMINE NEURONS, ONE BY ONE
    (Saul's redesign, replacing the FB5U fast pulse as the headline
    perturbation — the locked network absorbed that pulse, and the
    biological input route into the FB runs through FB4Y anyway).
    An episode: 500 ms transient, 1000 ms baseline window, 1000 ms
    of extra drive (+10 current units) to ONE monoamine neuron,
    1000 ms recovery. Readout per episode: for each postsynaptic
    target of the perturbed neuron (self-loops excluded — the
    perturbed neuron's own shift is dominated by the applied drive,
    not by modulation), the f0 (dominant spectral peak of v) and the
    damping proxy (below) in the baseline window vs the stimulation
    window; the shifts (stim minus baseline) are reported per
    target, with the mean shift over NON-target neurons alongside.
    Episodes run on the v3 partial-band grid points crossed with
    DELTA_B in {0, 0.03, 0.06}.

DAMPING PROXY — PRECISE DEFINITION. The damping time of a voltage
window is the first lag tau at which the normalised autocorrelation
of the mean-centred trace falls below 1/e (~0.368), linearly
interpolated between samples; if it never falls below 1/e inside
the window, the window length is returned (right-censored); a
zero-variance window gives NaN. It is a decorrelation-time proxy
for damping, not a fitted decay constant.

MAIN SWEEP — UNCHANGED FROM v3, at DELTA_B = 0 (so the
fast-coupling-only S comparison stays clean and comparable to v3):
gain {10,20,30,60,100} x drive {2,4,6,10,16}, real + shuffled at
every point, same regime classification (silent: mean steady rate
< 1 Hz; locked: mean peak pair coherence >= 0.98; else partial),
headline = mean Spearman(S_post, coherence) over partial points,
real vs shuffled, per-pair standout fractions over partial points
(fallback to non-silent points, labelled, if there are none).

INPUT (tonic): INPUT_NEURONS below; None = every simulated neuron
whose name starts with "hDelta" (today: the six hDeltaH — the
PFR -> hDelta assumption, as v2/v3). PERTURB_NEURONS: None = every
simulated monoamine-class neuron (today: FB4Y(EB/NO1), FB5H).

Fast coupling, neurons, protocol per sweep run: as v3 — signed
coupling sign(transmitter of source) x |w| x gain (ACh +1, Glu -1,
GABA -1), RS Izhikevich parameters (0.02/0.2/-65/8) for every
neuron, dt 0.5 ms two-half-step, exponential synapses tau_syn
5 ms, 3000 ms runs, 500 ms transient discarded, steady window
500-2000 ms, FB5U pulse (+15, 10 ms) at 2000 ms. S and P never
enter the dynamics; W enters only as |w| (fast) and as the
edge-presence pattern for the tone.

Outputs (into output/ beside this script):
  * phase5-sim-v8-sweep.csv — one row per sweep grid point.
  * phase5-sim-v8-pairs.csv — per simulated reciprocal pair.
  * phase5-sim-v8-perturbations.csv — one row per episode x target,
    plus a NON-TARGET summary row per episode.
  * phase5-sim-v8-regime-map.png — gain x drive regime map.
  * phase5-sim-v8-dashboard.html — standalone dashboard.

Usage:  python3 make_phase5_sim_v4.py            (full run)
        python3 make_phase5_sim_v4.py --single   (one sweep point at
        DEFAULT_GAIN / DEFAULT_DRIVE, dashboard only, no episodes)

Paths: data files via EIGEN_RUN_DIR if set, else the repo-compare
copy on this VM; transmitters.json is looked for beside this script
first, then in the repo src/clustering/ copy, then in
~/workspace/your_files/. Outputs go to output/ beside this script.
No /home/hatch paths are written into any output.
"""

# ------------------------------------------------------------------ v5 --
# v5 (2026-12-08) = the v4 protocol unchanged, run on the completed
# Codex transmitter table (78 entries; 60/62 dataset neurons labelled,
# FB4B/FB5K under the flagged assumed-glutamate rule), so the network is
# all 62 neurons and all 127 reciprocal pairs are testable. Two declared
# choices: (1) INPUT stays the hDeltaH set, as it was in v2-v4 — the
# table now also labels hDeltaA/B, and widening INPUT to all hDelta is
# a protocol change left to Saul; (2) alongside the raw Spearman the
# sweep also reports an ACTIVITY-GATED Spearman (pairs where both
# neurons fire >= 1 Hz in the steady window), the readout fix for the
# quiescent-tie pathology diagnosed in v4. PERTURB = every monoamine
# neuron in the network, one by one, as in v4.
# -------------------------------------------------------------------------
# ------------------------------------------------------------------ v6 --
# v6 (2026-12-08) changes ONE thing against v5, at Saul's direction
# (one change at a time, bump before noise): the tonic input is no
# longer a flat vector. The six hDeltaH neurons are driven through a
# Gaussian BUMP profile over their index order (H1,H2,H3,H4,H7,H8):
# sigma = 1.5 positions, centred between H3 and H4, peak-normalised,
# weights ~ [0.25, 0.61, 0.95, 0.95, 0.61, 0.25]. "drive" in the sweep
# is now the PEAK drive; total input current is ~60% of v5's flat
# vector at the same drive value. Everything else — network, sweep
# grid, perturbation episodes, readouts (raw + activity-gated
# Spearman) — is identical to v5, so v5 is the flat-vector control.
# Declared simplifications: index order stands in for the unknown
# spatial (columnar) order of the hDeltaH arbors, and one fixed bump
# position is used (no bump sweep yet).
# -------------------------------------------------------------------------
import csv
import json
import math
import os
import re
import sys

import numpy as np

# --------------------------------------------------------------------- paths
HERE = os.path.dirname(os.path.abspath(__file__))
# PATH LINES (edit or set env vars to run on another host):
PARSED_GRAPH = os.environ.get(
    "PHASE5_PARSED_GRAPH", os.path.join(HERE, "parsed_graph.json"))
TRANSMITTERS = os.environ.get(
    "PHASE5_TRANSMITTERS", os.path.join(HERE, "transmitters_417.json"))
TX_SOURCE = "transmitters_417.json (417-instance table; provenance in " \
            "transmitters_417.provenance.json)"
OUTDIR = os.path.join(HERE, "output")

# --------------------------------------------------------------------- selections
# INPUT — the tonic drive population (on for the whole run). None =
# every simulated neuron whose name starts with "hDelta" (Saul's
# PFR -> hDelta assumption). Edit to a list of names to override.
INPUT_NEURONS = None
# PERTURB — the monoamine neurons stimulated one by one in the
# perturbation episodes. None = every simulated monoamine-class
# neuron. Edit to a list of names to override.
PERTURB_NEURONS = ["FB4Y(EB/NO1)_L_1", "FB4Y(EB/NO1)_L_2",
                   "FB4Y(EB/NO1)_R_1", "FB4Y(EB/NO1)_R_2"]  # Saul, 2026-12-10
# Saul's adopted default: an unlabelled neuron whose name starts
# with "FB" and does not contain "DAN" is assumed glutamatergic
# (flagged ASSUMED everywhere it is used). Explicit labels win.
ASSUME_FB_GLUTAMATE = True

# --------------------------------------------------------------------- frozen knobs
ALPHA = 1.0          # Phase 02 unification, as published
EPS = 0.1            # Phase 02 unification, as published
TAU_SYN = 5.0        # ms, synaptic-current decay
DT = 0.5             # ms integration step (half-step v update, as v2/v3)
RS = dict(a=0.02, b=0.2, c=-65.0, d=8.0)   # regular spiking, every neuron
B0 = RS["b"]         # baseline recovery sensitivity; b_j = B0 + DELTA_B * m_j
SIGN = {"acetylcholine": +1.0, "glutamate": -1.0, "gaba": -1.0}
MONO = {"dopamine", "serotonin", "octopamine"}   # no fast sign: they modulate b

# Monoamine tone (see module header for the normalisation).
TAU_M = 250.0                       # ms, tone time constant
TONE_Q = 1.0 / (20.0 * TAU_M / 1000.0)   # per-spike increment = 0.2
DELTA_BS = [0.0, 0.03, 0.06]        # sweep axis for the episodes

GAINS = [10.0, 20.0, 30.0, 60.0, 100.0]    # sweep axis: coupling gain
DRIVES = [2.0, 4.0, 6.0, 10.0, 16.0]       # sweep axis: input drive
DEFAULT_GAIN = 30.0    # for --single runs (the v2 operating point)
DEFAULT_DRIVE = 6.0    # for --single runs (the v2 operating point)

T_TOTAL = 3000.0     # ms, sweep runs
T_TRANSIENT = 500.0  # ms discarded
STEADY = (500.0, 2000.0)   # ms, spectra/coherence window
PULSE_T = 2000.0     # ms
PULSE_MS = 10.0      # ms
PULSE_I = 15.0       # extra current units, on top of the steady state
PULSE_PREFIX = "FB5U"   # v7: the pulse goes to every FB5U instance
PULSE_DECAY_EXTRA = "hDeltaH_07_C4_1"  # the instance pooled as hDeltaH7
PERT_WINDOW = (2000.0, 2300.0)  # ms, post-pulse spike-count window
BAND = (2.0, 80.0)   # Hz, spectral/coherence band
SANITY_T = 2000.0    # ms for the drive-0 sanity run

# Perturbation episodes: transient, baseline, stimulation, recovery.
EP_T = 3500.0
EP_BASE = (500.0, 1500.0)    # ms, baseline window
EP_STIM = (1500.0, 2500.0)   # ms, stimulation window
EP_EXTRA_I = 10.0            # extra current units to the perturbed neuron
# The v3 partial-band grid points (gain, drive).
EP_GRID = [(10.0, 6.0), (10.0, 10.0), (10.0, 16.0),
           (20.0, 4.0), (20.0, 6.0), (20.0, 10.0), (20.0, 16.0),
           (30.0, 4.0), (30.0, 10.0)]

LOCKED_COH = 0.98    # regime threshold: mean pair coherence >= -> locked
SILENT_HZ = 1.0      # regime threshold: mean rate < -> silent

# PCI grid (Saul, 2026-12-10; codex [15]): simulation-analogue
# Perturbational Complexity Index per sweep grid point, real W only.
# Perturbation = the FB5U pulse at PULSE_T; readout = ACh neurons
# only; binarise bin-mean voltage against the STEADY baseline.
PCI_K = 2.0                       # headline threshold, baseline SDs
PCI_BIN_MS = 4.0                  # headline time bin
PCI_RESP = (PULSE_T, T_TOTAL)     # response window: 2000-3000 ms
PCI_SENS = [(1.5, 4.0), (3.0, 4.0), (2.0, 2.0), (2.0, 8.0)]  # (k, bin) CSV only


# --------------------------------------------------------------------- data
def load_w():
    """Rebuild W and the reciprocal-pair S table from parsed pairs.

    w = s*tanh(alpha*ln(post_z/(pre_z+eps))), s = (pre_z+post_z)/2
    (Phase 02 rule). S_post = G x E_post over reciprocal pairs,
    G = sqrt(|w_ab|*|w_ba|), E_post = sqrt(post_z(a->b)*post_z(b->a)).
    Returns (neurons, idx, W, rp, max_err); rp["pairs"] records carry
    a, b, pair, w_ab, w_ba, G, E_post, S_post, S_post_rank.
    max_err cross-checks W against an independent vectorised rebuild.
    """
    pg = json.load(open(PARSED_GRAPH))
    neurons = [n["neuron_id"] for n in pg["neurons"]]
    idx = {n: i for i, n in enumerate(neurons)}
    n = len(neurons)
    W = np.zeros((n, n))  # W[to, from]
    zmap = {}
    for p in pg["pairs"]:
        pre, post = p["pre_z"], p["post_z"]
        s_ = (abs(pre) + abs(post)) / 2.0
        w = s_ * math.tanh(ALPHA * math.log(post / (pre + EPS)))
        W[idx[p["target"]], idx[p["source"]]] = w
        zmap[(p["source"], p["target"])] = (pre, post, w)
    # independent rebuild check (vectorised over the pair list)
    src = np.array([idx[p["source"]] for p in pg["pairs"]])
    dst = np.array([idx[p["target"]] for p in pg["pairs"]])
    pre = np.array([p["pre_z"] for p in pg["pairs"]])
    post = np.array([p["post_z"] for p in pg["pairs"]])
    wv = (np.abs(pre) + np.abs(post)) / 2.0 * np.tanh(
        ALPHA * np.log(post / (pre + EPS)))
    max_err = float(np.max(np.abs(W[dst, src] - wv))) if len(wv) else 0.0
    pair_recs = []
    seen = set()
    for (a, b), (pre_ab, post_ab, w_ab) in zmap.items():
        if (b, a) in zmap and (b, a) not in seen:
            seen.add((a, b))
            pre_ba, post_ba, w_ba = zmap[(b, a)]
            G = math.sqrt(abs(w_ab) * abs(w_ba))
            E = math.sqrt(post_ab * post_ba)
            pair_recs.append(dict(a=a, b=b, pair=f"{a} <-> {b}",
                                  w_ab=w_ab, w_ba=w_ba, G=G, E_post=E,
                                  S_post=G * E))
    pair_recs.sort(key=lambda r: -r["S_post"])
    for rank, r in enumerate(pair_recs, 1):
        r["S_post_rank"] = rank
    return neurons, idx, W, {"pairs": pair_recs}, max_err


def build_network(neurons, idx, W):
    """The v4 simulated network: labelled + assumed-glutamate FB neurons.

    Returns (names, classes, provenance, excluded, sub_w, C, mono_in):
      names      simulated neurons, in dataset order;
      classes    name -> transmitter (effective, after the default rule);
      provenance name -> "labelled" | "assumed";
      excluded   dataset neurons not simulated;
      sub_w      W restricted to the simulated neurons [to, from];
      C          fast coupling sign(tx of source) * |w| (monoamine -> 0);
      mono_in    binary [to, from]: 1 where `from` is monoamine-class
                 and sub_w[to, from] != 0 (drives the tone, unweighted).
    """
    tx = json.load(open(TRANSMITTERS))
    classes, provenance = {}, {}
    for n in neurons:
        if n in tx:
            classes[n] = tx[n]
            provenance[n] = "labelled"
        elif ASSUME_FB_GLUTAMATE and n.startswith("FB") and "DAN" not in n:
            classes[n] = "glutamate"
            provenance[n] = "assumed"
    names = [n for n in neurons if n in classes]
    excluded = [n for n in neurons if n not in classes]
    li = [idx[n] for n in names]
    sub_w = W[np.ix_(li, li)]
    C = np.zeros_like(sub_w)
    mono_in = np.zeros_like(sub_w)
    for j, name in enumerate(names):
        sgn = SIGN.get(classes[name], 0.0)
        C[:, j] = sgn * np.abs(sub_w[:, j])
        if classes[name] in MONO:
            mono_in[:, j] = (sub_w[:, j] != 0.0).astype(float)
    return names, classes, provenance, excluded, sub_w, C, mono_in


def shuffled_coupling(C, seed=7):
    """v1/v2/v3's control: same coupling values, wiring randomised."""
    rng = np.random.default_rng(seed)
    mask = ~np.eye(C.shape[0], dtype=bool)
    out = np.zeros_like(C)
    out[mask] = rng.permutation(C[mask])
    return out


# --------------------------------------------------------------------- simulator
def run_network(C, gain, drive, driven_idx, delta_b=0.0, mono_in=None,
                pulse_idx=None, extra_idx=None, extra_window=None,
                extra_I=0.0, T=T_TOTAL, want_tone=False, drive_weights=None):
    """One Izhikevich run of the v4 network.

    drive: constant current applied to driven_idx for the whole run.
    pulse: at PULSE_T, PULSE_I extra current for PULSE_MS on pulse_idx
    (the v3 sweep protocol). extra: extra_I extra current on extra_idx
    during extra_window (the v4 perturbation episodes). delta_b and
    mono_in implement the monoamine -> b modulation: neuron j
    integrates with b_j = B0 + delta_b * m_j, m_j the leaky tone
    integral described in the module header (tracked whenever mono_in
    is given, whatever delta_b is, so the DELTA_B = 0 control can
    report the tone it ignored).
    Returns (spike times per neuron [ms], v trace [n, steps],
    m trace [n, steps] or None).
    """
    n = C.shape[0]
    steps = int(T / DT)
    v = np.full(n, -65.0)
    u = np.full(n, B0 * -65.0)
    i_syn = np.zeros(n)
    decay = math.exp(-DT / TAU_SYN)
    m = np.zeros(n)
    m_decay = math.exp(-DT / TAU_M)
    m_trace = np.zeros((n, steps)) if want_tone else None
    spikes = [[] for _ in range(n)]
    v_trace = np.zeros((n, steps))
    pulse_steps = (int(PULSE_T / DT), int((PULSE_T + PULSE_MS) / DT))
    extra_steps = None
    if extra_idx is not None and extra_window is not None:
        extra_steps = (int(extra_window[0] / DT), int(extra_window[1] / DT))
    for t in range(steps):
        i_ext = np.zeros(n)
        if driven_idx:
            i_ext[driven_idx] = (drive if drive_weights is None
                                 else drive * drive_weights)
        if pulse_idx is not None and pulse_steps[0] <= t < pulse_steps[1]:
            i_ext[pulse_idx] += PULSE_I
        if extra_steps is not None and extra_steps[0] <= t < extra_steps[1]:
            i_ext[extra_idx] += extra_I
        b_vec = B0 + delta_b * m
        i_tot = i_ext + gain * i_syn
        # two half-steps for v (Izhikevich's reference scheme at dt 0.5-1)
        for _ in range(2):
            v = v + 0.5 * DT * (0.04 * v * v + 5.0 * v + 140.0 - u + i_tot)
        u = u + DT * RS["a"] * (b_vec * v - u)
        fired = v >= 30.0
        if np.any(fired):
            for j in np.where(fired)[0]:
                spikes[j].append(t * DT)
            i_syn = i_syn + C[:, fired].sum(axis=1)
            v[fired] = RS["c"]
            u[fired] = u[fired] + RS["d"]
            if mono_in is not None:
                m = m + mono_in[:, fired].sum(axis=1) * TONE_Q
        if mono_in is not None:
            m = m * m_decay
        i_syn = i_syn * decay
        v_trace[:, t] = v
        if want_tone:
            m_trace[:, t] = m
    return [np.array(s) for s in spikes], v_trace, m_trace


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


def nanmean_safe(x):
    """Mean of the finite values of x; NaN if there are none."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.mean(x)) if len(x) else float("nan")


def sfmt(x, nd=2):
    """Signed fmt: '+1.23' / '-1.23', '—' for NaN."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:+.{nd}f}"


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


def autocorr_decay(x, dt=DT):
    """Damping proxy: autocorrelation decay time (ms) of a voltage window.

    Definition (also in the module header): mean-centre the window,
    compute its autocorrelation by FFT, normalise by the zero-lag
    value; the decay time is the first lag at which the normalised
    autocorrelation falls below 1/e, linearly interpolated between
    samples. If it never falls below 1/e inside the window, return
    the window length (right-censored). Zero-variance window -> NaN.
    """
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    n = len(x)
    if n == 0 or float(np.dot(x, x)) <= 0.0:
        return float("nan")
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    X = np.fft.rfft(x, nfft)
    acf = np.fft.irfft(X * np.conj(X), nfft)[:n]
    acf = acf / acf[0]
    below = np.where(acf < 1.0 / math.e)[0]
    if len(below) == 0:
        return float(n * dt)
    k = int(below[0])
    if k == 0:
        return 0.0
    y0, y1 = float(acf[k - 1]), float(acf[k])
    frac = (y0 - 1.0 / math.e) / (y0 - y1) if y1 != y0 else 0.0
    return float((k - 1 + frac) * dt)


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


def pair_coherences(v_trace, pair_ij, s0, s1, nperseg=512):
    """Peak BAND coherence for many pairs; identical Welch math to
    welch_coherence/pair_coherence, with per-neuron segment spectra
    computed once (417 neurons x 1,157 pairs makes the naive loop
    the bottleneck). Returns (coh array, coh_freq array)."""
    x = v_trace[:, s0:s1]
    win = np.hanning(nperseg)
    step = nperseg // 2
    starts = list(range(0, x.shape[1] - nperseg + 1, step))
    # X[neuron, segment, freq]
    segs = np.stack([x[:, s:s + nperseg] for s in starts], axis=1)
    segs = (segs - segs.mean(axis=2, keepdims=True)) * win
    X = np.fft.rfft(segs, axis=2)
    Pxx = np.sum(np.abs(X) ** 2, axis=1)          # [neuron, freq]
    freqs = np.fft.rfftfreq(nperseg, d=DT / 1000.0)
    band = (freqs >= BAND[0]) & (freqs <= BAND[1])
    coh = np.empty(len(pair_ij)); coh_freq = np.empty(len(pair_ij))
    for k, (i, j) in enumerate(pair_ij):
        Pxy = np.sum(X[i] * np.conj(X[j]), axis=0)
        denom = Pxx[i] * Pxx[j]
        c = np.where(denom > 0,
                     np.abs(Pxy) ** 2 / np.maximum(denom, 1e-300), 0.0)
        kk = int(np.argmax(np.where(band, c, -np.inf)))
        coh[k] = c[kk]; coh_freq[k] = freqs[kk]
    return coh, coh_freq


def envelope_decay(v_trace_row):
    """1/e decay time of the post-pulse voltage-response envelope (as v3)."""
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
                want_trace=False, drive_weights=None):
    """One sweep run at DELTA_B = 0 (v3 readouts, v4 network).

    Returns a dict: rates, f0s, net_f0, mean_rate, coh (per pair),
    coh_freq (per pair), pert (FB5U pulse readouts). With want_trace,
    also spikes and v_trace.
    """
    spikes, v_trace, _ = run_network(C, gain, drive, driven_idx,
                                     delta_b=0.0, pulse_idx=pulse_idx,
                                     drive_weights=drive_weights)
    s0, s1 = int(STEADY[0] / DT), int(STEADY[1] / DT)
    rates = np.array([window_rate(s, *STEADY) for s in spikes])
    f0s = []
    for i in range(C.shape[0]):
        f0, _ = dominant_peak(v_trace[i, s0:s1])
        f0s.append(f0)
    finite_f0 = [f for f in f0s if not math.isnan(f)]
    net_f0 = float(np.median(finite_f0)) if finite_f0 else float("nan")
    coh, coh_freq = pair_coherences(v_trace, pair_ij, s0, s1)
    if float(np.sum(rates)) == 0.0:
        # No spikes in the steady window: no rhythm to rank (as v3, the
        # traces are DC settling; coherence/f0 are undefined, not 1.0).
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
    for target in [n for n in li if n.startswith(PULSE_PREFIX)] + \
                  [PULSE_DECAY_EXTRA]:
        if target in li:
            dec[target] = envelope_decay(v_trace[li[target]])
    out = dict(rates=rates, f0s=f0s, net_f0=net_f0,
               mean_rate=float(np.mean(rates)),
               coh=np.array(coh), coh_freq=np.array(coh_freq),
               pert=dict(max_abs_excess=float(np.max(np.abs(excess))),
                         fb5u_excess=float(np.mean([excess[li[n]] for n in li
                                      if n.startswith(PULSE_PREFIX)])),
                         decay=dec))
    if want_trace:
        out["spikes"] = spikes
        out["v_trace"] = v_trace
    return out


def run_episode(C, mono_in, gain, drive, driven_idx, pert_idx,
                delta_b, want_trace=False, drive_weights=None):
    """One perturbation episode: stimulate monoamine neuron pert_idx.

    Protocol: EP_T total; baseline window EP_BASE, extra drive
    EP_EXTRA_I on pert_idx during EP_STIM, then recovery. Returns
    per-neuron f0 and damping in both windows, the mean tone trace
    level, and (with want_trace) spikes / v / m traces.
    """
    spikes, v_trace, m_trace = run_network(
        C, gain, drive, driven_idx, delta_b=delta_b, mono_in=mono_in,
        extra_idx=pert_idx, extra_window=EP_STIM, extra_I=EP_EXTRA_I,
        T=EP_T, want_tone=True, drive_weights=drive_weights)
    b0, b1 = int(EP_BASE[0] / DT), int(EP_BASE[1] / DT)
    s0, s1 = int(EP_STIM[0] / DT), int(EP_STIM[1] / DT)
    n = C.shape[0]
    f0_base, f0_stim, damp_base, damp_stim = [], [], [], []
    for i in range(n):
        f0_base.append(dominant_peak(v_trace[i, b0:b1])[0])
        f0_stim.append(dominant_peak(v_trace[i, s0:s1])[0])
        damp_base.append(autocorr_decay(v_trace[i, b0:b1]))
        damp_stim.append(autocorr_decay(v_trace[i, s0:s1]))
    out = dict(f0_base=np.array(f0_base), f0_stim=np.array(f0_stim),
               damp_base=np.array(damp_base), damp_stim=np.array(damp_stim),
               tone_stim=float(np.mean(m_trace[:, s0:s1])),
               tone_neuron_stim=np.mean(m_trace[:, s0:s1], axis=1),
               pert_rate=window_rate(spikes[pert_idx], *EP_STIM),
               pert_rate_base=window_rate(spikes[pert_idx], *EP_BASE))
    if want_trace:
        out["spikes"] = spikes
        out["v_trace"] = v_trace
        out["m_trace"] = m_trace
    return out


def classify_regime(mean_rate, mean_coh):
    """Regime of a grid point, from its REAL-W run (see module header)."""
    if mean_rate < SILENT_HZ:
        return "silent"
    if mean_coh >= LOCKED_COH:
        return "locked"
    return "partial"


# --------------------------------------------------------------------- PCI
def lz76_complexity(s):
    """LZ76 phrase count of a bytes object of 0/1 values (Kaspar &
    Schuster parsing): scan left to right; the current phrase ends
    at the first point where it no longer occurs in the prefix
    before its last symbol. Implemented with a suffix automaton
    over the whole string plus each state's minimum occurrence
    end-position: phrase Q = s[start:i+1] occurs in s[:i] iff the
    automaton has a transition for Q and that state's earliest
    occurrence ends at or before i-1. O(len(s)); the naive
    re-walk is far too slow on near-silent (mostly-zero) matrices,
    where phrases run to thousands of bits. Verified against the
    brute-force substring search on random and structured strings
    (2026-12-10)."""
    nxt = [{}]           # transitions per state
    link = [-1]          # suffix link
    length = [0]         # longest string of the state
    min_end = [10 ** 9]  # earliest occurrence end-position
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
    # Propagate min_end over suffix links, longest states first.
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


def pci_from_trace(v_trace, ach_idx, k=PCI_K, bin_ms=PCI_BIN_MS):
    """Simulation-analogue PCI of one sweep run (codex [15]).

    Readout: the ACh neurons' voltage traces. Baseline = STEADY
    window (500-2000 ms), response = PCI_RESP (2000-3000 ms, from
    the FB5U pulse onset to run end). Both windows are cut into
    bin_ms bins; a neuron is ACTIVE in a response bin when its
    bin-mean voltage exceeds its baseline bin-mean mean + k times
    its baseline bin-mean SD (population SD over baseline bins).
    The binary matrix is flattened neuron-by-neuron (each neuron's
    binary time series concatenated), LZ76 phrase count c, Casali
    normalisation PCI = c / c_max with c_max = L*H/log2(L*H),
    L = total bits, H = binary entropy of the matrix density.
    Density 0 or 1 (or L*H <= 1) -> PCI 0.
    Returns (pci, density)."""
    spb = int(bin_ms / DT)
    base = v_trace[ach_idx][:, int(STEADY[0] / DT):int(STEADY[1] / DT)]
    resp = v_trace[ach_idx][:, int(PCI_RESP[0] / DT):int(PCI_RESP[1] / DT)]
    # Trim each window to whole bins (the 1500 ms baseline leaves a
    # 4 ms remainder at 8 ms bins; headline 4 ms bins divide exactly).
    base = base[:, :base.shape[1] // spb * spb]
    resp = resp[:, :resp.shape[1] // spb * spb]
    bb = base.reshape(len(ach_idx), -1, spb).mean(axis=2)
    rb = resp.reshape(len(ach_idx), -1, spb).mean(axis=2)
    mu = bb.mean(axis=1, keepdims=True)
    sd = bb.std(axis=1, keepdims=True)
    binary = rb > mu + k * sd
    density = float(binary.mean())
    L = binary.size
    if density <= 0.0 or density >= 1.0:
        return 0.0, density
    H = (-density * math.log2(density)
         - (1.0 - density) * math.log2(1.0 - density))
    if L * H <= 1.0:
        return 0.0, density
    bits = binary.astype(np.uint8).tobytes()  # row-major: neuron-by-neuron
    c = lz76_complexity(bits)
    c_max = L * H / math.log2(L * H)
    return c / c_max, density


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


def make_regime_map(grid, path, input_names, n_sim, n_pairs):
    """grid: dict (gain, drive) -> sweep-row dict. Dark-style heatmap."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.colors import ListedColormap
    gains = sorted({g for (g, d) in grid})
    drives = sorted({d for (g, d) in grid})
    codes = {"silent": 0, "partial": 1, "locked": 2}
    cmap = ListedColormap([REGIME_COLORS["silent"], REGIME_COLORS["partial"],
                           REGIME_COLORS["locked"]])
    M = np.zeros((len(gains), len(drives)))
    for gi, g in enumerate(gains):
        for di, d in enumerate(drives):
            M[gi, di] = codes[grid[(g, d)]["regime"]]
    fig, ax = plt.subplots(figsize=(10.5, 6.6), dpi=150)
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
    ax.set_xlabel("input drive (current units, to the INPUT selection)",
                  color=INK)
    ax.set_ylabel("coupling gain γ (× |w|)", color=INK)
    ax.set_title("Phase 5 sim v8 — regime map (Δb = 0)\n"
                 f"input selection: {', '.join(input_names)} (tonic drive)\n"
                 f"network: {n_sim} neurons simulated (the full 417 set), "
                 f"{n_pairs} reciprocal pairs\n"
                 "cell text: regime + Spearman(S_post, coherence), real W",
                 color=INK, fontsize=12.5, fontweight="bold")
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
               "dopamine": "dopamine (monoamine → b modulation; no fast coupling)",
               "serotonin": "serotonin (monoamine → b modulation; no fast coupling)",
               "octopamine": "octopamine (monoamine → b modulation; no fast coupling)"}

# --------------------------------------------------------------------- codex
# The computational codex rendered at the bottom of the dashboard
# (Saul's request, 2026-12-10): every equation behind the displayed
# numbers, numbered, with footnote markers [n] in the block and
# column headers jumping to the defining entry. Entries are
# (short title, [equation MathML, one per line], gloss HTML);
# fn(*ns) renders markers.
# Keep this in step with the code: if a definition changes, its
# codex entry changes with it.
CODEX = [
    ("Unified weight w (Phase 02)",
     ["<math><mrow><mi>w</mi><mo>=</mo><mi>s</mi><mo>·</mo>"
      "<mi>tanh</mi><mo>(</mo><mi>α</mi><mo>·</mo><mi>ln</mi>"
      "<mfrac><msub><mtext>post</mtext><mi>z</mi></msub>"
      "<mrow><msub><mtext>pre</mtext><mi>z</mi></msub><mo>+</mo>"
      "<mi>ε</mi></mrow></mfrac><mo>)</mo></mrow></math>",
      "<math><mrow><mi>s</mi><mo>=</mo><mfrac><mrow>"
      "<msub><mtext>pre</mtext><mi>z</mi></msub><mo>+</mo>"
      "<msub><mtext>post</mtext><mi>z</mi></msub></mrow><mn>2</mn>"
      "</mfrac></mrow></math>",
      "<math><mrow><mi>α</mi><mo>=</mo><mn>1</mn><mo>,</mo>"
      "<mtext>&nbsp;&nbsp;</mtext><mi>ε</mi><mo>=</mo><mn>0.1</mn>"
      "</mrow></math>"],
     "One signed number per directed connection, built from the two "
     "FlyBrainLab prominence scores (pre_z, post_z). The sign says "
     "which side's z is larger — pre- vs post-dominance — NOT "
     "excitation vs inhibition. |w| feeds the coupling [4] and "
     "G [2]."),
    ("Resonator score S_post",
     ["<math><mrow><mi>G</mi><mo>=</mo><msqrt><mrow><mo>|</mo>"
      "<msub><mi>w</mi><mtext>ab</mtext></msub><mo>|</mo><mo>·</mo>"
      "<mo>|</mo><msub><mi>w</mi><mtext>ba</mtext></msub><mo>|</mo>"
      "</mrow></msqrt></mrow></math>",
      "<math><mrow><msub><mi>E</mi><mtext>post</mtext></msub><mo>=</mo>"
      "<msqrt><mrow><msub><mtext>post</mtext><mi>z</mi></msub>"
      "<mo>(</mo><mi>a</mi><mo>→</mo><mi>b</mi><mo>)</mo><mo>·</mo>"
      "<msub><mtext>post</mtext><mi>z</mi></msub>"
      "<mo>(</mo><mi>b</mi><mo>→</mo><mi>a</mi><mo>)</mo>"
      "</mrow></msqrt></mrow></math>",
      "<math><mrow><msub><mi>S</mi><mtext>post</mtext></msub><mo>=</mo>"
      "<mi>G</mi><mo>·</mo><msub><mi>E</mi><mtext>post</mtext></msub>"
      "</mrow></math>"],
     "Defined only for reciprocal pairs (a→b and b→a both present). "
     "S rank is the pair's position when all 1,157 reciprocal pairs "
     "are ordered by S_post (1 = highest). S is the hypothesis "
     "under test: it never enters the dynamics and is only compared "
     "against the simulated coherence afterwards [9]."),
    ("Neuron equations (Izhikevich, regular-spiking)",
     ["<math><mrow><mfrac><mrow><mi>d</mi><mi>v</mi></mrow>"
      "<mrow><mi>d</mi><mi>t</mi></mrow></mfrac><mo>=</mo>"
      "<mn>0.04</mn><msup><mi>v</mi><mn>2</mn></msup><mo>+</mo>"
      "<mn>5</mn><mi>v</mi><mo>+</mo><mn>140</mn><mo>−</mo><mi>u</mi>"
      "<mo>+</mo><mi>I</mi></mrow></math>",
      "<math><mrow><mfrac><mrow><mi>d</mi><mi>u</mi></mrow>"
      "<mrow><mi>d</mi><mi>t</mi></mrow></mfrac><mo>=</mo>"
      "<mi>a</mi><mo>(</mo><mi>b</mi><mi>v</mi><mo>−</mo><mi>u</mi>"
      "<mo>)</mo></mrow></math>",
      "<math><mrow><mi>v</mi><mo>≥</mo><mn>30</mn><mo>⇒</mo>"
      "<mi>v</mi><mo>←</mo><mi>c</mi><mo>,</mo>"
      "<mtext>&nbsp;&nbsp;</mtext><mi>u</mi><mo>←</mo><mi>u</mi>"
      "<mo>+</mo><mi>d</mi></mrow></math>",
      "<math><mrow><mi>a</mi><mo>=</mo><mn>0.02</mn><mo>,</mo>"
      "<mtext>&nbsp;</mtext><mi>b</mi><mo>=</mo><mn>0.2</mn><mo>,</mo>"
      "<mtext>&nbsp;</mtext><mi>c</mi><mo>=</mo><mo>−</mo><mn>65</mn>"
      "<mo>,</mo><mtext>&nbsp;</mtext><mi>d</mi><mo>=</mo><mn>8</mn>"
      "<mo>;</mo><mtext>&nbsp;&nbsp;dt&nbsp;=&nbsp;0.5&nbsp;ms</mtext>"
      "</mrow></math>"],
     "v is voltage, u the recovery variable (the brake: u is pulled "
     "toward b·v and subtracts from v's growth). Regular-spiking "
     "parameters make every neuron an integrator by design — no "
     "neuron rings on its own, so any resonance is loop-born. "
     "I is the total input current: bump drive [5] plus synaptic "
     "current [4]."),
    ("Fast coupling",
     ["<math><mrow><mi>C</mi><mo>[</mo><mtext>to,&nbsp;from</mtext>"
      "<mo>]</mo><mo>=</mo>"
      "<mtext>sign(transmitter&nbsp;of&nbsp;source)</mtext><mo>·</mo>"
      "<mo>|</mo><mi>w</mi><mo>|</mo></mrow></math>",
      "<math><mrow><mtext>ACh&nbsp;</mtext><mo>+</mo><mn>1</mn><mo>,</mo>"
      "<mtext>&nbsp;Glu&nbsp;</mtext><mo>−</mo><mn>1</mn><mo>,</mo>"
      "<mtext>&nbsp;GABA&nbsp;</mtext><mo>−</mo><mn>1</mn><mo>,</mo>"
      "<mtext>&nbsp;monoamine&nbsp;</mtext><mn>0</mn></mrow></math>",
      "<math><mrow><mtext>spike:&nbsp;</mtext>"
      "<msub><mi>I</mi><mtext>syn</mtext></msub><mo>+=</mo><mi>γ</mi>"
      "<mo>·</mo><mi>C</mi><mo>[</mo><mtext>to,&nbsp;from</mtext>"
      "<mo>]</mo><mo>,</mo>"
      "<mtext>&nbsp;decay&nbsp;</mtext>"
      "<msup><mi>e</mi><mrow><mo>−</mo><mi>t</mi><mo>/</mo>"
      "<msub><mi>τ</mi><mtext>syn</mtext></msub></mrow></msup>"
      "<mo>,</mo><mtext>&nbsp;</mtext>"
      "<msub><mi>τ</mi><mtext>syn</mtext></msub><mo>=</mo><mn>5</mn>"
      "<mtext>&nbsp;ms</mtext></mrow></math>",
      "<math><mrow><mi>γ</mi><mo>∈</mo><mo>{</mo><mn>10</mn><mo>,</mo>"
      "<mn>20</mn><mo>,</mo><mn>30</mn><mo>,</mo><mn>60</mn><mo>,</mo>"
      "<mn>100</mn><mo>}</mo><mtext>&nbsp;(sweep&nbsp;axis)</mtext>"
      "</mrow></math>"],
     "The sign of a synapse comes from the source's transmitter "
     "class, never from the sign of w [1]. γ converts the "
     "dimensionless w into current units; it is declared and swept "
     "because the Phase 02 rule discarded the absolute synaptic "
     "scale. Monoamine neurons have no fast coupling at all — "
     "they act through [6]."),
    ("Bump input (tonic drive)",
     ["<math><mrow><msub><mi>I</mi><mi>i</mi></msub><mo>=</mo>"
      "<mtext>drive</mtext><mo>·</mo>"
      "<mfrac><mrow><mi>exp</mi><mo>(</mo><mo>−</mo>"
      "<msup><mrow><mo>(</mo><msub><mtext>col</mtext><mi>i</mi></msub>"
      "<mo>−</mo><mtext>centre</mtext><mo>)</mo></mrow><mn>2</mn></msup>"
      "<mo>/</mo><mo>(</mo><mn>2</mn><msup><mi>σ</mi><mn>2</mn></msup>"
      "<mo>)</mo><mo>)</mo></mrow><mtext>peak</mtext></mfrac>"
      "</mrow></math>",
      "<math><mrow><mi>σ</mi><mo>=</mo><mn>1.5</mn>"
      "<mtext>&nbsp;columns;&nbsp;centre&nbsp;between&nbsp;C4&nbsp;"
      "and&nbsp;C5</mtext></mrow></math>",
      "<math><mrow><mtext>weights&nbsp;[0.07,&nbsp;0.26,&nbsp;0.64,"
      "&nbsp;1.00,&nbsp;1.00,&nbsp;0.64,&nbsp;0.26,&nbsp;0.07]"
      "&nbsp;over&nbsp;C1–C8</mtext></mrow></math>",
      "<math><mrow><mtext>drive</mtext><mo>∈</mo><mo>{</mo><mn>2</mn>"
      "<mo>,</mo><mn>4</mn><mo>,</mo><mn>6</mn><mo>,</mo><mn>10</mn>"
      "<mo>,</mo><mn>16</mn><mo>}</mo>"
      "<mtext>&nbsp;(peak&nbsp;current)</mtext></mrow></math>"],
     "Constant current into the eight hDeltaH neurons for the whole "
     "run, shaped as a Gaussian bump over their true column order. "
     "The sweep's drive value is the PEAK current (an isolated "
     "neuron's rheobase is I ≈ 4, so drive 4 is threshold at the "
     "bump centre). One fixed bump position; no other neuron "
     "receives tonic drive."),
    ("Monoamine tone and b modulation",
     ["<math><mrow><msub><mi>m</mi><mi>j</mi></msub><mo>:</mo>"
      "<mtext>&nbsp;leaky&nbsp;integral,&nbsp;</mtext>"
      "<msub><mi>τ</mi><mi>m</mi></msub><mo>=</mo><mn>250</mn>"
      "<mtext>&nbsp;ms,&nbsp;</mtext><mo>+</mo><mn>0.2</mn>"
      "<mtext>&nbsp;per&nbsp;monoaminergic&nbsp;input&nbsp;spike</mtext>"
      "</mrow></math>",
      "<math><mrow><mtext>steady&nbsp;20&nbsp;Hz&nbsp;input</mtext>"
      "<mo>⇒</mo><msub><mi>m</mi><mi>j</mi></msub><mo>=</mo><mn>1</mn>"
      "</mrow></math>",
      "<math><mrow><msub><mi>b</mi><mi>j</mi></msub><mo>=</mo>"
      "<msub><mi>b</mi><mn>0</mn></msub><mo>+</mo><mi>Δ</mi><mi>b</mi>"
      "<mo>·</mo><msub><mi>m</mi><mi>j</mi></msub></mrow></math>",
      "<math><mrow><msub><mi>b</mi><mn>0</mn></msub><mo>=</mo>"
      "<mn>0.2</mn><mo>,</mo><mtext>&nbsp;&nbsp;</mtext>"
      "<mi>Δ</mi><mi>b</mi><mo>∈</mo><mo>{</mo><mn>0</mn><mo>,</mo>"
      "<mn>0.03</mn><mo>,</mo><mn>0.06</mn><mo>}</mo></mrow></math>"],
     "The declared monoamine convention: dopamine / serotonin / "
     "octopamine neurons send no fast current [4]; instead their "
     "activity builds a slow tone in each target that re-tunes "
     "the target's brake sensitivity b [3]. Δb = 0 is the inert "
     "control — same stimulation, no downstream effect. The "
     "prediction being read out: f0 [12] and damping [13] move "
     "together while the tone is up."),
    ("Firing rate and the activity gate",
     ["<math><mrow><mtext>rate</mtext><mo>=</mo>"
      "<mfrac><mtext>spikes&nbsp;in&nbsp;window</mtext>"
      "<mtext>window&nbsp;length</mtext></mfrac>"
      "<mtext>&nbsp;(Hz);&nbsp;steady&nbsp;window&nbsp;"
      "500–2000&nbsp;ms</mtext></mrow></math>",
      "<math><mrow><mtext>gate:&nbsp;</mtext>"
      "<msub><mtext>rate</mtext><mi>A</mi></msub><mo>≥</mo><mn>1</mn>"
      "<mtext>&nbsp;Hz&nbsp;and&nbsp;</mtext>"
      "<msub><mtext>rate</mtext><mi>B</mi></msub><mo>≥</mo><mn>1</mn>"
      "<mtext>&nbsp;Hz</mtext></mrow></math>"],
     "Rate A / rate B are each neuron's mean rate over the partial "
     "grid points [11]. The gate exists because coherence [8] "
     "between two quiet traces reads ≈ 1.000 without any synchrony "
     "— pairs that never pass are marked (silent) and get no rank."),
    ("Coherence (per pair)",
     ["<math><mrow><msub><mi>C</mi><mtext>xy</mtext></msub>"
      "<mo>(</mo><mi>f</mi><mo>)</mo><mo>=</mo>"
      "<mfrac><msup><mrow><mo>|</mo>"
      "<msub><mi>P</mi><mtext>xy</mtext></msub><mo>(</mo><mi>f</mi>"
      "<mo>)</mo><mo>|</mo></mrow><mn>2</mn></msup>"
      "<mrow><msub><mi>P</mi><mtext>xx</mtext></msub><mo>(</mo>"
      "<mi>f</mi><mo>)</mo><mo>·</mo>"
      "<msub><mi>P</mi><mtext>yy</mtext></msub><mo>(</mo><mi>f</mi>"
      "<mo>)</mo></mrow></mfrac>"
      "<mtext>&nbsp;(Welch)</mtext></mrow></math>",
      "<math><mrow><mtext>pair&nbsp;value</mtext><mo>=</mo>"
      "<munder><mi>max</mi><mrow><mn>2</mn><mo>≤</mo><mi>f</mi>"
      "<mo>≤</mo><mn>80</mn><mtext>&nbsp;Hz</mtext></mrow></munder>"
      "<msub><mi>C</mi><mtext>xy</mtext></msub><mo>(</mo><mi>f</mi>"
      "<mo>)</mo></mrow></math>",
      "<math><mrow><mtext>512-sample&nbsp;(256&nbsp;ms)&nbsp;Hann"
      "&nbsp;segments,&nbsp;50%&nbsp;overlap,&nbsp;steady&nbsp;"
      "window</mtext></mrow></math>",
      "<math><mrow><mtext>mean&nbsp;coherence</mtext><mo>=</mo>"
      "<mtext>average&nbsp;over&nbsp;partial&nbsp;points&nbsp;[11]"
      "</mtext></mrow></math>"],
     "Coherence measures phase-consistency — how reliably the two "
     "traces move together at some frequency. It tests "
     "togetherness, not loop structure: a reciprocal resonator, "
     "one-way entrainment, and shared input can all score high, "
     "which is why the shuffled control [9] and the perturbation "
     "readouts [12][13] carry the discriminating weight."),
    ("Spearman ρ and the shuffled control",
     ["<math><mrow><mi>ρ</mi><mo>=</mo><mi>corr</mi><mo>(</mo>"
      "<mi>rank</mi><mo>(</mo>"
      "<msub><mi>S</mi><mtext>post</mtext></msub><mo>)</mo><mo>,</mo>"
      "<mi>rank</mi><mo>(</mo><mtext>coherence</mtext><mo>)</mo>"
      "<mo>)</mo><mtext>&nbsp;per&nbsp;grid&nbsp;point</mtext>"
      "</mrow></math>",
      "<math><mrow><mtext>headline</mtext><mo>=</mo>"
      "<mtext>mean&nbsp;</mtext><mi>ρ</mi>"
      "<mtext>&nbsp;over&nbsp;partial&nbsp;points&nbsp;[11];"
      "&nbsp;gated&nbsp;</mtext><mi>ρ</mi>"
      "<mtext>:&nbsp;pairs&nbsp;passing&nbsp;gate&nbsp;[7]</mtext>"
      "</mrow></math>",
      "<math><mrow><mtext>control:&nbsp;off-diagonal&nbsp;</mtext>"
      "<mi>C</mi><mtext>&nbsp;values&nbsp;permuted&nbsp;(seed&nbsp;7)"
      "</mtext></mrow></math>"],
     "This is the test of S: if S nominates real resonators, "
     "high-S pairs should cohere more than low-S pairs, and more "
     "than the same pairs do under shuffled wiring. The regime "
     "map shows raw ρ per grid point (real W); the headline "
     "reports raw and gated means, real vs shuffled."),
    ("Coherence rank and standout fraction",
     ["<math><mrow><mtext>rank:&nbsp;firing&nbsp;pairs&nbsp;ordered"
      "&nbsp;by&nbsp;coherence,&nbsp;1&nbsp;=&nbsp;highest,&nbsp;"
      "ties&nbsp;averaged</mtext></mrow></math>",
      "<math><mrow><mtext>mean&nbsp;coherence&nbsp;rank</mtext>"
      "<mo>=</mo><mtext>mean&nbsp;position&nbsp;over&nbsp;ranked"
      "&nbsp;points</mtext></mrow></math>",
      "<math><mrow><mtext>standout&nbsp;fraction</mtext><mo>=</mo>"
      "<mfrac><mtext>ranked&nbsp;points&nbsp;in&nbsp;top&nbsp;5</mtext>"
      "<mtext>ranked&nbsp;points</mtext></mfrac></mrow></math>"],
     "Where the pair actually sits in the coherence queue, as "
     "opposed to where S predicted it would sit [2]. A standout "
     "fraction of 0.36 means the pair made the coherence top 5 at "
     "36% of the points where it could be ranked."),
    ("Regimes (per grid point)",
     ["<math><mrow><mtext>silent:&nbsp;mean&nbsp;rate</mtext>"
      "<mo>&lt;</mo><mn>1</mn><mtext>&nbsp;Hz</mtext></mrow></math>",
      "<math><mrow><mtext>locked:&nbsp;mean&nbsp;peak&nbsp;coherence"
      "</mtext><mo>≥</mo><mn>0.98</mn></mrow></math>",
      "<math><mrow><mtext>else&nbsp;partial&nbsp;(from&nbsp;the"
      "&nbsp;real-W&nbsp;run)</mtext></mrow></math>"],
     "Only partial points can discriminate S [9]: in silent points "
     "nothing fires, in locked points everything coheres with "
     "everything. All headline and per-pair statistics average "
     "over the partial points only."),
    ("f0 and Δf0 (perturbation readout)",
     ["<math><mrow><msub><mi>f</mi><mn>0</mn></msub><mo>=</mo>"
      "<mi>argmax</mi><mtext>&nbsp;FFT&nbsp;peak,&nbsp;mean-centred"
      "&nbsp;window,&nbsp;2–80&nbsp;Hz</mtext></mrow></math>",
      "<math><mrow><mi>Δ</mi><msub><mi>f</mi><mn>0</mn></msub>"
      "<mo>=</mo><msub><mi>f</mi><mn>0</mn></msub>"
      "<mtext>(stim&nbsp;1500–2500&nbsp;ms)</mtext><mo>−</mo>"
      "<msub><mi>f</mi><mn>0</mn></msub>"
      "<mtext>(baseline&nbsp;500–1500&nbsp;ms)</mtext>"
      "</mrow></math>",
      "<math><mrow><mtext>column</mtext><mo>=</mo>"
      "<mtext>mean&nbsp;over&nbsp;targets,&nbsp;then&nbsp;9&nbsp;"
      "grid&nbsp;points&nbsp;[14]</mtext></mrow></math>",
      "<math><mrow><mo>|</mo><mi>Δ</mi>"
      "<msub><mi>f</mi><mn>0</mn></msub><mo>|</mo><mo>=</mo>"
      "<mtext>mean&nbsp;of&nbsp;|per-target&nbsp;</mtext>"
      "<mi>Δ</mi><msub><mi>f</mi><mn>0</mn></msub><mo>|</mo>"
      "</mrow></math>"],
     "The signed column carries direction (rhythm sped up or "
     "slowed down) and cancels when targets move opposite ways; "
     "the |Δ| column carries typical size, direction-blind. "
     "Together they show direction-consistency: |signed| ≈ |Δ| "
     "means every target moved the same way."),
    ("Damping proxy and Δdamping (perturbation readout)",
     ["<math><mrow><msub><mi>τ</mi><mtext>damp</mtext></msub>"
      "<mo>=</mo><mtext>first&nbsp;lag&nbsp;</mtext><mi>τ</mi>"
      "<mtext>&nbsp;with&nbsp;</mtext>"
      "<mfrac><mrow><mi>R</mi><mo>(</mo><mi>τ</mi><mo>)</mo></mrow>"
      "<mrow><mi>R</mi><mo>(</mo><mn>0</mn><mo>)</mo></mrow></mfrac>"
      "<mo>&lt;</mo><mfrac><mn>1</mn><mi>e</mi></mfrac>"
      "</mrow></math>",
      "<math><mrow><mi>Δ</mi><mtext>damping</mtext><mo>,</mo>"
      "<mtext>&nbsp;</mtext><mo>|</mo><mi>Δ</mi>"
      "<mtext>damping</mtext><mo>|</mo>"
      "<mtext>&nbsp;formed&nbsp;exactly&nbsp;as&nbsp;in&nbsp;[12]"
      "</mtext></mrow></math>"],
     "R(τ) is the window's autocorrelation at lag τ, so the "
     "damping time is a decorrelation time: how long the trace "
     "keeps resembling itself, in ms (linearly interpolated; "
     "right-censored at the window length if R never falls below "
     "1/e; NaN for a zero-variance window). Positive Δ = the "
     "trace decorrelates more slowly during stimulation (longer "
     "memory); negative = faster. It is a proxy measured on the "
     "trace, not a fitted decay constant and not the brake "
     "parameter b itself [3][6] — it can plateau when traces "
     "switch regime, so f0 [12] is the cleaner of the two "
     "readouts."),
    ("Perturbation protocol",
     ["<math><mrow><mtext>stimulate&nbsp;one&nbsp;monoamine&nbsp;"
      "neuron:&nbsp;</mtext><mo>+</mo><mn>10</mn>"
      "<mtext>&nbsp;units,&nbsp;1500–2500&nbsp;ms</mtext>"
      "</mrow></math>",
      "<math><mrow><mtext>baseline&nbsp;500–1500&nbsp;ms;"
      "&nbsp;recovery&nbsp;1000&nbsp;ms;&nbsp;bump&nbsp;[5]&nbsp;"
      "on&nbsp;throughout</mtext></mrow></math>",
      "<math><mrow><mn>9</mn><mtext>&nbsp;grid&nbsp;points&nbsp;"
      "</mtext><mo>×</mo><mtext>&nbsp;</mtext><mi>Δ</mi><mi>b</mi>"
      "<mtext>&nbsp;[6]</mtext></mrow></math>",
      "<math><mrow><mtext>targets:&nbsp;nonzero&nbsp;</mtext>"
      "<mi>W</mi><mtext>&nbsp;edge&nbsp;from&nbsp;perturbed;"
      "&nbsp;non-targets:&nbsp;all&nbsp;others</mtext>"
      "</mrow></math>",
      "<math><mrow><mtext>mean&nbsp;tone</mtext><mo>=</mo>"
      "<mtext>mean&nbsp;</mtext><msub><mi>m</mi><mi>j</mi></msub>"
      "<mtext>&nbsp;over&nbsp;targets&nbsp;(stim&nbsp;window),"
      "&nbsp;averaged&nbsp;over&nbsp;episodes</mtext>"
      "</mrow></math>"],
     "The Δb = 0 rows are the control: the same stimulation with "
     "the modulation switched off must move nothing downstream. "
     "Target vs non-target contrast is the specificity test — a "
     "real b-modulation effect moves targets and leaves "
     "non-targets put."),
    ("PCI grid (perturbational complexity, simulation analogue)",
     ["<math><mrow><msub><mi>x</mi><mi>j</mi></msub><mo>(</mo>"
      "<mi>t</mi><mo>)</mo><mo>=</mo><mn>1</mn>"
      "<mtext>&nbsp;iff&nbsp;</mtext>"
      "<mtext>mean&nbsp;</mtext><msub><mi>v</mi><mi>j</mi></msub>"
      "<mtext>&nbsp;in&nbsp;bin&nbsp;</mtext><mi>t</mi><mo>&gt;</mo>"
      "<msub><mi>μ</mi><mi>j</mi></msub><mo>+</mo><mi>k</mi>"
      "<msub><mi>σ</mi><mi>j</mi></msub></mrow></math>",
      "<math><mrow><msub><mi>μ</mi><mi>j</mi></msub><mo>,</mo>"
      "<mtext>&nbsp;</mtext><msub><mi>σ</mi><mi>j</mi></msub>"
      "<mtext>&nbsp;from&nbsp;baseline&nbsp;bins&nbsp;"
      "500–2000&nbsp;ms;&nbsp;</mtext><mi>k</mi><mo>=</mo><mn>2</mn>"
      "<mtext>,&nbsp;bin&nbsp;</mtext><mn>4</mn>"
      "<mtext>&nbsp;ms</mtext></mrow></math>",
      "<math><mrow><mtext>response&nbsp;2000–3000&nbsp;ms&nbsp;"
      "(FB5U&nbsp;pulse&nbsp;onset&nbsp;to&nbsp;run&nbsp;end);&nbsp;"
      "166&nbsp;ACh&nbsp;neurons&nbsp;×&nbsp;250&nbsp;bins</mtext>"
      "</mrow></math>",
      "<math><mrow><mi>p</mi><mo>=</mo>"
      "<mtext>density&nbsp;of&nbsp;1s</mtext><mo>,</mo>"
      "<mtext>&nbsp;&nbsp;</mtext><mi>H</mi><mo>=</mo><mo>−</mo>"
      "<mi>p</mi><msub><mi>log</mi><mn>2</mn></msub><mi>p</mi>"
      "<mo>−</mo><mo>(</mo><mn>1</mn><mo>−</mo><mi>p</mi><mo>)</mo>"
      "<msub><mi>log</mi><mn>2</mn></msub><mo>(</mo><mn>1</mn>"
      "<mo>−</mo><mi>p</mi><mo>)</mo></mrow></math>",
      "<math><mrow><mi>L</mi><mo>=</mo><mn>166</mn><mo>×</mo>"
      "<mn>250</mn><mo>=</mo><mn>41500</mn>"
      "<mtext>&nbsp;bits,&nbsp;flattened&nbsp;neuron-by-neuron</mtext>"
      "</mrow></math>",
      "<math><mrow><mi>c</mi><mo>=</mo>"
      "<mtext>LZ76&nbsp;phrase&nbsp;count</mtext><mo>,</mo>"
      "<mtext>&nbsp;&nbsp;</mtext>"
      "<msub><mi>c</mi><mtext>max</mtext></msub><mo>=</mo>"
      "<mfrac><mrow><mi>L</mi><mi>H</mi></mrow>"
      "<mrow><msub><mi>log</mi><mn>2</mn></msub><mo>(</mo>"
      "<mi>L</mi><mi>H</mi><mo>)</mo></mrow></mfrac></mrow></math>",
      "<math><mrow><mtext>PCI</mtext><mo>=</mo>"
      "<mfrac><mi>c</mi>"
      "<msub><mi>c</mi><mtext>max</mtext></msub></mfrac>"
      "<mtext>&nbsp;(density&nbsp;0&nbsp;or&nbsp;1&nbsp;⇒&nbsp;"
      "PCI&nbsp;=&nbsp;0)</mtext></mrow></math>"],
     "One PCI value per gain × drive grid point, from that point's "
     "real-W sweep run: the perturbation is the FB5U pulse at "
     "2000 ms, the readout is the 166 acetylcholine neurons only "
     "(the cholinergic population a recording can see; the other "
     "251 neurons are simulated but not read out here). Each "
     "neuron's voltage is binarised against its own baseline: "
     "active in a 4 ms response bin when the bin-mean voltage "
     "exceeds the baseline bin-mean mean μ plus k = 2 baseline "
     "SDs σ (population SD over the 500–2000 ms baseline bins). "
     "The binary matrix is flattened neuron-by-neuron and "
     "compressed with Lempel-Ziv (LZ76): c counts the distinct "
     "phrases in the parsing, and the Casali normalisation "
     "divides by the theoretical maximum phrase count for a "
     "matrix of this size and density. High PCI = the pulse "
     "response is widespread and varied; low PCI = it dies "
     "locally or everything does the same thing. This is a "
     "SIMULATION ANALOGUE of the clinical PCI (Casali et al.), "
     "not the clinical index: no source modelling, ground-truth "
     "neurons instead of electrodes, and a 10 ms current pulse "
     "instead of TMS. Caveat: where the baseline is silent, σ "
     "≈ 0 and binarisation is nearly trivial — almost any "
     "depolarisation counts as active — so PCI there can "
     "saturate or mostly measure ignition size; the grid exists "
     "to show where PCI actually discriminates. Threshold and "
     "bin-width sensitivity (k = 1.5, 3; bins 2, 8 ms) is in "
     "phase5-sim-v8-sweep.csv, not the dashboard: this grid is "
     "deliberately the only PCI number shown."),
]


def fn(*ns):
    """Footnote marker(s) linking to codex entries, e.g. fn(6) -> [6]."""
    return "".join(
        f'<sup><a class="fn" href="#eq{n}" '
        f'title="codex [{n}]: {CODEX[n - 1][0]}">[{n}]</a></sup>'
        for n in ns)


DASH_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Phase 5 sim v8 — sweep + FB4Y perturbation dashboard</title>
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
 table.sortable th{cursor:pointer;user-select:none}
 table.sortable th:hover{color:#DCDCAA}
 table.sortable th.asc::after{content:' \\25B2';font-size:9px}
 table.sortable th.desc::after{content:' \\25BC';font-size:9px}
 a.fn{color:#C586C0;text-decoration:none;font-size:10px;font-weight:normal}
 a.fn:hover{text-decoration:underline}
 table.codex{width:100%}
 table.codex td{text-align:left;vertical-align:top;line-height:1.45;
        padding:6px 8px}
 table.codex td:first-child{color:#C586C0;font-weight:bold;white-space:nowrap}
 table.codex .eqline{margin:3px 0;overflow-x:auto}
 table.codex .eqline:first-of-type{margin-top:6px}
 table.codex .eqline math{color:#DCDCAA;font-size:15px}
 table.codex tr:target td{background:#2D2D30}
 /* pairs-table column colours (Saul, 2026-12-10): follow the colour
    down the table while scrolling instead of a frozen header.
    VS Code Dark+ palette, vivid; header and cells share the colour. */
 table.pairs td:nth-child(2),table.pairs th:nth-child(2){color:#FF00FF}
 table.pairs td:nth-child(3),table.pairs th:nth-child(3){color:#00FFFF}
 table.pairs td:nth-child(4),table.pairs th:nth-child(4){color:#FFD700}
 table.pairs td:nth-child(5),table.pairs th:nth-child(5){color:#4EC9B0}
 table.pairs td:nth-child(6),table.pairs th:nth-child(6){color:#CE9178}
 table.pairs td:nth-child(7),table.pairs th:nth-child(7){color:#B5CEA8}
 table.pairs td:nth-child(8),table.pairs th:nth-child(8){color:#FF8000}
 table.pairs td:nth-child(9),table.pairs th:nth-child(9){color:#569CD6}
 table.pairs td:nth-child(10),table.pairs th:nth-child(10){color:#F44747}
</style></head><body>
<h1 id="top">Phase 5 simulator v8 — v7 protocol on the 417-neuron prepost3 dataset</h1>
<p class="sub">%%HEADER%%</p>
<div class="panel"><h2 style="margin-top:2px">Parameters, network accounting &amp; definitions</h2>
<p class="note">%%PARAMS%%</p></div>
<div class="panel"><h2 style="margin-top:2px">Regime map — Spearman(S_post, coherence) per grid point (real W, Δb = 0)%%FN:9,11%%</h2>
%%REGIME_TABLE%%
<p class="note">Rows: coupling gain γ%%FN:4%%. Columns: input drive%%FN:5%%. Cell colour =
regime of the real-W run at that point (see definitions above).</p></div>
<div class="panel"><h2 style="margin-top:2px">PCI grid — perturbational complexity per grid point (ACh readout)%%FN:15%%</h2>
%%PCI_TABLE%%
<p class="note">Rows: coupling gain γ. Columns: input drive. Cell = PCI of
that grid point's real-W sweep run: perturbation = the FB5U pulse at
2000 ms, readout = the 166 acetylcholine neurons only, voltage binarised
against each neuron's 500–2000 ms baseline (k = 2 SD, 4 ms bins), response
window 2000–3000 ms, Lempel-Ziv complexity with Casali normalisation.
Background intensity scales with PCI (dark = low, purple = high); the
coloured left border is the regime from the map above (grey = silent,
teal = partial, purple = locked). Simulation analogue
of PCI, not the clinical index — see codex [15].</p></div>
<div class="panel"><h2 style="margin-top:2px">Perturbation episodes — stimulating the monoamine neurons one by one%%FN:6,14%%</h2>
<p class="note">%%PERT_NOTE%%</p>
%%PERT_TABLE%%
<p class="note">Click a column header to sort; click again to reverse.</p></div>
<div class="cols">
 <div class="panel side"><h2 style="margin-top:2px">Neurons on the chart</h2>
 <p class="note">Expand the selection along the wiring:</p>
 <div><button onclick="addRel('down')">+ downstream</button>
 <button onclick="addRel('up')">+ upstream</button></div>
 <p class="note">Adds every postsynaptic target (downstream) or
 presynaptic source (upstream) of the currently selected neurons.
 Click again to expand another hop.</p>
 <p class="note">Quick-select — top-5 S pairs:</p><div>%%CHIPS%%</div>
 %%CONTROLS%%
 </div>
 <div class="panel main">
  <p class="note" style="margin-top:2px">Representative run:
  <select id="runsel" onchange="setRun(this.value)">%%RUN_OPTIONS%%</select></p>
  <p class="note" id="runinfo">%%RUN_INFO%%</p>
  <canvas id="chart" height="380"></canvas>
  <canvas id="raster" height="190"></canvas>
  <p class="note" id="rasterinfo"></p>
  <p class="note">Voltage traces%%FN:3%% (top) and spike raster (bottom) of the
  selected representative run, shared time axis. Dashed purple lines mark
  the run's event window (the FB5U pulse at 2000 ms on sweep runs; the
  FB4Y stimulation window, 1500–2500 ms, on the episode runs).
  Traces downsampled to 1 point / 4 ms and rounded to 0.1 mV (stored resolution; analysis used the full 0.5 ms traces). Switching runs applies that
  run's default neuron selection. The raster lists only the
  neurons that spiked in the selected run, one 13 px row each,
  sorted by spike count; silent neurons are omitted.</p>
 </div>
</div>
<div class="panel"><h2 style="margin-top:2px">Reciprocal pairs — combined statistics%%FN:2,8%%</h2>
<p class="note">%%PAIR_BASIS%%</p>
%%PAIR_TABLE%%
<p class="note">Click a column header to sort (rank columns sort best-first,
value columns largest-first; click again to reverse). Each column is
colour-coded to its header, so you can follow the colour down the table while
scrolling. Pairs marked (silent) always stay at the bottom — they have no
measurable coherence to sort by.</p></div>
<div class="panel"><h2 style="margin-top:2px">Computational codex — the equations behind every number above</h2>
<p class="note">Footnote markers [n] in the block and column headers jump to the
entry that defines the quantity (hover shows its title). The chain runs
data → neuron → coupling → input → modulation → readouts, in the order the
numbers are produced.</p>
%%CODEX%%</div>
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
  setSel(DATA.runs[cur].sel, false);
  draw(); }
function selected(){ const s=[];
  document.querySelectorAll('input[data-n]').forEach(b=>{ if(b.checked) s.push(+b.dataset.n); });
  return s; }
function draw(){
  const RUN = DATA.runs[cur];
  const sel = selected();
  let g = fitCanvas(cv); const W=g.w, H=g.h;
  const L=46, R=8, T=8, B=22, pw=W-L-R, ph=H-T-B;
  const t2x = t => L + pw*t/RUN.tmax;
  const v2y = v => T + ph*(40-v)/140;
  cx.clearRect(0,0,W,H);
  cx.strokeStyle='#3A3A3A'; cx.fillStyle='#9A9A9A'; cx.font='11px system-ui';
  for(let v=-80; v<=40; v+=40){ cx.beginPath(); cx.moveTo(L,v2y(v)); cx.lineTo(W-R,v2y(v)); cx.stroke();
    cx.fillText(v+'', 8, v2y(v)+4); }
  for(let t=0; t<=RUN.tmax; t+=500){ cx.fillText(t+'', t2x(t)-8, H-6); }
  cx.strokeStyle='#C586C0'; cx.setLineDash([5,4]); cx.beginPath();
  RUN.marks.forEach(mt=>{ cx.moveTo(t2x(mt), T); cx.lineTo(t2x(mt), T+ph); });
  cx.stroke(); cx.setLineDash([]);
  sel.forEach(i=>{ const tr=RUN.traces[i];
    cx.strokeStyle=DATA.neurons[i].color; cx.lineWidth=1.1; cx.beginPath();
    for(let k=0;k<tr.length;k++){ const x=t2x(k*RUN.step), y=v2y(tr[k]);
      if(k===0) cx.moveTo(x,y); else cx.lineTo(x,y); }
    cx.stroke(); });
  cx.lineWidth=1;
  const rows = sel.filter(i=> RUN.spikes[i] && RUN.spikes[i].length)
    .sort((a,b)=> RUN.spikes[b].length - RUN.spikes[a].length
      || DATA.neurons[a].name.localeCompare(DATA.neurons[b].name));
  document.getElementById('rasterinfo').textContent =
    'Raster: ' + rows.length + ' of ' + sel.length +
    ' selected neurons spiked in this run; silent neurons are omitted.';
  CH.raster = Math.max(90, rows.length*13 + 30);
  let r = fitCanvas(rv); const RW=r.w, RH=r.h;
  const LR=118, rowH = 13;
  rx.clearRect(0,0,RW,RH);
  rx.fillStyle='#9A9A9A'; rx.font='10px system-ui';
  for(let t=0; t<=RUN.tmax; t+=500) rx.fillText(t+'', LR + (RW-LR-R)*t/RUN.tmax - 8, RH-6);
  rx.strokeStyle='#C586C0'; rx.setLineDash([5,4]); rx.beginPath();
  RUN.marks.forEach(mt=>{ const px = LR + (RW-LR-R)*mt/RUN.tmax;
    rx.moveTo(px, 4); rx.lineTo(px, RH-22); });
  rx.stroke(); rx.setLineDash([]);
  rows.forEach((i,ri)=>{ const y = 6 + ri*rowH;
    rx.strokeStyle=DATA.neurons[i].color; rx.beginPath();
    RUN.spikes[i].forEach(t=>{ const x=LR+(RW-LR-R)*t/RUN.tmax;
      rx.moveTo(x, y); rx.lineTo(x, y+rowH-3); });
    rx.stroke();
    rx.fillStyle=DATA.neurons[i].color;
    rx.fillText(DATA.neurons[i].name, 2, y+rowH-3); });
}
document.querySelectorAll('input[data-n]').forEach(b=> b.addEventListener('change', draw));
function setSel(list, redraw){ document.querySelectorAll('input[data-n]').forEach(b=>{
  b.checked = list.includes(+b.dataset.n); }); if(redraw !== false) draw(); }
function addRel(which){ const sel = selected();
  const add = new Set(sel);
  sel.forEach(i=> DATA.adj[which][i].forEach(j=> add.add(j)));
  setSel([...add]); }
function setClass(cls, on){ document.querySelectorAll('input[data-n]').forEach(b=>{
  if(DATA.neurons[+b.dataset.n].cls===cls) b.checked=on; }); draw(); }
window.addEventListener('resize', draw);
setSel(DATA.runs[0].sel, false);
draw();
// --- sortable tables: click a header to sort by that column ---
function cellVal(td){ const t = td.textContent.trim();
  const v = parseFloat(t.replace(/[^0-9eE.+-]/g,''));
  return isNaN(v) ? null : v; }
document.querySelectorAll('table.sortable').forEach(tbl=>{
  const headRow = tbl.querySelector('tr');
  const ths = headRow.querySelectorAll('th');
  ths.forEach((th, ci)=>{ th.title = 'click to sort';
    th.addEventListener('click', ev=>{ if(ev.target.closest('a.fn')) return;
      const rows = Array.from(tbl.querySelectorAll('tr')).slice(1);
      if(!rows.length) return;
      const body = rows[0].parentNode;
      const pinned = rows.filter(r=> r.classList.contains('silent'));
      const live = rows.filter(r=> !r.classList.contains('silent'));
      const numeric = live.some(r=> cellVal(r.children[ci]) !== null);
      let dir = th.dataset.dir;
      if(!dir) dir = (ci===0 || /rank/i.test(th.textContent)) ? 'asc' : 'desc';
      else dir = (dir==='asc') ? 'desc' : 'asc';
      th.dataset.dir = dir;
      ths.forEach(h=> h.classList.remove('asc','desc'));
      th.classList.add(dir);
      const sgn = (dir==='asc') ? 1 : -1;
      live.sort((r1, r2)=>{
        if(numeric){ const a = cellVal(r1.children[ci]),
                           b = cellVal(r2.children[ci]);
          if(a===null && b===null) return 0;
          if(a===null) return 1;
          if(b===null) return -1;
          return sgn*(a-b); }
        return sgn*r1.children[ci].textContent.trim()
          .localeCompare(r2.children[ci].textContent.trim()); });
      live.forEach(r=> body.appendChild(r));
      pinned.forEach(r=> body.appendChild(r));
    });
  });
});
</script>
</body></html>
"""


def build_dashboard(path, names, classes, provenance, params_text, headline,
                    pair_basis, pair_rows, grid, rep_runs, top5_pairs,
                    pert_note, pert_summary, n_pairs_total, adjacency=None,
                    input_idx=None, input_weights=None):
    groups = {}
    for i, name in enumerate(names):
        groups.setdefault(classes[name], []).append(i)
    controls = []
    for cls, members in groups.items():
        controls.append(f'<div class="grp"><b>{CLASS_LABEL.get(cls, cls)}</b> '
                        f'<button onclick="setClass(\'{cls}\',true)">all</button>'
                        f'<button onclick="setClass(\'{cls}\',false)">none</button>')
        for i in members:
            mark = " *assumed" if provenance[names[i]] == "assumed" else ""
            if input_idx and i in input_idx:
                w = input_weights[input_idx.index(i)]
                mark += f' <b style="color:#DCDCAA">[steady input, bump w={w:.2f}]</b>'
            controls.append(
                f'<label><input type="checkbox" data-n="{i}" checked> '
                f'<span style="color:{PALETTE[i % len(PALETTE)]}">■</span> '
                f'{names[i]}{mark}</label>')
        controls.append('</div>')
    chips = []
    li = {n: i for i, n in enumerate(names)}
    for r in top5_pairs:
        a, b = li[r["a"]], li[r["b"]]
        chips.append(f'<button class="chip" onclick="setSel([{a},{b}])">'
                     f'S#{r["S_rank"]} {r["pair"]}</button>')
    if input_idx:
        chips.append(f'<button class="chip" onclick="setSel({list(input_idx)})">'
                     f'steady input neurons (bump, {len(input_idx)})</button>')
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

    # PCI grid as an HTML table: same axes as the regime map; cell =
    # PCI (2 decimals), background intensity scaled to the PCI range
    # (dark -> purple), regime kept visible as a coloured left border.
    pci_vals = [grid[(g, d)]["pci"] for g in g_rows for d in d_cols]
    pci_lo, pci_hi = min(pci_vals), max(pci_vals)

    def pci_bg(v):
        t = 0.0 if pci_hi == pci_lo else (v - pci_lo) / (pci_hi - pci_lo)
        lo = (0x23, 0x23, 0x26)
        hi = (0xC5, 0x86, 0xC0)
        rgb = tuple(round(lo[i] + t * (hi[i] - lo[i])) for i in range(3))
        return "#%02X%02X%02X" % rgb, t

    pct = ['<table><tr><th>gain \\ drive</th>' +
           "".join(f"<th>{d:g}</th>" for d in d_cols) + "</tr>"]
    for g in g_rows:
        pct.append(f"<tr><th>{g:g}</th>")
        for d in d_cols:
            r = grid[(g, d)]
            bg, t = pci_bg(r["pci"])
            ink = "#1E1E1E" if t > 0.55 else "#D4D4D4"
            pct.append(
                f'<td class="regime" style="background:{bg};color:{ink};'
                f'border-left:5px solid {REGIME_COLORS[r["regime"]]}">'
                f'{r["pci"]:.2f}</td>')
        pct.append("</tr>")
    pct.append("</table>")

    # Perturbation summary table.
    pt = ['<table class="sortable"><tr><th>perturbed neuron</th>'
          f'<th>Δb{fn(6)}</th>'
          f'<th>mean target Δf0 (Hz){fn(12)}</th>'
          f'<th>mean target |Δf0| (Hz){fn(12)}</th>'
          f'<th>mean target Δdamping (ms){fn(13)}</th>'
          f'<th>mean target |Δdamping| (ms){fn(13)}</th>'
          f'<th>mean non-target Δf0 (Hz){fn(12, 14)}</th>'
          f'<th>mean non-target Δdamping (ms){fn(13, 14)}</th>'
          f'<th>mean tone in targets (stim window){fn(6)}</th></tr>']
    for r in pert_summary:
        pt.append(f'<tr><td>{r["perturbed"]}</td><td>{r["delta_b"]:g}</td>'
                  f'<td>{fmt(r["t_f0"], 2)}</td><td>{fmt(r["t_f0_abs"], 2)}</td>'
                  f'<td>{fmt(r["t_damp"], 1)}</td><td>{fmt(r["t_damp_abs"], 1)}</td>'
                  f'<td>{fmt(r["nt_f0"], 2)}</td><td>{fmt(r["nt_damp"], 1)}</td>'
                  f'<td>{fmt(r["tone"], 2)}</td></tr>')
    pt.append('</table>')

    qtab = [f'<table class="sortable pairs"><tr><th>pair</th>'
            f'<th>S_post{fn(2)}</th>'
            f'<th>S rank (of {n_pairs_total}){fn(2)}</th>'
            f'<th>G{fn(2)}</th><th>E_post{fn(2)}</th>'
            f'<th>rate A (Hz){fn(7)}</th><th>rate B (Hz){fn(7)}</th>'
            f'<th>standout fraction{fn(10)}</th>'
            f'<th>mean coherence rank{fn(10)}</th>'
            f'<th>mean coherence{fn(8)}</th></tr>']
    input_names_set = {names[i] for i in (input_idx or [])}
    for r in pair_rows:
        silent = r["n_gated"] == 0
        has_input = r["a"] in input_names_set or r["b"] in input_names_set
        both_input = r["a"] in input_names_set and r["b"] in input_names_set
        style = ' class="silent" style="opacity:.45"' if silent else ''
        if has_input:
            bg = "rgba(78,201,176,.28)" if both_input else "rgba(78,201,176,.14)"
            style = (f' class="{"silent " if silent else ""}input-pair" '
                     f'style="background:{bg}'
                     f'{";opacity:.45" if silent else ""}"')
        label = r["pair"] + (' (silent)' if silent else '')
        if has_input:
            tag = "both steady input" if both_input else "one steady input"
            label += f' <span style="color:#4EC9B0">[{tag}]</span>'
        qtab.append(f'<tr{style}><td>{label}</td><td>{r["S_post"]:.3f}</td>'
                    f'<td>{r["S_rank"]}</td><td>{r["G"]:.3f}</td>'
                    f'<td>{r["E_post"]:.3f}</td>'
                    f'<td>{fmt(r["rate_a"], 1)}</td>'
                    f'<td>{fmt(r["rate_b"], 1)}</td>'
                    f'<td>{fmt(r["standout_fraction"], 2)}</td>'
                    f'<td>{fmt(r["mean_coh_rank"], 1)}</td>'
                    f'<td>{fmt(r["mean_coherence"], 3)}</td></tr>')
    qtab.append('</table>')

    run_options = []
    runs_data = []
    for k, rep in enumerate(rep_runs):
        run_options.append(f'<option value="{k}">{rep["label"]}</option>')
        down = rep["v_trace"][:, ::8]  # 0.5 ms steps -> 1 point per 4 ms
        runs_data.append({
            "label": rep["label"], "info": rep["info"],
            "tmax": rep["tmax"], "step": 4.0, "marks": rep["marks"],
            "sel": rep["sel"],
            "traces": [[round(float(x), 1) for x in down[i]]
                       for i in range(len(names))],
            "spikes": [[round(float(t), 1) for t in s]
                       for s in rep["spikes"]],
        })
    data = {
        "neurons": [{"name": n, "cls": classes[n],
                     "color": PALETTE[i % len(PALETTE)]}
                    for i, n in enumerate(names)],
        "runs": runs_data,
        "adj": adjacency or {"down": [[] for _ in names],
                             "up": [[] for _ in names]},
    }
    codex_rows = ['<table class="codex">']
    for n, (title, eqs, gloss) in enumerate(CODEX, 1):
        eq_html = "".join(f'<div class="eqline">{e}</div>' for e in eqs)
        codex_rows.append(
            f'<tr id="eq{n}"><td>[{n}]<br>'
            f'<a class="fn" href="#top" '
            f'onclick="history.back();return false">&#8593; return</a></td>'
            f'<td style="width:42%"><b>{title}</b>{eq_html}</td>'
            f'<td>{gloss}</td></tr>')
    codex_rows.append('</table>')

    html = (DASH_TEMPLATE
            .replace("%%HEADER%%", headline + " " + fn(9, 12, 13))
            .replace("%%PARAMS%%", params_text)
            .replace("%%REGIME_TABLE%%", "\n".join(rt))
            .replace("%%PCI_TABLE%%", "\n".join(pct))
            .replace("%%PERT_NOTE%%", pert_note)
            .replace("%%PERT_TABLE%%", "\n".join(pt))
            .replace("%%CONTROLS%%", "\n".join(controls))
            .replace("%%CHIPS%%", "\n".join(chips))
            .replace("%%RUN_OPTIONS%%", "\n".join(run_options))
            .replace("%%RUN_INFO%%", rep_runs[0]["info"] if rep_runs else "")
            .replace("%%PAIR_BASIS%%", pair_basis)
            .replace("%%PAIR_TABLE%%", "\n".join(qtab))
            .replace("%%CODEX%%", "\n".join(codex_rows)))
    html = re.sub(r"%%FN:([\d,]+)%%",
                  lambda m: fn(*[int(x) for x in m.group(1).split(",")]),
                  html)
    html = html.replace("%%DATA%%", json.dumps(data))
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
          f"max |w| error vs independent rebuild = {max_err:.3e}")
    assert max_err < 1e-12, f"W rebuild check failed: {max_err}"

    names, classes, provenance, excluded, sub_w, C, mono_in = \
        build_network(neurons, idx, W)
    li = {n: i for i, n in enumerate(names)}
    labelled = [n for n in names if provenance[n] == "labelled"]
    assumed = [n for n in names if provenance[n] == "assumed"]
    print(f"transmitter table: {TX_SOURCE}")
    print(f"network accounting: {len(names)} simulated of {len(neurons)} "
          f"dataset neurons — {len(labelled)} labelled, {len(assumed)} "
          f"assumed (FB, non-DAN -> glutamate), {len(excluded)} excluded")
    print(f"  labelled: {labelled}")
    print(f"  assumed:  {assumed}")
    print(f"  excluded: {excluded}")
    print(f"simulated network: {len(names)} neurons, "
          f"{int(np.count_nonzero(sub_w))} directed edges")

    if INPUT_NEURONS is None:
        # v5: hDeltaH only, as in v2-v4 (see the v5 note at the top).
        input_names = sorted(
            (n for n in names if n.startswith("hDeltaH")),
            key=lambda n: int(re.search(r"_C(\d+)_", n).group(1)))
    else:
        input_names = [n for n in INPUT_NEURONS if n in li]
        absent = [n for n in INPUT_NEURONS if n not in li]
        if absent:
            print(f"WARNING: INPUT_NEURONS not simulated (no label and no "
                  f"applicable default): {absent}")
    driven = [li[n] for n in input_names]
    print(f"input selection (tonic drive): {input_names}")
    _pos = np.arange(len(input_names), dtype=float)
    _ctr = 0.5 * (len(input_names) - 1)
    BUMP_W = np.exp(-((_pos - _ctr) ** 2) / (2 * 1.5 ** 2))
    BUMP_W = BUMP_W / BUMP_W.max()
    print("input profile: VECTOR BUMP (Gaussian, sigma 1.5 positions, "
          f"peak-normalised) — weights "
          f"{[round(float(w), 2) for w in BUMP_W]} over {input_names}; "
          f"sum {BUMP_W.sum():.2f} vs {len(input_names)} flat")

    if PERTURB_NEURONS is None:
        perturb_names = [n for n in names if classes[n] in MONO]
    else:
        perturb_names = [n for n in PERTURB_NEURONS if n in li]
    print(f"perturbation selection (monoamine, one by one): {perturb_names}")
    targets_of = {}
    for pn in perturb_names:
        pj = li[pn]
        targets_of[pn] = [j for j in range(len(names))
                          if sub_w[j, pj] != 0.0 and j != pj]
        print(f"  {pn} ({classes[pn]}): {len(targets_of[pn])} simulated "
              f"targets: {[names[j] for j in targets_of[pn]]}")

    pulse_idx = [li[n] for n in names if n.startswith(PULSE_PREFIX)]

    # Sanity: drive 0 -> silence (no input, no spikes, at DELTA_B = 0).
    spikes0, _, _ = run_network(C, DEFAULT_GAIN, 0.0, driven, T=SANITY_T)
    n0 = [int(np.sum((s >= T_TRANSIENT) & (s < SANITY_T))) for s in spikes0]
    print(f"sanity (drive 0): spikes per neuron after transient: total "
          f"{sum(n0)} (expect 0)")

    # Reciprocal pairs inside the simulated network.
    sim_set = set(names)
    pair_recs = [pr for pr in rp["pairs"]
                 if pr["a"] in sim_set and pr["b"] in sim_set]
    pair_recs.sort(key=lambda p: p["S_post_rank"])
    pair_ij = [(li[pr["a"]], li[pr["b"]]) for pr in pair_recs]
    S_vals = [pr["S_post"] for pr in pair_recs]
    G_vals = [pr["G"] for pr in pair_recs]
    print(f"reciprocal pairs simulated: {len(pair_recs)} of "
          f"{len(rp['pairs'])}")

    C_shuf = shuffled_coupling(C, seed=7)
    # PCI readout subset: acetylcholine neurons only (codex [15]).
    ach_idx = [i for i, n in enumerate(names)
               if classes[n] == "acetylcholine"]
    print(f"PCI readout: {len(ach_idx)} acetylcholine neurons of "
          f"{len(names)}")

    # ------------------------------------------------------------- main sweep
    import time
    t_start = time.time()
    grid = {}
    for gain in gains:
        for drive in drives:
            real = analyse_run(C, gain, drive, driven, pulse_idx,
                               pair_ij, li, want_trace=True,
                               drive_weights=BUMP_W)
            pci, pci_density = pci_from_trace(real["v_trace"], ach_idx)
            pci_sens = {(k, b): pci_from_trace(real["v_trace"], ach_idx,
                                               k=k, bin_ms=b)[0]
                        for (k, b) in PCI_SENS}
            del real["v_trace"], real["spikes"]
            shuf = analyse_run(C_shuf, gain, drive, driven, pulse_idx,
                               pair_ij, li, drive_weights=BUMP_W)
            if np.any(np.isfinite(real["coh"])):
                mean_coh = float(np.nanmean(real["coh"]))
                spread = float(np.nanpercentile(real["coh"], 75) -
                               np.nanpercentile(real["coh"], 25))
            else:
                mean_coh = spread = float("nan")
            regime = classify_regime(real["mean_rate"], mean_coh)
            gate = np.array([real["rates"][i] >= 1.0 and
                             real["rates"][j] >= 1.0 for (i, j) in pair_ij])
            row = dict(gain=gain, drive=drive, regime=regime,
                       mean_rate=real["mean_rate"], net_f0=real["net_f0"],
                       mean_coh=mean_coh, spread=spread,
                       rho_S_real=spearman(S_vals, real["coh"]),
                       rho_S_shuf=spearman(S_vals, shuf["coh"]),
                       rho_G_real=spearman(G_vals, real["coh"]),
                       rho_S_gated=(spearman(np.asarray(S_vals)[gate],
                                             real["coh"][gate])
                                    if gate.sum() >= 5 else float("nan")),
                       rho_S_gated_shuf=(spearman(np.asarray(S_vals)[gate],
                                                  shuf["coh"][gate])
                                         if gate.sum() >= 5
                                         else float("nan")),
                       n_gated=int(gate.sum()),
                       pci=pci, pci_density=pci_density, pci_sens=pci_sens,
                       coh=real["coh"], coh_shuf=shuf["coh"],
                       rates=real["rates"], pert=real["pert"])
            grid[(gain, drive)] = row
            print(f"  gain {gain:6.1f} drive {drive:5.1f}: {regime:7s} "
                  f"mean rate {real['mean_rate']:6.1f} Hz, "
                  f"f0 {fmt(real['net_f0'], 1)} Hz, mean coh "
                  f"{fmt(mean_coh, 3)}, spread {fmt(spread, 3)}, "
                  f"rho(S) real {fmt(row['rho_S_real'])} / shuf "
                  f"{fmt(row['rho_S_shuf'])}; gated ({row['n_gated']} "
                  f"pairs) {fmt(row['rho_S_gated'])} / "
                  f"{fmt(row['rho_S_gated_shuf'])}; "
                  f"PCI {pci:.3f} (density {pci_density:.3f})")
    print(f"main sweep (DELTA_B = 0): {len(grid)} points in "
          f"{time.time() - t_start:.0f} s")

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
        mean_rho_gated = float(np.nanmean([grid[k]["rho_S_gated"]
                                           for k in partial_keys]))
        mean_rho_gated_shuf = float(np.nanmean(
            [grid[k]["rho_S_gated_shuf"] for k in partial_keys]))
        mean_n_gated = float(np.mean([grid[k]["n_gated"]
                                      for k in partial_keys]))
        headline_sweep = (
            f"Main sweep (Δb = 0): across {len(partial_keys)} partial "
            f"(discriminating) grid points, mean Spearman(S_post, "
            f"coherence) = {mean_rho_real:.2f} on the real W vs "
            f"{mean_rho_shuf:.2f} on the shuffled control, over "
            f"{len(pair_recs)} reciprocal pairs. ACTIVITY-GATED readout "
            f"(both neurons >= 1 Hz; mean {mean_n_gated:.0f} of "
            f"{len(pair_recs)} pairs pass per point): mean Spearman = "
            f"{mean_rho_gated:.2f} real vs {mean_rho_gated_shuf:.2f} "
            f"shuffled.")
    else:
        basis_keys = nonsilent_keys
        basis_label = (f"FALLBACK: no partial points in this grid — per-pair "
                       f"statistics computed over the "
                       f"{len(nonsilent_keys)} non-silent points")
        headline_sweep = (
            "Main sweep (Δb = 0): NO partial (discriminating) grid points "
            "— every non-silent point is locked, so no honest combined "
            "Spearman is reported; per-pair statistics use the labelled "
            "fallback (all non-silent points).")
        mean_rho_real = mean_rho_shuf = float("nan")
    print(headline_sweep)

    # Ranks are computed per basis point over the pairs whose two
    # neurons BOTH fire at >= 1 Hz at that point (the same gate as
    # the gated Spearman). Coherence between two quiet traces
    # saturates at 1.000, so ranking silent pairs swamps the table:
    # they get no rank at all and are marked silent in the outputs.
    gated_masks, gated_ranks = {}, {}
    for k in basis_keys:
        gate_k = np.array([grid[k]["rates"][a] >= 1.0 and
                           grid[k]["rates"][b] >= 1.0
                           for (a, b) in pair_ij])
        rk = np.full(len(pair_recs), np.nan)
        if gate_k.sum():
            rk[gate_k] = rankdata(-grid[k]["coh"][gate_k])
        gated_masks[k], gated_ranks[k] = gate_k, rk
    pair_rows = []
    for pi, pr in enumerate(pair_recs):
        i, j = pair_ij[pi]
        ranks, cohs, rates_a, rates_b = [], [], [], []
        standout = 0
        for k in basis_keys:
            rates_a.append(grid[k]["rates"][i])
            rates_b.append(grid[k]["rates"][j])
            cohs.append(grid[k]["coh"][pi])
            my_rank = gated_ranks[k][pi]
            if math.isfinite(my_rank):
                ranks.append(my_rank)
                if my_rank <= 5:
                    standout += 1
        pair_rows.append(dict(
            pair=pr["pair"], a=pr["a"], b=pr["b"], S_post=pr["S_post"],
            G=pr["G"], E_post=pr["E_post"], S_rank=pr["S_post_rank"],
            standout_fraction=(standout / len(ranks)
                               if ranks else float("nan")),
            mean_coh_rank=float(np.mean(ranks)) if ranks else float("nan"),
            mean_coherence=float(np.nanmean(cohs)) if cohs else float("nan"),
            rate_a=float(np.mean(rates_a)) if rates_a else float("nan"),
            rate_b=float(np.mean(rates_b)) if rates_b else float("nan"),
            n_gated=len(ranks)))
    by_standout = sorted(
        pair_rows,
        key=lambda r: -(r["standout_fraction"]
                        if math.isfinite(r["standout_fraction"]) else -1.0))
    print(f"per-pair basis: {basis_label}")
    print("top-5 pairs by standout fraction: " +
          ", ".join(f"{r['pair']} ({r['standout_fraction']:.2f}, "
                    f"S rank {r['S_rank']})" for r in by_standout[:5]))
    print("top-5 pairs by S:               " +
          ", ".join(f"{r['pair']} (standout {r['standout_fraction']:.2f})"
                    for r in pair_rows[:5]))
    # Degeneracy check on the standout statistic: if a large block of
    # pairs ties at the maximum coherence, tie-averaged ranks never
    # reach the top 5 and every standout fraction is 0 — say so on the
    # outputs rather than letting the column look like a bug.
    standout_note = ""
    measurable = [r for r in pair_rows if r["n_gated"] > 0]
    if measurable and all(r["standout_fraction"] == 0.0
                          for r in measurable):
        tie_counts = []
        for k in basis_keys:
            coh_g = grid[k]["coh"][gated_masks[k]]
            if len(coh_g):
                tie_counts.append(int(np.sum(coh_g == np.max(coh_g))))
        tie_med = int(np.median(tie_counts)) if tie_counts else 0
        standout_note = (
            f" Note on the standout column: every standout fraction "
            f"is still 0.00 among the {len(measurable)} measurable "
            f"pairs — at a typical basis point {tie_med} of them tie "
            f"at the maximum coherence, so averaged ranks never "
            f"reach the top 5.")
        print(f"standout fractions: all 0.00 among measurable pairs — "
              f"median tie block at max coherence is {tie_med} per "
              f"basis point (see the pairs-table note in the dashboard)")

    # ------------------------------------------------------------- episodes
    pert_rows = []        # rows for the perturbations CSV
    pert_summary = []     # per (perturbed, delta_b), averaged over episodes
    pert_headline = ""
    if not single:
        t_ep = time.time()
        agg = {}          # (perturbed, delta_b) -> lists of episode means
        pooled = {}       # delta_b -> pooled target |shifts|
        for (g, d) in EP_GRID:
            for db in DELTA_BS:
                for pn in perturb_names:
                    pj = li[pn]
                    ep = run_episode(C, mono_in, g, d, driven, pj, db,
                                     drive_weights=BUMP_W)
                    tg = targets_of[pn]
                    nt = [j for j in range(len(names))
                          if j != pj and j not in tg]
                    f0sh = ep["f0_stim"] - ep["f0_base"]
                    dmpsh = ep["damp_stim"] - ep["damp_base"]
                    for j in tg:
                        pert_rows.append(dict(
                            gain=g, drive=d, delta_b=db, perturbed=pn,
                            target=names[j],
                            f0_base=ep["f0_base"][j], f0_stim=ep["f0_stim"][j],
                            f0_shift=f0sh[j], damp_base=ep["damp_base"][j],
                            damp_stim=ep["damp_stim"][j],
                            damp_shift=dmpsh[j]))
                    pert_rows.append(dict(
                        gain=g, drive=d, delta_b=db, perturbed=pn,
                        target=f"NON-TARGET (mean of {len(nt)})",
                        f0_base=float(np.nanmean(ep["f0_base"][nt])),
                        f0_stim=float(np.nanmean(ep["f0_stim"][nt])),
                        f0_shift=float(np.nanmean(f0sh[nt])),
                        damp_base=float(np.nanmean(ep["damp_base"][nt])),
                        damp_stim=float(np.nanmean(ep["damp_stim"][nt])),
                        damp_shift=float(np.nanmean(dmpsh[nt]))))
                    a = agg.setdefault((pn, db), dict(
                        t_f0=[], t_f0_abs=[], t_damp=[], t_damp_abs=[],
                        nt_f0=[], nt_damp=[], tone=[]))
                    a["t_f0"].append(nanmean_safe(f0sh[tg]))
                    a["t_f0_abs"].append(nanmean_safe(np.abs(f0sh[tg])))
                    a["t_damp"].append(nanmean_safe(dmpsh[tg]))
                    a["t_damp_abs"].append(nanmean_safe(np.abs(dmpsh[tg])))
                    a["nt_f0"].append(nanmean_safe(f0sh[nt]))
                    a["nt_damp"].append(nanmean_safe(dmpsh[nt]))
                    a["tone"].append(float(np.mean(
                        ep["tone_neuron_stim"][tg])))
                    p = pooled.setdefault(db, dict(f0=[], damp=[]))
                    p["f0"].extend([abs(float(x)) for x in f0sh[tg]
                                    if math.isfinite(x)])
                    p["damp"].extend([abs(float(x)) for x in dmpsh[tg]
                                      if math.isfinite(x)])
        for (pn, db) in sorted(agg):
            a = agg[(pn, db)]
            pert_summary.append(dict(
                perturbed=pn, delta_b=db,
                t_f0=float(np.mean(a["t_f0"])),
                t_f0_abs=float(np.mean(a["t_f0_abs"])),
                t_damp=float(np.mean(a["t_damp"])),
                t_damp_abs=float(np.mean(a["t_damp_abs"])),
                nt_f0=float(np.mean(a["nt_f0"])),
                nt_damp=float(np.mean(a["nt_damp"])),
                tone=float(np.mean(a["tone"]))))
        print(f"episodes: {len(EP_GRID) * len(DELTA_BS) * len(perturb_names)} "
              f"runs in {time.time() - t_ep:.0f} s")
        print("perturbation summary (means over the "
              f"{len(EP_GRID)} episode grid points):")
        for r in pert_summary:
            print(f"  {r['perturbed']} Δb={r['delta_b']:g}: target Δf0 "
                  f"{sfmt(r['t_f0'])} Hz (|Δ| {fmt(r['t_f0_abs'])}), target "
                  f"Δdamping {sfmt(r['t_damp'], 1)} ms (|Δ| "
                  f"{fmt(r['t_damp_abs'], 1)}); non-target Δf0 "
                  f"{sfmt(r['nt_f0'])} Hz, Δdamping {sfmt(r['nt_damp'], 1)} "
                  f"ms; mean tone in targets {fmt(r['tone'])}")
        print("DELTA_B = 0 CONTROL (pooled over all episodes and targets):")
        for db in DELTA_BS:
            p = pooled[db]
            print(f"  Δb={db:g}: mean |Δf0| = "
                  f"{float(np.mean(p['f0'])):.3f} Hz, mean |Δdamping| = "
                  f"{float(np.mean(p['damp'])):.1f} ms "
                  f"({len(p['f0'])} finite target shifts)")
        s06 = [r for r in pert_summary if r["delta_b"] == 0.06]
        s00 = [r for r in pert_summary if r["delta_b"] == 0.0]
        if s06 and s00:
            pert_headline = " Perturbation: " + "; ".join(
                f"stimulating {r['perturbed']} at Δb = 0.06 moved its "
                f"targets' f0 by {r['t_f0']:+.2f} Hz and damping by "
                f"{r['t_damp']:+.1f} ms on average (non-targets "
                f"{r['nt_f0']:+.2f} Hz / {r['nt_damp']:+.1f} ms)"
                for r in s06) + "."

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
                           want_trace=True, drive_weights=BUMP_W)
        info = (f"gain γ = {g:g}, drive = {d:g} — regime {r['regime']}; "
                f"mean rate {r['mean_rate']:.1f} Hz; network f0 "
                f"{fmt(r['net_f0'], 1)} Hz; mean coherence "
                f"{fmt(r['mean_coh'], 3)} (spread {fmt(r['spread'], 3)}); "
                f"Spearman(S, coherence) = {fmt(r['rho_S_real'])} "
                f"(shuffled {fmt(r['rho_S_shuf'])}). Δb = 0.")
        rep_runs.append(dict(
            label=" · ".join(rep_labels[key]) +
                  f" — gain {g:g}, drive {d:g} ({r['regime']})",
            info=info, spikes=full["spikes"], v_trace=full["v_trace"],
            tmax=int(T_TOTAL), marks=[PULSE_T],
            sel=list(range(len(names)))))
        print(f"representative run: {rep_runs[-1]['label']}")
        print("  driven hDeltaH rates (bump shape check): " +
              ", ".join(f"{n} {full['rates'][li[n]]:.1f} Hz (w "
                        f"{BUMP_W[input_names.index(n)]:.2f})"
                        for n in input_names))

    # One representative episode run per FB4Y instance (Saul, 2026-12-10:
    # all FB4Y can be excited), at the partial EP_GRID point with the
    # largest coherence spread, as v7 chose its single episode point.
    if not single and perturb_names:
        ep_candidates = [k for k in EP_GRID
                         if grid.get(k, {}).get("regime") == "partial"]
        if ep_candidates:
            ep_key = max(ep_candidates, key=lambda k: grid[k]["spread"])
        else:
            ep_key = (20.0, 10.0)
        g, d = ep_key
        for ep_pert in perturb_names:
            pj = li[ep_pert]
            ep = run_episode(C, mono_in, g, d, driven, pj, 0.06,
                             want_trace=True, drive_weights=BUMP_W)
            tg = targets_of[ep_pert]
            nt = [j for j in range(len(names)) if j != pj and j not in tg]
            sel = [pj] + tg[:2] + nt[:1]
            info = (f"Perturbation episode: {ep_pert} ({classes[ep_pert]}) "
                    f"stimulated with +{EP_EXTRA_I:g} current units during "
                    f"1500–2500 ms, at gain γ = {g:g}, drive = {d:g}, "
                    f"Δb = 0.06. Chart selection: the perturbed neuron, its "
                    f"targets {[names[j] for j in tg[:2]]}, and non-target "
                    f"{names[nt[0]]} — use + downstream to add all "
                    f"{len(tg)} targets. {ep_pert} fired at "
                    f"{ep['pert_rate_base']:.1f} Hz in the baseline window "
                    f"and {ep['pert_rate']:.1f} Hz while stimulated; mean "
                    f"tone across all neurons in the stimulation window "
                    f"was {ep['tone_stim']:.2f} (tone = 1 ↔ a steady 20 Hz "
                    f"monoaminergic input rate).")
            rep_runs.append(dict(
                label=f"perturbation episode — {ep_pert} stimulated "
                      f"(gain {g:g}, drive {d:g}, Δb = 0.06)",
                info=info, spikes=ep["spikes"], v_trace=ep["v_trace"],
                tmax=int(EP_T), marks=[EP_STIM[0], EP_STIM[1]], sel=sel))
            print(f"representative episode: {rep_runs[-1]['label']}")

    if (DEFAULT_GAIN, DEFAULT_DRIVE) in grid:
        pert = grid[(DEFAULT_GAIN, DEFAULT_DRIVE)]["pert"]
        dec = "; ".join(
            f"{t}: decay {('%.0f ms' % v[0]) if v[0] is not None else 'not fittable'}"
            f" (peak {v[1]:.1f} mV)" for t, v in pert["decay"].items())
        print(f"FB5U pulse at the v2 operating point: max |excess| "
              f"{pert['max_abs_excess']:.1f} spikes, FB5U excess "
              f"{pert['fb5u_excess']:+.1f}; envelope decay — {dec}")

    # ---------------------------------------------------------------- outputs
    sweep_path = os.path.join(OUTDIR, "phase5-sim-v8-sweep.csv")
    with open(sweep_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gain", "drive", "regime", "mean_rate_hz",
                    "network_f0_hz", "mean_coherence", "coherence_spread_iqr",
                    "spearman_S_real", "spearman_S_shuffled",
                    "spearman_G_real", "spearman_S_gated_real",
                    "spearman_S_gated_shuffled", "n_gated_pairs",
                    "pci_ach_k2_bin4ms", "pci_ach_density",
                    "pci_ach_k1p5_bin4ms", "pci_ach_k3_bin4ms",
                    "pci_ach_k2_bin2ms", "pci_ach_k2_bin8ms"])
        for gain in gains:
            for drive in drives:
                r = grid[(gain, drive)]
                w.writerow([f"{gain:g}", f"{drive:g}", r["regime"],
                            f"{r['mean_rate']:.2f}", fmt(r["net_f0"], 2),
                            fmt(r["mean_coh"], 4), fmt(r["spread"], 4),
                            fmt(r["rho_S_real"]), fmt(r["rho_S_shuf"]),
                            fmt(r["rho_G_real"]), fmt(r["rho_S_gated"]),
                            fmt(r["rho_S_gated_shuf"]), r["n_gated"],
                            fmt(r["pci"], 4), fmt(r["pci_density"], 4),
                            fmt(r["pci_sens"][(1.5, 4.0)], 4),
                            fmt(r["pci_sens"][(3.0, 4.0)], 4),
                            fmt(r["pci_sens"][(2.0, 2.0)], 4),
                            fmt(r["pci_sens"][(2.0, 8.0)], 4)])
    print(f"wrote {sweep_path} ({len(grid)} rows)")

    pairs_path = os.path.join(OUTDIR, "phase5-sim-v8-pairs.csv")
    with open(pairs_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "a", "b", "S_post", "G", "E_post", "S_rank",
                    "rate_a_hz", "rate_b_hz", "n_points_ranked",
                    "standout_fraction", "mean_coh_rank", "mean_coherence",
                    "basis"])
        for r in pair_rows:
            w.writerow([r["pair"], r["a"], r["b"], f"{r['S_post']:.4f}",
                        f"{r['G']:.4f}", f"{r['E_post']:.4f}", r["S_rank"],
                        fmt(r["rate_a"], 2), fmt(r["rate_b"], 2),
                        r["n_gated"],
                        fmt(r["standout_fraction"], 3),
                        fmt(r["mean_coh_rank"], 2),
                        fmt(r["mean_coherence"], 4),
                        "partial" if partial_keys else "fallback-nonsilent"])
    print(f"wrote {pairs_path} ({len(pair_rows)} rows)")

    pert_path = os.path.join(OUTDIR, "phase5-sim-v8-perturbations.csv")
    with open(pert_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gain", "drive", "delta_b", "perturbed", "target",
                    "f0_baseline_hz", "f0_stim_hz", "f0_shift_hz",
                    "damping_baseline_ms", "damping_stim_ms",
                    "damping_shift_ms"])
        for r in pert_rows:
            w.writerow([f"{r['gain']:g}", f"{r['drive']:g}",
                        f"{r['delta_b']:g}", r["perturbed"], r["target"],
                        fmt(r["f0_base"], 2), fmt(r["f0_stim"], 2),
                        fmt(r["f0_shift"], 2), fmt(r["damp_base"], 1),
                        fmt(r["damp_stim"], 1), fmt(r["damp_shift"], 1)])
    print(f"wrote {pert_path} ({len(pert_rows)} rows)")

    if not single:
        png_path = os.path.join(OUTDIR, "phase5-sim-v8-regime-map.png")
        make_regime_map(grid, png_path, input_names, len(names),
                        len(pair_recs))
        print(f"wrote {png_path}")

    params_text = (
        f"STEADY INPUT: {len(input_names)} neurons receive tonic bump "
        f"drive for the whole run — {', '.join(input_names)} with bump "
        f"weights {[round(float(w), 2) for w in BUMP_W]} (peak = drive "
        "value). No other neuron receives external input. They are "
        "marked [steady input] in the neuron list and selectable via "
        "the 'steady input neurons' quick-select chip. "
        "Model: Izhikevich simple model, regular-spiking parameters for "
        "every neuron (a=0.02, b=0.2 baseline, c=−65, d=8)" + fn(3)
        + " — integrators "
        "by design, so any resonance is loop-born. dt = 0.5 ms, "
        "two-half-step voltage update. NETWORK ACCOUNTING: the dataset "
        f"has {len(neurons)} neurons, all labelled in {TX_SOURCE} "
        "(341 Codex aggregation, 67 family-match, 4 identity, "
        "2 literature, 3 assumed-glutamate entries flagged in the "
        f"provenance file); {len(excluded)} excluded. "
        f"Simulated: {len(names)} neurons, "
        f"{len(pair_recs)} of the {len(rp["pairs"])} reciprocal pairs. FAST COUPLING: "
        "sign(transmitter of source) × |w| × gain γ" + fn(4)
        + "; ACh +1, Glu −1 "
        "(GluCl convention), GABA −1. Synapses: exponential current, "
        f"tau_syn = {TAU_SYN:g} ms. MONOAMINE → b MODULATION: dopamine / "
        "serotonin / octopamine neurons send NO fast coupling. Each "
        "neuron j has a tone m_j — a leaky integral (TAU_M = "
        f"{TAU_M:g} ms) of the summed spike train of j's monoaminergic "
        "presynaptic partners (partners = nonzero W edge; tone not "
        "weighted by |w|); each input spike adds "
        f"{TONE_Q:g}, so a steady 20 Hz total input rate gives "
        "m_j = 1. Neuron j integrates with b_j = 0.2 + Δb·m_j" + fn(6)
        + " at every "
        "step. Δb ∈ {0, 0.03, 0.06} is swept in the perturbation "
        "episodes; the main sweep runs at Δb = 0, where monoamine "
        "neurons are inert downstream (the built-in control). INPUT "
        "SELECTION (tonic drive, whole run): "
        f"{', '.join(input_names)}. PERTURBATION: one monoamine neuron "
        f"at a time ({', '.join(perturb_names)}), +{EP_EXTRA_I:g} "
        "current units for 1000 ms (1500–2500 ms) after a 1000 ms "
        "baseline window (500–1500 ms), then 1000 ms recovery; episodes "
        "run on the v3 partial-band grid points crossed with Δb. "
        "DAMPING PROXY" + fn(13) + ": the first lag at which the normalised "
        "autocorrelation of the mean-centred voltage window falls "
        "below 1/e (window length if it never does; NaN if the window "
        "has zero variance). SWEEP: gain γ × drive, "
        f"{len(grid)} points, real W and shuffled-W control "
        "(off-diagonal coupling values permuted, seed 7) at every "
        "point. Protocol per sweep run: 3000 ms; 500 ms transient "
        "discarded; steady window 500–2000 ms for spectra and "
        "coherence; at 2000 ms one extra pulse (+15 units, 10 ms) to "
        "FB5U. REGIME DEFINITIONS" + fn(11)
        + " (from the real-W run at each point): "
        "silent = mean steady-window rate across the network &lt; 1 Hz; "
        f"locked = mean peak pair coherence ≥ 0.98; otherwise partial. "
        f"Coherence spread = IQR of the {len(pair_recs)} pair "
        "coherences. W rebuilt from the 417-neuron prepost3 "
        "parsed_graph.json with the Phase 02 rule" + fn(1)
        + "; S computed in-script from the same pairs. S" + fn(2)
        + " and P are readouts compared "
        "afterwards — they never enter the dynamics.")

    params_text += (
        " INPUT PROFILE (v8, as v7): the tonic drive reaches the eight "
        "hDeltaH instances through a Gaussian bump" + fn(5)
        + " over their true "
        "column order C1..C8 (sigma 1.5 columns, centred between C4 "
        "and C5, peak-normalised; weights ~ [0.07, 0.26, 0.64, 1.00, "
        "1.00, 0.64, 0.26, 0.07], sum 3.94 vs 8 flat). The sweep's "
        "drive value is the PEAK drive. PERTURB QUEUE (v8): the 4 "
        "FB4Y instances only; the other 61 monoamine instances "
        "(45 of them PFR_a/PFR_b dopamine) modulate b if recruited "
        "but are not stimulated. Stored dashboard traces are "
        "downsampled to 1 point / 4 ms, rounded to 0.1 mV; all "
        "analysis used the full 0.5 ms traces. PCI GRID" + fn(15)
        + ": one simulation-analogue perturbational complexity "
        "value per sweep grid point (real W), FB5U pulse as the "
        "perturbation, 166 ACh neurons as the readout; the only "
        "PCI number in this dashboard.")
    pert_note = (
        "Each episode stimulates ONE FB4Y instance (+10 current "
        "units, 1500–2500 ms) and reads the f0 / damping shifts of its "
        "postsynaptic targets (baseline window 500–1500 ms vs "
        "stimulation window), averaged over the 9 episode grid points "
        "(the v3 partial band). At Δb = 0 the same stimulation must "
        "move nothing downstream — that row is the control. Full "
        "per-episode, per-target numbers are in "
        "phase5-sim-v8-perturbations.csv."
        if not single else
        "Episodes are skipped in --single mode; run the full sweep "
        "for the perturbation table.")

    # PFx/PFR activity under bump drive (console report): mean steady
    # rate by family at the v2 operating point and over partial points.
    def family_of(n):
        m = re.match(r"(PFN[a-z]|PFR|PFL\d|hDelta[A-Z]|FB\d[A-Z]+)", n)
        return m.group(1) if m else n.split("_")[0]
    fam_members = {}
    for i, n in enumerate(names):
        fam_members.setdefault(family_of(n), []).append(i)
    print("family mean steady rates (Hz): v2 point / partial-point mean")
    for fam in sorted(fam_members):
        mem = fam_members[fam]
        r_v2 = float(np.mean(grid[(DEFAULT_GAIN, DEFAULT_DRIVE)]["rates"][mem])) \
            if (DEFAULT_GAIN, DEFAULT_DRIVE) in grid else float("nan")
        r_part = float(np.mean([np.mean(grid[k]["rates"][mem])
                                for k in basis_keys])) if basis_keys else float("nan")
        print(f"  {fam:8s} n={len(mem):3d}  {r_v2:6.2f} / {r_part:6.2f}")

    adjacency = {
        "down": [[int(j) for j in np.where(sub_w[:, i] != 0.0)[0]]
                 for i in range(len(names))],
        "up": [[int(j) for j in np.where(sub_w[i, :] != 0.0)[0]]
               for i in range(len(names))],
    }
    html_path = os.path.join(OUTDIR, "phase5-sim-v8-dashboard.html")
    nbytes = build_dashboard(
        html_path, names, classes, provenance, params_text,
        headline_sweep + pert_headline,
        (f"Per-pair statistics are computed over {basis_label}. The "
         f"rate columns are each neuron's mean firing rate over those "
         f"points. A pair is ranked only at points where BOTH neurons "
         f"fire at 1 Hz or more: 'mean coherence rank' is its average "
         f"position when the firing pairs at each point are ordered "
         f"by coherence (1 = highest), and 'standout fraction' is the "
         f"share of its ranked points where it placed in the top 5. "
         f"Pairs whose neurons never both fire are marked (silent) "
         f"and get no rank — coherence between two quiet traces "
         f"reads 1.000 without any synchrony, so ranking them would "
         f"swamp the table." + standout_note),
        pair_rows, grid, rep_runs, pair_rows[:5], pert_note, pert_summary,
        len(rp["pairs"]), adjacency=adjacency,
        input_idx=[int(i) for i in driven],
        input_weights=[float(w) for w in BUMP_W])
    print(f"wrote {html_path} ({nbytes} bytes)")
    print(f"total elapsed: {time.time() - t_start:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
