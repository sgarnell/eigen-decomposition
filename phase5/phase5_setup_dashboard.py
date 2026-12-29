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
Optional, for the 3D active-neuron panel (hemibrain skeletons):
    data/raw_coordinates/hemibrain_coordinates_417.json.gz
                            (in the repo data/ folder — future
                            coordinate files, e.g. a synapse point
                            cloud, go there too. The .gz is used
                            as-is, no unpacking; any *.json.gz or
                            *.json name in that folder is accepted,
                            exact name preferred. Also searched:
                            ./data/raw_coordinates/, raw_coordinates/
                            beside this script, beside this script,
                            then --data-dir variants. If absent the
                            panel says exactly where to put it —
                            never a silent blank)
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

One run = 3000 ms by default (duration control 3000 -> 60000 ms),
dt 0.5 ms. Windows anchored (same as v8 PCI): baseline
500 -> 2000 ms, perturbation starts 2000 ms, response
2000 -> 3000 ms, however long the run. PCI readout is FIXED
(ACh neurons only, k = 2, 4 ms bins) so every single-shot run is
comparable to the v8 PCI grid. Recurring perturbation
(optogenetic-style repeated pulses until run end, Saul
2026-12-15) has no single response window, so PCI is not
calculated in that mode (n/a, stated in the UI).
Every other knob is declared in the UI; defaults = v8 operating
point (gain 20, drive 10, bump, FB5U pulse, delta_b 0, noise 0).

MERGED TOOL (2026-12-14, Saul): this dashboard also carries the
static v8 dashboard's reference material (protocol / parameters /
network accounting, regime map + PCI grid, 17-entry codex with references) and
multi-run combined statistics over selected history runs (pairs
table). The static v8 dashboard remains the declared-protocol
record; numbers combined here always print their exact run
selection. Input channels (2026-12-14, Saul, Option C hybrid):
the tonic input set is a named channel from input_channels.json
(explicit neuron name lists, vetted; beside this script, ./data/,
or the --data-dir folder; seeded on first run). Parser rules in
this script are discovery heuristics ONLY: the dataset browser
groups names by family, and "add as channel" resolves the explicit
list once and writes it to the file. Runs never parse names, so a
new dataset cannot break the simulator — a channel whose neurons
are absent is listed as disabled with the missing names.
Each saved run JSON stores per-neuron rates and
per-reciprocal-pair coherence, so combining is arithmetic on
stored values; old run files are backfilled by one re-run.
Inhibition (anesthetic) channel (2026-12-14, Bruno's spec via
Saul): a per-transmitter-class impact factor scales synaptic
effect (gamma * w * impact(source class, t)); W is untouched.
Excitatory (ACh) transmission impaired strongly, inhibitory
(Glu/GABA) little, adjustable per class; gaboxadol enhances GABA
impact (opposite-mechanism control); ketamine modelled as
glutamate-impact suppression (declared assumption, mechanism
unsure). Dose normalised 0 -> 1 with EC50 in 0 -> 1 (Bruno's
preference), Hill dose-response, onset-delay + ramp parameters
(real onset seconds / washout minutes, declared time compression
to sim ms). Monoamine release NOT affected (tone/delta_b
unscaled). Driven input current scaled per driven neuron's class.
"""
import argparse
import base64
import gzip
import json
import math
import os
import re
import sys
import threading
import time
import webbrowser
from array import array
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
B0 = RS["b"]         # b_j = B0 + delta_b * m_j/(1+m_j) [17]
SIGN = {"acetylcholine": +1.0, "glutamate": -1.0, "gaba": -1.0}
MONO = {"dopamine", "serotonin", "octopamine"}  # modulate b, no fast sign
TAU_M = 250.0                       # ms, monoamine tone time constant
TONE_Q = 1.0 / (20.0 * TAU_M / 1000.0)   # per-spike tone increment = 0.2

# Izhikevich settings per transmitter class (Saul, 2026-12-17):
# every parameter is a guess until recordings lock the defaults,
# so they are accessible in the UI; factory defaults are RS for
# every class (identical, declared), reset always available, and
# Saul can save his own locked defaults beside the script.
IZH_CLASSES = (("acetylcholine", "ACh"), ("glutamate", "Glu"),
               ("gaba", "GABA"), ("dopamine", "DA"),
               ("serotonin", "SER"))
IZH_PRESETS = {
    "RS":  dict(a=0.02, b=0.2,  c=-65.0, d=8.0),
    "IB":  dict(a=0.02, b=0.2,  c=-55.0, d=4.0),
    "CH":  dict(a=0.02, b=0.2,  c=-50.0, d=2.0),
    "FS":  dict(a=0.1,  b=0.2,  c=-65.0, d=2.0),
    "LTS": dict(a=0.02, b=0.25, c=-65.0, d=2.0),
}
IZH_RANGES = {"a": (0.001, 0.5), "b": (0.0, 0.5),
              "c": (-80.0, -40.0), "d": (0.0, 20.0)}


def default_izhikevich():
    return {cls: dict(RS) for cls, _ in IZH_CLASSES}


def validate_izhikevich(raw):
    """Per-class a/b/c/d table; missing class/param = RS default
    (legacy configs), out-of-range = named refusal."""
    table = default_izhikevich()
    if raw is None:
        return table
    if not isinstance(raw, dict):
        raise ValueError("izhikevich settings must be a table by "
                         "transmitter class")
    labels = dict(IZH_CLASSES)
    for cls in raw:
        if cls not in labels:
            raise ValueError(f"unknown transmitter class {cls!r} in "
                             f"izhikevich settings")
        if not isinstance(raw[cls], dict):
            raise ValueError(f"izhikevich settings for {labels[cls]} "
                             f"must be a/b/c/d numbers")
        for k, (lo, hi) in IZH_RANGES.items():
            if k not in raw[cls]:
                continue
            try:
                v = float(raw[cls][k])
            except (TypeError, ValueError):
                raise ValueError(
                    f"Izhikevich {labels[cls]} {k} = "
                    f"{raw[cls][k]!r} is not a number")
            if not (lo <= v <= hi):
                raise ValueError(
                    f"Izhikevich {labels[cls]} {k} = {v:g} out of "
                    f"range ({lo:g} -> {hi:g})")
            table[cls][k] = v
    return table


def izh_desc(cfg):
    """Short flag for history/combined: '' at factory RS + tau 250,
    else the deviations (non-RS settings must never hide)."""
    table = cfg.get("izhikevich") or default_izhikevich()
    labels = dict(IZH_CLASSES)
    devs = []
    for cls, lab in IZH_CLASSES:
        row = table.get(cls, RS)
        if any(abs(row.get(k, RS[k]) - RS[k]) > 1e-12 for k in RS):
            name = next((pn for pn, pv in IZH_PRESETS.items()
                         if all(abs(row.get(k, RS[k]) - pv[k]) < 1e-12
                                for k in RS)), None)
            devs.append(f"{lab}={name}" if name else
                        f"{lab}(a{row['a']:g},b{row['b']:g},"
                        f"c{row['c']:g},d{row['d']:g})")
    tau = cfg.get("tau_m_ms", TAU_M)
    if tau is not None and abs(float(tau) - TAU_M) > 1e-9:
        devs.append(f"tau_m={float(tau):g}ms")
    return (" Izh[" + ", ".join(devs) + "]") if devs else ""


IZH_DEFAULTS_PATH = os.path.join(HERE, "izhikevich_defaults.json")


def load_izh_defaults():
    """Saul's locked defaults beside the script, if saved.
    Returns (settings dict or None, path)."""
    if os.path.isfile(IZH_DEFAULTS_PATH):
        try:
            with open(IZH_DEFAULTS_PATH) as f:
                raw = json.load(f)
            return (dict(izhikevich=validate_izhikevich(
                             raw.get("izhikevich")),
                         tau_m_ms=float(raw.get("tau_m_ms", TAU_M))),
                    IZH_DEFAULTS_PATH)
        except Exception:
            return None, IZH_DEFAULTS_PATH
    return None, IZH_DEFAULTS_PATH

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

# ------------------------------------------- inhibition (anesthetic)
# Bruno's spec (2026-12-14): general anesthetics impair excitatory
# transmission, small effect on inhibitory — apply as known,
# adjustable. Emax per class: impact = 1 - Emax * Hill(dose).
# Negative Emax = impact ENHANCED (gaboxadol, GABA agonist).
# Ketamine mechanism unsure (Bruno): modelled as glutamate-impact
# suppression — declared assumption, flagged in the UI/codex [16].
COMPOUND_PRESETS = {
    "none":       dict(ach=0.0, glu=0.0, gaba=0.0),
    "ethanol":    dict(ach=0.9, glu=0.2, gaba=0.2),
    "isoflurane": dict(ach=0.9, glu=0.2, gaba=0.2),
    "gaboxadol":  dict(ach=0.1, glu=0.1, gaba=-1.0),
    "ketamine":   dict(ach=0.3, glu=0.8, gaba=0.1),
    "custom":     dict(ach=0.9, glu=0.2, gaba=0.2),
}
IMPACT_FLOOR = 0.02
FAST_CLASSES = ("acetylcholine", "glutamate", "gaba")


def inhib_impacts(cfg):
    """Full-effect impact factor per fast class for a config.
    Hill(dose) = dose^n / (EC50^n + dose^n); impact =
    max(floor, 1 - Emax * Hill). Compound none -> all 1."""
    if cfg.get("inhib_compound", "none") == "none":
        return {c: 1.0 for c in FAST_CLASSES}
    dose = cfg["inhib_dose"]; ec50 = cfg["inhib_ec50"]
    n = cfg["inhib_hill"]
    if dose <= 0:
        hill = 0.0
    elif ec50 <= 0:
        hill = 1.0
    else:
        hill = dose ** n / (ec50 ** n + dose ** n)
    emax = {"acetylcholine": cfg["inhib_emax_ach"],
            "glutamate": cfg["inhib_emax_glu"],
            "gaba": cfg["inhib_emax_gaba"]}
    return {c: max(IMPACT_FLOOR, 1.0 - emax[c] * hill)
            for c in FAST_CLASSES}


# Background-noise class components [16] (Saul, 2026-12-17):
# injected noise substitutes background synaptic bombardment from
# outside the modelled set; its variance is split by transmitter
# class in the proportions of the loaded dataset, each component
# scaled by that class's impact factor, monoamine spared (1).
# sigma_eff(t) = sigma * sqrt(sum_c frac_c * impact_c(t)^2).
# Declared best-effort: exact only if ALL neurons innervating the
# NOI set were included, which they are not; the approximation
# improves with larger datasets.
NOISE_CLASSES = ("acetylcholine", "glutamate", "gaba", "monoamine")
CLASS_FRACTIONS = None   # set when a Network is built


def class_fractions(classes, names):
    n = max(1, len(names))
    counts = {c: 0 for c in NOISE_CLASSES}
    for nm in names:
        cls = classes.get(nm)
        key = "monoamine" if cls in MONO else cls
        if key in counts:
            counts[key] += 1
    return {c: counts[c] / n for c in NOISE_CLASSES}


def noise_factor(full_impacts, fractions, r=1.0):
    """sigma_eff/sigma at onset-ramp fraction r (0 -> 1)."""
    if not fractions:
        return 1.0
    var = fractions.get("monoamine", 0.0)  # impact 1, spared
    for c in FAST_CLASSES:
        imp = 1.0 - (1.0 - full_impacts.get(c, 1.0)) * r
        var += fractions.get(c, 0.0) * imp * imp
    return math.sqrt(var)


def inhib_desc(cfg):
    comp = cfg.get("inhib_compound", "none")
    if not comp or comp == "none":
        return "none"
    return f"{comp} dose {cfg.get('inhib_dose', 0):g}"


DEFAULT_CONFIG = dict(
    gain=20.0, delta_b=0.0,
    tone_saturation="hill",       # occupancy m/(1+m) [17]; legacy
                                  # configs lack this -> delta_b doubled
    legacy_delta_b_doubled=False,
    noise_sigma=0.0, noise_seed=1,
    channels=None,                # list of channel objects (2026-12-19):
                                  # {name, enabled, neurons, profile,
                                  # coordinate, drive, bump_centre,
                                  # bump_sigma, two_patch}; None ->
                                  # default single hDeltaH bump, drive 10.
                                  # Gain/delta_b stay global.
    pert_type="FB5U",             # cell type (parser family) or "none"
    pert_instance="All",          # "All" or one neuron name of that type
    pert_neurons=None,            # resolved explicit list (self-describing)
    pert_amp=15.0,                # extra current units (episode v8 used 10)
    pert_dur=10.0,                # ms pulse width (episode default 1000)
    duration_ms=3000.0,           # total run length 3000 -> 60000 ms
    recurring=False,              # repeat perturbation until run end
    off_interval_ms=1000.0,       # gap between recurring pulses (off)
    interval_ms=1010.0,           # derived period = pert_dur + off
    save_traces_csv=False,
    inhib_compound="none",        # none|ethanol|isoflurane|gaboxadol|
                                  # ketamine|custom (Bruno, 2026-12-14)
    inhib_dose=0.0,               # normalised dose 0 -> 1
    inhib_ec50=0.5,               # EC50 in 0 -> 1 (Bruno's preference)
    inhib_hill=2.0,               # Hill slope
    inhib_onset_ms=0.0,           # drug onset delay (0 = whole run)
    inhib_ramp_ms=250.0,          # onset ramp duration (smoothstep)
    inhib_emax_ach=0.9,           # per-class Emax (adjustable)
    inhib_emax_glu=0.2,
    inhib_emax_gaba=0.2,
    inhib_impact=None,            # full-effect impacts (recorded)
    noise_scaling="class_components",  # [16] (2026-12-17)
    noise_class_fractions=None,   # dataset class proportions
    noise_sigma_eff_full=None,    # sigma at full effect (recorded)
    izhikevich=None,              # per-class a/b/c/d; None -> RS all
    tau_m_ms=250.0,               # monoamine tone decay 50 -> 2000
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
        zmap = {}
        for p in pg["pairs"]:
            zmap[(p["source"], p["target"])] = (p["pre_z"], p["post_z"])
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
        self.class_fractions = class_fractions(classes, self.names)
        global CLASS_FRACTIONS
        CLASS_FRACTIONS = self.class_fractions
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
        # reciprocal pairs (regime coherence, as v8) + S_post table.
        # Canonical pair order = pair_ij order; saved run files store
        # pair_coherence in this order plus pair identity/S per pair.
        nz = self.sub_w != 0.0
        # Reciprocal = both directed edges present in the parsed
        # graph (zmap), as v8 pair_recs: 1,157 pairs. (20 of them
        # have w = 0 one way, so a nonzero-W test would give 1,137.)
        self.pairs = []
        seen = set()
        for (a, b) in zmap:
            if (b, a) in zmap and (b, a) not in seen \
                    and a in self.li and b in self.li:
                seen.add((a, b))
                i, j = self.li[a], self.li[b]
                w_ab = self.sub_w[j, i]   # W[to, from]: a -> b
                w_ba = self.sub_w[i, j]
                G = math.sqrt(abs(w_ab) * abs(w_ba))
                E = math.sqrt(zmap[(a, b)][1] * zmap[(b, a)][1])
                self.pairs.append(dict(a=a, b=b, a_idx=i, b_idx=j,
                                       S_post=G * E))
        self.pairs.sort(key=lambda r: -r["S_post"])
        for rank, rec in enumerate(self.pairs, 1):
            rec["S_rank"] = rank
        self.pair_ij = [(r["a_idx"], r["b_idx"]) for r in self.pairs]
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


# ------------------------------------------- input channels (Option C)
# Parser rules are DISCOVERY HEURISTICS ONLY (Saul, 2026-12-14):
# they group dataset names into families for the read-only browser.
# "Add as channel" resolves the explicit neuron list ONCE and writes
# it to input_channels.json; runs never parse names. A wrong rule
# shows up as a visibly wrong list before any run depends on it.
# Maintenance loop: delete the bad channel, fix that family's rule
# below, re-add. Adding a family = adding one row. Rules are tried
# in order; first match wins; no match -> "unparsed" group (visible,
# never silently mis-grouped). Each rule: (rule_id, regex with one
# capture group = family name).
PARSER_RULES = [
    ("hDelta", r"^(hDelta[A-Z])_"),                    # hDeltaH_07_C4_1
    ("FB",     r"^(FB\d+[A-Z]+)(?:\([^)]*\))?_"),     # FB4Y(EB/NO1)_L_1 -> FB4Y
    ("PFR",    r"^(PFR)(?:_[a-z])?(?:\([^)]*\))?_"),   # PFR_a(PB11a)_L1_.. -> PFR
    ("PFL",    r"^(PFL\d+)(?:\([^)]*\))?_"),          # PFL3(PB12c)_.. -> PFL3
    ("PFN",    r"^(PFN[a-z])(?:\([^)]*\))?_"),         # PFNd(PB04)_.. -> PFNd
    ("EPG",    r"^(EPGt?)(?:\([^)]*\))?_"),          # EPG(PB08)_L1_1 -> EPG
    ("ExR",    r"^(ExR\d+)(?:\([^)]*\))?_"),         # ExR7(ring)_R_1 -> ExR7
    ("ER",     r"^(ER\d+[a-z]?)(?:\([^)]*\))?_"),    # ER3d_.. -> ER3d
    ("generic", r"^([A-Za-z][A-Za-z0-9]*)(?:\([^)]*\))?_"),  # fallback prefix
]
_PARSER_COMPILED = [(rid, re.compile(rx)) for rid, rx in PARSER_RULES]


def parse_family(name):
    """(family, rule_id) for a neuron name, or (None, None)."""
    for rid, rx in _PARSER_COMPILED:
        m = rx.match(name)
        if m:
            return m.group(1), rid
    return None, None


def dataset_families(names):
    """Browser grouping: [{family, rule, neurons:[...]}] + unparsed.
    hDeltaH sorted by column (bump order); others alphabetical."""
    groups = {}
    unparsed = []
    for nm in names:
        fam, rid = parse_family(nm)
        if fam is None:
            unparsed.append(nm)
        else:
            g = groups.setdefault(fam, dict(family=fam, rule=rid,
                                            neurons=[]))
            g["neurons"].append(nm)
    for g in groups.values():
        if g["family"] == "hDeltaH":
            g["neurons"].sort(
                key=lambda nm: int(re.search(r"_C(\d+)_", nm).group(1))
                if re.search(r"_C(\d+)_", nm) else 99)
        else:
            g["neurons"].sort()
    out = [groups[k] for k in sorted(groups)]
    if unparsed:
        out.append(dict(family="unparsed", rule=None,
                        neurons=sorted(unparsed)))
    return out


# Seed channels: explicit lists resolved from the loaded dataset by
# the parser at first creation (never hard-coded name lists).
SEED_CHANNELS = [("hDeltaH bump", "hDeltaH", "bump"),
                 ("hDeltaH flat", "hDeltaH", "flat"),
                 ("hDeltaA flat", "hDeltaA", "flat"),
                 ("hDeltaI flat", "hDeltaI", "flat"),
                 ("PFR flat", "PFR", "flat"),
                 ("FB4Y flat", "FB4Y", "flat")]


def infer_coordinate(neurons, profile, name=""):
    """Bump coordinate metadata for a channel (Saul, 2026-12-14:
    wrong bump values impossible by design — the channel declares
    its coordinate type, per-neuron positions and valid range, and
    the UI/server clamp centre/sigma to that range).
    Flat channels: type none, no bump controls. Bump channels:
    _C<n>_ column tags (FB/hDelta/vDelta pattern, 8 or 9 columns)
    give linear positions; otherwise list order 1..N, flagged
    list-order-assumed (geometry assumed, editable in the file)."""
    if profile != "bump":
        return dict(type="none", positions={}, range=None,
                    unit=None, positions_source="declared")
    tags = [re.search(r"_C(\d+)_", nm) for nm in neurons]
    if neurons and all(tags):
        pos = {nm: int(m.group(1)) for nm, m in zip(neurons, tags)}
        return dict(type="linear", positions=pos,
                    range=[min(pos.values()), max(pos.values())],
                    unit="columns",
                    positions_source=("declared" if name == "hDeltaH bump"
                                      else "parser-guess"))
    pos = {nm: i + 1 for i, nm in enumerate(neurons)}
    return dict(type="linear", positions=pos,
                range=[1, max(1, len(neurons))], unit="columns",
                positions_source="list-order-assumed")


def valid_coordinate(coord, neurons, profile):
    """Sanitise a coordinate block from file/API; None if unusable."""
    if not isinstance(coord, dict):
        return None
    if profile != "bump":
        return dict(type="none", positions={}, range=None,
                    unit=None, positions_source="declared")
    if coord.get("type") not in ("linear", "circular"):
        return None
    pos = coord.get("positions")
    if not isinstance(pos, dict) or not all(
            nm in pos and isinstance(pos[nm], (int, float))
            for nm in neurons):
        return None
    rng = coord.get("range")
    if coord["type"] == "circular":
        rng = [0, 360]
    elif not (isinstance(rng, list) and len(rng) == 2
              and all(isinstance(x, (int, float)) for x in rng)
              and rng[0] <= rng[1]):
        vals = [pos[nm] for nm in neurons]
        rng = [min(vals), max(vals)]
    return dict(type=coord["type"],
                positions={nm: float(pos[nm]) for nm in neurons},
                range=[float(rng[0]), float(rng[1])],
                unit=coord.get("unit") or
                ("degrees" if coord["type"] == "circular" else "columns"),
                positions_source=coord.get("positions_source")
                or "declared")


def seed_channels(names):
    fams = {g["family"]: g for g in dataset_families(names)}
    today = time.strftime("%Y-%m-%d")
    out = []
    for cname, fam, profile in SEED_CHANNELS:
        g = fams.get(fam, dict(rule="seed", neurons=[]))
        out.append(dict(name=cname, neurons=list(g["neurons"]),
                        profile=profile, enabled=(cname == "hDeltaH bump"),
                        drive=10.0, bump_centre=4.5, bump_sigma=1.5,
                        two_patch="off",
                        coordinate=infer_coordinate(g["neurons"],
                                                    profile, cname),
                        generated_by=f"seed (parser rule {g['rule']})",
                        added=today,
                        note="seeded channel; explicit list resolved "
                             "from the 417-neuron prepost3 dataset"))
    return out


def channels_file_path():
    """input_channels.json: beside script, ./data/, --data-dir.
    Returns (path, exists). Creation target is beside the script."""
    for d in (HERE, os.path.join(HERE, "data"), DATA_DIR):
        if d:
            cand = os.path.normpath(os.path.join(d, "input_channels.json"))
            if os.path.isfile(cand):
                return cand, True
    return os.path.join(HERE, "input_channels.json"), False


def load_channels(net):
    """Load (or seed+create) the channels file; annotate each
    channel with missing neurons vs the loaded dataset. A channel
    with missing neurons is disabled in the UI, never fatal."""
    path, exists = channels_file_path()
    if exists:
        with open(path) as f:
            channels = json.load(f).get("channels", [])
        # legacy channels without coordinate metadata: infer and
        # rewrite the file so the metadata is explicit from now on
        changed = False
        if not any(ch.get("enabled") for ch in channels):
            for ch in channels:
                if ch.get("name") == "hDeltaH bump":
                    ch["enabled"] = True; changed = True
        for ch in channels:
            for k, v in (("enabled", False), ("drive", 10.0),
                         ("bump_centre", 4.5), ("bump_sigma", 1.5),
                         ("two_patch", "off")):
                if k not in ch:
                    ch[k] = v; changed = True
            coord = valid_coordinate(ch.get("coordinate"),
                                     ch.get("neurons", []),
                                     ch.get("profile"))
            if coord is None:
                coord = infer_coordinate(ch.get("neurons", []),
                                         ch.get("profile"),
                                         ch.get("name", ""))
                changed = True
            ch["coordinate"] = coord
        if changed:
            save_channels(path, channels)
    else:
        channels = seed_channels(net.names)
        save_channels(path, channels)
    return path, annotate_channels(net, channels)


def annotate_channels(net, channels):
    out = []
    for ch in channels:
        ch = dict(ch)
        ch["missing"] = [nm for nm in ch.get("neurons", [])
                         if nm not in net.li]
        ch["disabled"] = bool(ch["missing"]) or not ch.get("neurons")
        out.append(ch)
    return out


def save_channels(path, channels):
    clean = [dict(name=ch["name"], neurons=list(ch["neurons"]),
                  profile=ch["profile"],
                  enabled=bool(ch.get("enabled", False)),
                  drive=float(ch.get("drive", 10.0)),
                  bump_centre=float(ch.get("bump_centre", 4.5)),
                  bump_sigma=float(ch.get("bump_sigma", 1.5)),
                  two_patch=ch.get("two_patch", "off"),
                  coordinate=valid_coordinate(ch.get("coordinate"),
                                              ch["neurons"],
                                              ch["profile"])
                  or infer_coordinate(ch["neurons"], ch["profile"],
                                      ch["name"]),
                  generated_by=ch.get("generated_by", "manual"),
                  added=ch.get("added", time.strftime("%Y-%m-%d")),
                  note=ch.get("note", ""))
             for ch in channels]
    with open(path, "w") as f:
        json.dump(dict(channels=clean), f, indent=1)
    return clean


# -------------------------------------------------------------- simulator
def run_network(net, cfg, driven_idx, drive_weights, pert_idx):
    """One Izhikevich run (v8 core + optional Gaussian noise);
    length cfg duration_ms (default 3000), perturbation single-shot
    at 2000 ms or recurring until run end.

    Noise (Idea B): independent Gaussian current, sigma per neuron
    per step, added to every neuron; seeded for reproducibility.
    sigma = 0 reproduces v8 exactly. Since 2026-12-17 the noise
    variance is split into transmitter-class components in the
    loaded dataset's proportions, each scaled by its class impact
    factor (monoamine spared): sigma_eff(t) = sigma *
    sqrt(sum_c frac_c * impact_c(t)^2) [16]. Injected noise
    substitutes background synaptic bombardment; only the ACh
    component is strongly suppressed by isoflurane. Declared
    best-effort (see NOISE_CLASSES note). Compound none / dose 0:
    unchanged.
    Returns (spike times per neuron [ms], v trace [n, steps],
    monoamine tone m readout dict). Tone recording is readout only;
    dynamics unchanged.
    """
    C, mono_in = net.C, net.mono_in
    n = C.shape[0]
    t_total = float(cfg.get("duration_ms", T_TOTAL))
    steps = int(round(t_total / DT))
    izh = validate_izhikevich(cfg.get("izhikevich"))
    # octopamine (none in this dataset) falls back to RS
    a_vec = np.array([izh.get(net.classes[nm], RS)["a"]
                      for nm in net.names])
    b0_vec = np.array([izh.get(net.classes[nm], RS)["b"]
                       for nm in net.names])
    c_vec = np.array([izh.get(net.classes[nm], RS)["c"]
                      for nm in net.names])
    d_vec = np.array([izh.get(net.classes[nm], RS)["d"]
                      for nm in net.names])
    tau_m = float(cfg.get("tau_m_ms", TAU_M))
    tone_q = 1.0 / (20.0 * tau_m / 1000.0)  # m=1 at steady 20 Hz
    v = np.full(n, -65.0)
    u = b0_vec * -65.0
    i_syn = np.zeros(n)
    decay = math.exp(-DT / TAU_SYN)
    m_tone = np.zeros(n)
    m_decay = math.exp(-DT / tau_m)
    spikes = [[] for _ in range(n)]
    v_trace = np.zeros((n, steps))
    # monoamine tone m readout target set: targets (nonzero W edge)
    # of perturbed monoamine neurons; if the perturbation is fast /
    # non-monoamine or none, all neurons receiving any monoamine
    # input, labelled as such (Saul 2026-12-15).
    pert_mono = [j for j in (pert_idx or [])
                 if net.classes[net.names[j]] in MONO]
    if pert_mono:
        tone_mask = mono_in[:, pert_mono].any(axis=1)
        tone_scope = "targets of perturbed monoamine neurons"
    else:
        tone_mask = mono_in.any(axis=1)
        tone_scope = ("all neurons receiving any monoamine input "
                      "(perturbation is not monoamine)")
    tone_idx = np.where(tone_mask)[0]
    tone_mean = np.zeros(steps)   # mean monoamine tone m over targets
    tone_max = np.zeros(steps)    # max monoamine tone m over targets
    occ_mean = np.zeros(steps)    # mean occupancy m/(1+m) [17]
    occ_max = np.zeros(steps)     # max occupancy m/(1+m)
    pulse_starts = pert_pulse_starts(cfg)
    width_steps = int(round(cfg["pert_dur"] / DT))
    pert_on = np.zeros(steps, dtype=bool)
    for st in pulse_starts:
        a = int(round(st / DT))
        pert_on[a:min(a + width_steps, steps)] = True
    # inhibition (anesthetic) impact factor per source class [16]:
    # scales fast synaptic effect and driven input current; W and
    # monoamine tone accumulation are NOT scaled (Bruno's spec).
    full_impact = inhib_impacts(cfg)
    inhib_on = any(abs(v - 1.0) > 1e-12 for v in full_impact.values())
    # per-neuron full-effect impact (monoamine neurons: 1, unscaled;
    # they have no fast coupling anyway)
    impact_full_vec = np.array(
        [full_impact.get(net.classes[nm], 1.0) for nm in net.names])
    onset = cfg.get("inhib_onset_ms", 0.0)
    ramp = cfg.get("inhib_ramp_ms", 250.0)

    def ramp_r(t_ms):
        # onset ramp fraction: 0 before onset, 1 at full effect.
        # onset <= 0 means full effect for the whole run.
        if onset <= 0:
            return 1.0
        if t_ms < onset:
            return 0.0
        if ramp <= 0 or t_ms >= onset + ramp:
            return 1.0
        x = (t_ms - onset) / ramp  # smoothstep (time compression)
        return x * x * (3.0 - 2.0 * x)

    def impact_vec(t_ms):
        if not inhib_on:
            return None
        return 1.0 - (1.0 - impact_full_vec) * ramp_r(t_ms)

    # background noise: class components [16] (2026-12-17)
    noise_frac = getattr(net, "class_fractions", None) \
        or cfg.get("noise_class_fractions")
    rng = (np.random.default_rng(int(cfg["noise_seed"]))
           if cfg["noise_sigma"] > 0 else None)
    for t in range(steps):
        i_ext = np.zeros(n)
        ivec = impact_vec(t * DT)
        if driven_idx:
            drive_now = drive_weights  # per-neuron current (drive_c * weight)
            if ivec is not None:
                # driven input scaled per driven neuron's class
                drive_now = drive_now * ivec[driven_idx]
            i_ext[driven_idx] = drive_now
        if pert_idx and pert_on[t]:
            i_ext[pert_idx] += cfg["pert_amp"]
        if rng is not None:
            sigma_eff = cfg["noise_sigma"] * (
                noise_factor(full_impact, noise_frac,
                             ramp_r(t * DT))
                if inhib_on else 1.0)
            i_ext = i_ext + rng.normal(0.0, sigma_eff, n)
        # soft saturation: receptor-occupancy form [17]
        b_vec = b0_vec + cfg["delta_b"] * m_tone / (1.0 + m_tone)
        if len(tone_idx):
            tone_mean[t] = m_tone[tone_idx].mean()
            tone_max[t] = m_tone[tone_idx].max()
            occ_t = m_tone[tone_idx] / (1.0 + m_tone[tone_idx])
            occ_mean[t] = occ_t.mean()
            occ_max[t] = occ_t.max()
        i_tot = i_ext + cfg["gain"] * i_syn
        for _ in range(2):  # two half-steps for v (Izhikevich scheme)
            v = v + 0.5 * DT * (0.04 * v * v + 5.0 * v + 140.0 - u + i_tot)
        u = u + DT * a_vec * (b_vec * v - u)
        fired = v >= 30.0
        if np.any(fired):
            for j in np.where(fired)[0]:
                spikes[j].append(t * DT)
            if ivec is not None:
                i_syn = i_syn + (C[:, fired] * ivec[fired]).sum(axis=1)
            else:
                i_syn = i_syn + C[:, fired].sum(axis=1)
            v[fired] = c_vec[fired]
            u[fired] = u[fired] + d_vec[fired]
            m_tone = m_tone + mono_in[:, fired].sum(axis=1) * tone_q
        m_tone = m_tone * m_decay
        i_syn = i_syn * decay
        v_trace[:, t] = v
    tone = dict(scope=tone_scope, target_idx=tone_idx,
                mean_series=tone_mean, max_series=tone_max,
                occ_mean_series=occ_mean, occ_max_series=occ_max)
    return [np.array(s) for s in spikes], v_trace, tone


def channel_weights(net, ch):
    """(driven_idx, weights) for one channel object."""
    names = ch.get("neurons") or []
    missing = [nm for nm in names if nm not in net.li]
    if missing:
        raise ValueError(
            f"input channel {ch.get('name')!r} names neurons "
            f"absent from this dataset: {', '.join(missing)}")
    driven = [net.li[nm] for nm in names]
    if ch.get("profile") == "flat":
        return driven, np.ones(len(names))
    centre = float(ch.get("bump_centre", 4.5))
    sigma = max(float(ch.get("bump_sigma", 1.5)), 0.05)
    coord = valid_coordinate(ch.get("coordinate"), names,
                             "bump") or infer_coordinate(
                                 names, "bump", ch.get("name", ""))
    cols = [coord["positions"][nm] for nm in names]
    circular = coord["type"] == "circular"
    def gauss(x):
        d = abs(x - centre)
        if circular:
            d = min(d, 360.0 - d)
        return math.exp(-(d ** 2) / (2.0 * sigma ** 2))
    if ch.get("two_patch", "off") == "off" or circular or not all(
            c in PATCH_POSITIONS for c in cols):
        w = np.array([gauss(c) for c in cols])
    else:
        w = []
        for c in cols:
            p1, p2 = PATCH_POSITIONS[c]
            g1, g2 = gauss(p1), gauss(p2)
            w.append(max(g1, g2) if ch["two_patch"] == "max"
                     else min(1.0, g1 + g2))
        w = np.array(w)
    if len(w) and w.max() > 0:
        w = w / w.max()
    return driven, w


def drive_profile(net, cfg):
    """(driven_idx, currents) summed over enabled channels.

    No-overlap is validated in sanitise_config, so each driven
    neuron receives exactly one channel's drive_c * weight_c.
    """
    driven_all, currents = [], []
    for ch in cfg.get("channels") or []:
        if not ch.get("enabled"):
            continue
        driven, w = channel_weights(net, ch)
        driven_all.extend(driven)
        currents.extend(float(ch.get("drive", 10.0)) * w)
    return driven_all, np.array(currents, dtype=float)

def pert_pulse_starts(cfg):
    """Perturbation pulse start times (ms). Single-shot: [2000].
    Recurring: 2000, 2000+interval, ... while start < duration
    (until run end, Saul 2026-12-15)."""
    dur = float(cfg.get("duration_ms", T_TOTAL))
    if not cfg.get("recurring"):
        return [PERT_T] if PERT_T < dur else []
    interval = float(cfg.get("interval_ms", 1000.0))
    starts, t = [], PERT_T
    while t < dur:
        starts.append(t)
        t += interval
    return starts


def pert_desc_from_config(cfg):
    """Human perturbation description, legacy configs included."""
    if cfg.get("pert_type"):
        if cfg["pert_type"] == "none":
            return "none"
        desc = f'{cfg["pert_type"]} / {cfg.get("pert_instance", "All")}'
        if cfg.get("recurring"):
            on = float(cfg.get("pert_dur", 10.0))
            off = float(cfg.get("off_interval_ms",
                                float(cfg.get("interval_ms", 1010.0)) - on))
            desc += (f' recurring on {on:g} ms / off {off:g} ms '
                     f'(period {on + off:g} ms)')
        return desc
    mode = cfg.get("pert_mode")
    if mode == "pulse":
        return "FB5U / All (legacy pulse)"
    if mode == "fb4y_single":
        return f'FB4Y / {cfg.get("pert_neuron", "?")} (legacy episode)'
    if mode == "fb4y_all":
        return "FB4Y / All (legacy episode)"
    return "none"


def resolve_pert_neurons(net, cfg):
    """Resolved perturbed neuron names for pert_type/pert_instance.
    Unknown type/instance is a clear error, never a silent no-op."""
    ptype = cfg.get("pert_type") or "none"
    if ptype == "none":
        return []
    fams = {g["family"]: g["neurons"]
            for g in dataset_families(net.names)}
    if ptype not in fams:
        raise ValueError(
            f"unknown perturbation cell type {ptype!r} — not a family "
            f"in the loaded dataset (types: "
            f"{', '.join(sorted(fams))})")
    inst = cfg.get("pert_instance") or "All"
    if inst == "All":
        return list(fams[ptype])
    if inst not in fams[ptype]:
        raise ValueError(
            f"perturbation instance {inst!r} is not a {ptype} neuron "
            f"in the loaded dataset ({ptype}: "
            f"{', '.join(fams[ptype])})")
    return [inst]


def pert_indices(net, cfg):
    return [net.li[nm] for nm in resolve_pert_neurons(net, cfg)]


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


def pair_coherences(net, v_trace, window=STEADY):
    """Peak BAND coherence per reciprocal pair over `window`
    (default steady 500 -> 2000 ms, v8 math; recurring runs pass
    the full run), array in net.pair_ij order. Long windows are
    accumulated segment-by-segment so memory stays bounded."""
    nperseg = 512
    s0, s1 = int(window[0] / DT), int(window[1] / DT)
    x = v_trace[:, s0:s1]
    if x.shape[1] > 20000:  # streaming accumulation, same math
        win = np.hanning(nperseg)
        step = nperseg // 2
        starts = list(range(0, x.shape[1] - nperseg + 1, step))
        freqs = np.fft.rfftfreq(nperseg, d=DT / 1000.0)
        band = (freqs >= BAND[0]) & (freqs <= BAND[1])
        ai = np.array([i for i, j in net.pair_ij])
        bi = np.array([j for i, j in net.pair_ij])
        pxx = np.zeros((x.shape[0], len(freqs)))
        pxy = np.zeros((len(net.pair_ij), len(freqs)), dtype=complex)
        for st in starts:
            seg = x[:, st:st + nperseg]
            seg = (seg - seg.mean(axis=1, keepdims=True)) * win
            X = np.fft.rfft(seg, axis=1)
            pxx += np.abs(X) ** 2
            for a0 in range(0, len(ai), 256):
                sl = slice(a0, a0 + 256)
                pxy[sl] += X[ai[sl]] * np.conj(X[bi[sl]])
        denom = pxx[ai] * pxx[bi]
        c = np.where(denom > 0,
                     np.abs(pxy) ** 2 / np.maximum(denom, 1e-300), 0.0)
        return c[:, band].max(axis=1) if band.any() else np.zeros(len(ai))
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
    return coh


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
    num("delta_b", -0.5, 0.5)
    cfg["tone_saturation"] = "hill"
    num("noise_sigma", 0.0, 50.0)
    num("pert_amp", -100.0, 200.0)
    num("pert_dur", 0.5, 1000.0)
    num("duration_ms", 3000.0, 60000.0)
    cfg["recurring"] = bool(cfg.get("recurring"))
    # off interval is the entered quantity; period is derived.
    # Legacy configs carry interval_ms (start-to-start) only:
    # off = interval - pulse duration.
    if isinstance(raw, dict) and "off_interval_ms" not in raw \
            and "interval_ms" in raw:
        try:
            cfg["off_interval_ms"] = (float(raw["interval_ms"])
                                      - cfg["pert_dur"])
        except (TypeError, ValueError):
            cfg["off_interval_ms"] = DEFAULT_CONFIG["off_interval_ms"]
    if cfg["recurring"]:
        try:
            off_raw = float(cfg.get("off_interval_ms", 1000.0))
        except (TypeError, ValueError):
            off_raw = 1000.0
        if off_raw < 10.0:
            raise ValueError(
                f"recurring off interval ({off_raw:g} ms) must be "
                f"at least 10 ms — a smaller gap makes the pulses "
                f"nearly continuous stimulation")
    num("off_interval_ms", 10.0, 60000.0)
    cfg["interval_ms"] = cfg["pert_dur"] + cfg["off_interval_ms"]
    try:
        cfg["noise_seed"] = int(cfg["noise_seed"])
    except (TypeError, ValueError):
        cfg["noise_seed"] = 1
    # input channels (2026-12-19, Bruno via Saul): list of channel
    # objects, each with own drive/bump params; gain/delta_b global.
    # No legacy single-channel format (Saul: old configs ignored).
    raw_channels = raw.get("channels") if isinstance(raw, dict) else None
    if raw_channels is None:
        raw_channels = [dict(ch) for ch in STATE.get("channels", [])
                        if ch.get("enabled")]
        if not raw_channels:
            for ch in STATE.get("channels", []):
                if ch["name"] == "hDeltaH bump":
                    raw_channels = [dict(ch, enabled=True)]
                    break
    if not isinstance(raw_channels, list):
        raise ValueError("channels must be a list of channel objects")
    channels, holder = [], {}
    for ch in raw_channels:
        if not isinstance(ch, dict):
            raise ValueError("each channel must be an object")
        name = ch.get("name")
        neurons = ch.get("neurons")
        profile = ch.get("profile", "flat")
        if not name or not isinstance(name, str):
            raise ValueError("each channel needs a name")
        if profile not in ("bump", "flat"):
            raise ValueError(f"channel {name!r}: profile must be "
                             f"bump or flat")
        if not (isinstance(neurons, list) and neurons and all(
                isinstance(x, str) for x in neurons)):
            raise ValueError(f"channel {name!r}: neurons must be a "
                             f"non-empty list of names")
        if len(set(neurons)) != len(neurons):
            raise ValueError(f"channel {name!r}: duplicate neurons")
        enabled = bool(ch.get("enabled", True))
        try:
            drive = min(60.0, max(0.0, float(ch.get("drive", 10.0))))
            centre = float(ch.get("bump_centre", 4.5))
            sigma = float(ch.get("bump_sigma", 1.5))
        except (TypeError, ValueError):
            raise ValueError(f"channel {name!r}: drive/bump values "
                             f"must be numbers")
        coord = valid_coordinate(ch.get("coordinate"), neurons, profile)
        if coord is None:
            coord = infer_coordinate(neurons, profile, name)
        if profile == "bump" and coord.get("range"):
            lo, hi = coord["range"]
            centre = min(hi, max(lo, centre))
            sigma = min(max(hi - lo, 0.1), max(0.1, sigma))
        two = ch.get("two_patch", "off")
        if two not in ("off", "max", "sum"):
            two = "off"
        if enabled:
            for nm in neurons:
                if nm in holder:
                    raise ValueError(
                        f"neuron {nm} is already driven by enabled "
                        f"channel {holder[nm]!r} — a neuron may "
                        f"belong to only one enabled channel "
                        f"(refused for channel {name!r})")
                holder[nm] = name
        channels.append(dict(
            name=name, enabled=enabled, neurons=list(neurons),
            profile=profile, coordinate=coord, drive=drive,
            bump_centre=centre, bump_sigma=sigma, two_patch=two))
    cfg["channels"] = channels
    # perturbation: legacy configs (pert_mode/pert_neuron) map to
    # pert_type/pert_instance; explicit new fields win.
    if isinstance(raw, dict) and "pert_type" not in raw \
            and raw.get("pert_mode") in ("none", "pulse",
                                         "fb4y_single", "fb4y_all"):
        cfg["pert_type"], cfg["pert_instance"] = {
            "none": ("none", "All"),
            "pulse": ("FB5U", "All"),
            "fb4y_single": ("FB4Y", raw.get("pert_neuron")
                            or FB4Y_NAMES[0]),
            "fb4y_all": ("FB4Y", "All"),
        }[raw["pert_mode"]]
    if not isinstance(cfg["pert_type"], str) or not cfg["pert_type"]:
        cfg["pert_type"] = "none"
    if not isinstance(cfg["pert_instance"], str) \
            or not cfg["pert_instance"]:
        cfg["pert_instance"] = "All"
    cfg.pop("pert_mode", None)
    cfg.pop("pert_neuron", None)
    # validate + resolve against the loaded dataset when available
    # (execute_run re-validates; unknown type/instance = clear error)
    net = STATE.get("net")
    cfg["pert_neurons"] = (resolve_pert_neurons(net, cfg)
                           if net is not None else None)
    cfg["save_traces_csv"] = bool(cfg["save_traces_csv"])
    # inhibition (anesthetic) channel [16]; legacy configs default
    # to compound none via DEFAULT_CONFIG.
    if cfg["inhib_compound"] not in COMPOUND_PRESETS:
        raise ValueError(
            f"unknown inhibition compound {cfg['inhib_compound']!r} "
            f"(choose from {', '.join(COMPOUND_PRESETS)})")
    num("inhib_dose", 0.0, 1.0)
    num("inhib_ec50", 0.0, 1.0)
    num("inhib_hill", 0.1, 10.0)
    num("inhib_onset_ms", 0.0, cfg["duration_ms"])
    num("inhib_ramp_ms", 0.0, cfg["duration_ms"])
    num("inhib_emax_ach", -2.0, 1.0)
    num("inhib_emax_glu", -2.0, 1.0)
    num("inhib_emax_gaba", -2.0, 1.0)
    cfg["inhib_impact"] = {c: round(v, 4)
                           for c, v in inhib_impacts(cfg).items()}
    # noise scaling record [16]: class-component mixture since
    # 2026-12-17 (earlier that day: sigma*impact(ACh); before
    # that unscaled — sigma>0 + compound runs not comparable
    # across those changes; see codex [16] / protocol note).
    cfg["noise_scaling"] = "class_components"
    frac = CLASS_FRACTIONS or cfg.get("noise_class_fractions")
    cfg["noise_class_fractions"] = (
        {c: round(frac.get(c, 0.0), 6) for c in NOISE_CLASSES}
        if frac else None)
    cfg["noise_sigma_eff_full"] = round(
        cfg["noise_sigma"] * noise_factor(
            inhib_impacts(cfg), frac), 4)
    # Izhikevich settings per class + tau_m (Saul 2026-12-17);
    # legacy configs default RS / 250 ms. Refused named, not clamped.
    cfg["izhikevich"] = validate_izhikevich(cfg.get("izhikevich"))
    try:
        tau_m = float(cfg.get("tau_m_ms", TAU_M))
    except (TypeError, ValueError):
        raise ValueError(f"tau_m = {cfg.get('tau_m_ms')!r} is not "
                         f"a number")
    if not (50.0 <= tau_m <= 2000.0):
        raise ValueError(f"tau_m = {tau_m:g} ms out of range "
                         f"(50 -> 2000 ms)")
    cfg["tau_m_ms"] = tau_m
    return cfg


def execute_run(net, cfg, save=True):
    """Run one configuration; return JSON-able result dict."""
    cfg["noise_scaling"] = "class_components"
    cfg["noise_class_fractions"] = {
        c: round(net.class_fractions.get(c, 0.0), 6)
        for c in NOISE_CLASSES}
    cfg["noise_sigma_eff_full"] = round(
        cfg["noise_sigma"] * noise_factor(
            inhib_impacts(cfg), net.class_fractions), 4)
    driven, weights = drive_profile(net, cfg)
    pert = pert_indices(net, cfg)
    t_start = time.time()
    spikes, v_trace, tone_raw = run_network(
        net, cfg, driven, weights, pert)
    duration = float(cfg.get("duration_ms", T_TOTAL))
    recurring = bool(cfg.get("recurring"))
    # rates: baseline window 500 -> 2000 ms (anchored, as v8) AND
    # whole-run; both stated in the UI. Recurring pair coherence is
    # over the full run, gated by whole-run rates in combined stats.
    rates = np.array([window_rate(s, *STEADY) for s in spikes])
    rates_whole = np.array([window_rate(s, 0.0, duration)
                            for s in spikes])
    mean_rate = float(np.mean(rates))
    pair_coh = pair_coherences(
        net, v_trace, window=(0.0, duration) if recurring else STEADY)
    gate_rates = rates_whole if recurring else rates
    mean_coh = (float(np.mean(pair_coh)) if gate_rates.sum() > 0
                else float("nan"))
    if recurring:
        # no single response window: PCI not calculated (Saul
        # 2026-12-15), shown n/a rather than a misleading number
        pci = dict(pci=None, p=None, c=None, c_max=None, H=None)
    else:
        pci = pci_from_trace(net, v_trace)
    fam = {}
    for i, f in enumerate(net.families):
        fam.setdefault(f, []).append(rates[i])
    family_rates = [dict(family=f, n=len(v), mean_rate=float(np.mean(v)))
                    for f, v in sorted(fam.items())]
    # monoamine tone m summary (whole run): mean = time-average of
    # the target-mean series; max = peak over targets and time;
    # peak-window mean = highest 1 s mean of the target-mean series.
    tm, tx = tone_raw["mean_series"], tone_raw["max_series"]
    tone_mean_v = float(tm.mean()) if len(tm) else 0.0
    tone_max_v = float(tx.max()) if len(tx) else 0.0
    win = min(len(tm), int(round(1000.0 / DT)))
    if win > 0:
        csum = np.concatenate(([0.0], np.cumsum(tm)))
        peak_win_mean = float(
            ((csum[win:] - csum[:-win]) / win).max())
    else:
        peak_win_mean = 0.0
    om, ox = tone_raw["occ_mean_series"], tone_raw["occ_max_series"]
    occ_mean_v = float(om.mean()) if len(om) else 0.0
    occ_max_v = float(ox.max()) if len(ox) else 0.0
    _izh = validate_izhikevich(cfg.get("izhikevich"))
    _b_classes = [row["b"] for row in _izh.values()]
    b_lo, b_hi = min(_b_classes), max(_b_classes)
    b_at_max = b_hi + cfg["delta_b"] * occ_max_v
    headline = dict(
        pci=pci["pci"], p=pci["p"], c=pci["c"], c_max=pci["c_max"],
        H=pci["H"], mean_rate=mean_rate,
        whole_run_mean_rate=float(np.mean(rates_whole)),
        duration_ms=duration, recurring=recurring,
        n_pulses=len(pert_pulse_starts(cfg)),
        mean_coherence=(None if mean_coh != mean_coh else mean_coh),
        regime=classify_regime(mean_rate, mean_coh),
        active_neurons=int(np.sum(rates >= 1.0)),
        n_channels_enabled=sum(1 for ch in cfg["channels"]
                               if ch["enabled"]),
        channels_enabled=[ch["name"] for ch in cfg["channels"]
                          if ch["enabled"]],
        n_neurons=len(net.names),
        runtime_s=round(time.time() - t_start, 2),
        tone_mean=tone_mean_v, tone_max=tone_max_v,
        tone_peak_window_mean=peak_win_mean,
        tone_occ_mean=occ_mean_v, tone_occ_max=occ_max_v,
        b_eff_max=float(max(b_hi, b_at_max)),
    )
    # traces downsampled for transfer (stated in UI): 2 ms at
    # 3000 ms, coarser for longer runs, <= ~3000 points/neuron
    ds_factor = max(4, math.ceil(v_trace.shape[1] / 3000))
    ds = v_trace[:, ::ds_factor]
    trace_dt = ds_factor * DT
    # monoamine tone m series downsampled like the traces (same
    # blocks): mean series block-averaged, max envelope block-maxed
    # so the displayed peak is the headline peak.
    def _blocks(a, fn):
        nb = math.ceil(len(a) / ds_factor)
        return [round(float(fn(a[i * ds_factor:(i + 1) * ds_factor])), 4)
                for i in range(nb)]
    tone = dict(
        scope=tone_raw["scope"],
        n_targets=int(len(tone_raw["target_idx"])),
        mean=tone_mean_v, max=tone_max_v,
        occupancy_mean=occ_mean_v, occupancy_max=occ_max_v,
        peak_window_mean=peak_win_mean,
        b_eff_min=float(min(b_lo, b_at_max)),
        b_eff_max=float(max(b_hi, b_at_max)),
        b_eff_at_max_tone=float(b_at_max),
        dt_ms=trace_dt,
        mean_series=_blocks(tm, np.mean),
        max_series=_blocks(tx, np.max),
        occupancy_mean_series=_blocks(om, np.mean),
        occupancy_max_series=_blocks(ox, np.max),
    )
    result = dict(
        config=cfg, headline=headline, family_rates=family_rates,
        rates=[round(float(r), 3) for r in rates],
        rates_whole=[round(float(r), 3) for r in rates_whole],
        pert_pulse_starts=pert_pulse_starts(cfg),
        driven=[net.names[i] for i in driven],
        drive_weights=[round(float(w), 4) for w in weights],
        perturbed=[net.names[i] for i in pert],
        pair_coherence=[round(float(c), 4) for c in pair_coh],
        pairs=[dict(a_idx=r["a_idx"], b_idx=r["b_idx"],
                    S_post=round(r["S_post"], 6), S_rank=r["S_rank"])
               for r in net.pairs],
        traces=[[round(float(x), 1) for x in row] for row in ds],
        trace_dt_ms=trace_dt,
        tone=tone,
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
        json.dump(run_record(result), f, indent=1)
    result["saved_to"] = os.path.basename(rec_path)
    if cfg["save_traces_csv"]:
        csv_path = rec_path.replace(".json", "-traces.csv")
        with open(csv_path, "w") as f:
            f.write("time_ms," + ",".join(net.names) + "\n")
            for t_i in range(ds.shape[1]):
                f.write(f"{t_i * trace_dt:.0f}," +
                        ",".join(f"{x:.1f}" for x in ds[:, t_i]) + "\n")
        result["traces_csv"] = os.path.basename(csv_path)
    return result


def parse_sweep_values(raw, name, hi):
    """Sweep axis values: list of 1-8 positive numbers, returned
    sorted unique. Anything else is refused with a named error
    (impossible-by-design: no silent clamping of a sweep axis)."""
    if not isinstance(raw, list) or not (1 <= len(raw) <= 8):
        raise ValueError(
            f"sweep {name} values must be a list of 1 to 8 numbers")
    vals = []
    for v in raw:
        try:
            fv = float(v)
        except (TypeError, ValueError):
            raise ValueError(
                f"sweep {name} value {v!r} is not a number")
        if not (0.0 < fv <= hi):
            raise ValueError(
                f"sweep {name} value {fv:g} out of range "
                f"(must be > 0 and <= {hi:g})")
        vals.append(fv)
    vals = sorted(set(vals))
    return vals


def execute_sweep(net, base_raw, gains_raw, drives_raw, save=True):
    """Gain x drive sweep over the CURRENT base config (Saul
    2026-12-17): every other control (input channel, perturbation,
    delta_b, noise, inhibition) is taken from the base config;
    only gain and drive vary per cell. Duration is capped at
    3000 ms (PCI windows are anchored 500 -> 2000 / 2000 -> 3000
    however long the base run), recurring is refused (PCI n/a),
    and the noise seed is the same in every cell so cells compare
    like-for-like. Lightweight per cell: no traces/pairs payload,
    but pair coherence is computed for the v8 regime label."""
    gains = parse_sweep_values(gains_raw, "gain", 300.0)
    drives = parse_sweep_values(drives_raw, "drive", 60.0)
    if len(gains) * len(drives) > 64:
        raise ValueError("sweep is limited to 64 cells")
    probe = sanitise_config(base_raw)
    if probe.get("recurring"):
        raise ValueError(
            "gain/drive sweep maps PCI, which is not calculated "
            "for recurring perturbation (no single response "
            "window) — turn recurring off")
    t_start = time.time()
    cells = []
    for gain in gains:
        for drive in drives:
            cell_raw = dict(base_raw, gain=gain,
                            duration_ms=3000.0, recurring=False,
                            save_traces_csv=False)
            # sweep drive axis sets EVERY enabled channel's drive
            # to the axis value (stated in UI)
            base_ch = sanitise_config(base_raw)["channels"]
            cell_raw["channels"] = [
                dict(ch, drive=drive) if ch["enabled"] else dict(ch)
                for ch in base_ch]
            cfg = sanitise_config(cell_raw)
            driven, weights = drive_profile(net, cfg)
            pert = pert_indices(net, cfg)
            spikes, v_trace, _tone = run_network(
                net, cfg, driven, weights, pert)
            rates = np.array([window_rate(sp, *STEADY)
                              for sp in spikes])
            rates_whole = np.array([window_rate(sp, 0.0, 3000.0)
                                    for sp in spikes])
            mean_rate = float(np.mean(rates))
            pair_coh = pair_coherences(net, v_trace, window=STEADY)
            mean_coh = (float(np.mean(pair_coh))
                        if rates.sum() > 0 else float("nan"))
            pci = pci_from_trace(net, v_trace)
            # selected set as the default display selection:
            # driven + perturbed always, plus whole-run >= 1 Hz
            selected = sorted(
                set(driven) | set(pert) |
                {i for i, r in enumerate(rates_whole) if r >= 1.0})
            # selected-set population rate, 100 ms bins (Hz/neuron)
            series = []
            for b in range(30):
                t0, t1 = b * 100.0, (b + 1) * 100.0
                n = sum(int(np.sum((spikes[i] >= t0) &
                                   (spikes[i] < t1)))
                        for i in selected)
                series.append(round(
                    n / 0.1 / max(1, len(selected)), 3))
            def sel_rate(t0, t1):
                if not selected:
                    return 0.0
                return float(np.mean(
                    [window_rate(spikes[i], t0, t1)
                     for i in selected]))
            cells.append(dict(
                gain=gain, drive=drive,
                pci=pci["pci"], p=pci["p"],
                active_neurons=int(np.sum(rates >= 1.0)),
                mean_rate=mean_rate,
                whole_run_mean_rate=float(np.mean(rates_whole)),
                mean_coherence=(None if mean_coh != mean_coh
                                else mean_coh),
                regime=classify_regime(mean_rate, mean_coh),
                n_selected=len(selected),
                rate_series=series,
                rate_baseline=round(sel_rate(500.0, 2000.0), 3),
                rate_response=round(sel_rate(2000.0, 3000.0), 3)))
    result = dict(
        type="sweep", config=probe, gains=gains, drives=drives,
        cells=cells, duration_ms=3000.0,
        runtime_s=round(time.time() - t_start, 2))
    if not save:
        result["saved_to"] = None
        return result
    os.makedirs(OUTDIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    rec_path = os.path.join(OUTDIR, f"run-{stamp}.json")
    suffix = 1
    while os.path.exists(rec_path):
        suffix += 1
        rec_path = os.path.join(OUTDIR, f"run-{stamp}-{suffix}.json")
    with open(rec_path, "w") as f:
        json.dump(result, f, indent=1)
    result["saved_to"] = os.path.basename(rec_path)
    return result


def run_record(result):
    """Persistency record for one run (output/run-*.json). Stores
    config + headline + per-neuron rates + per-pair coherence and
    pair identity/S, so combined statistics is arithmetic on stored
    values and each file is self-describing."""
    return dict(config=result["config"], headline=result["headline"],
                family_rates=result["family_rates"],
                driven=result["driven"],
                drive_weights=result["drive_weights"],
                perturbed=result["perturbed"],
                rates=result["rates"],
                rates_whole=result["rates_whole"],
                tone=result.get("tone"),
                pair_coherence=result["pair_coherence"],
                pairs=result["pairs"])


def valid_run_filename(fn):
    return (isinstance(fn, str) and fn == os.path.basename(fn)
            and fn.startswith("run-") and fn.endswith(".json"))


def load_record(net, fn):
    """Load a saved run; backfill pair data by one re-run if the
    file predates pair-coherence storage, rewriting it in place."""
    path = os.path.join(OUTDIR, fn)
    with open(path) as f:
        rec = json.load(f)
    if not isinstance(rec.get("config", {}).get("channels"), list):
        raise ValueError(fn + ": legacy run format (pre multi-"
                         "channel) — ignored, delete the file")
    if "pair_coherence" not in rec or "rates" not in rec \
            or "rates_whole" not in rec:
        cfg = sanitise_config(rec.get("config", {}))
        fresh = execute_run(net, cfg, save=False)
        rec = run_record(fresh)
        with open(path, "w") as f:
            json.dump(rec, f, indent=1)
        rec["backfilled"] = True
    rec["saved_to"] = fn
    return rec


def _tie_ranks_desc(values):
    """Tie-averaged ranks, 1 = highest (v8 gated-rank definition)."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _spearman(x, y):
    if len(x) < 3:
        return None
    rx = _tie_ranks_desc([-v for v in x])   # ascending ranks via negation
    ry = _tie_ranks_desc([-v for v in y])
    mx, my = np.mean(rx), np.mean(ry)
    den = math.sqrt(float(np.sum((np.array(rx) - mx) ** 2) *
                          np.sum((np.array(ry) - my) ** 2)))
    if den == 0:
        return None
    return float(np.sum((np.array(rx) - mx) * (np.array(ry) - my)) / den)


def combine_runs(net, files):
    """Combined pairs statistics over selected saved runs.

    Per pair: n_gated (runs where both neurons >= 1 Hz), mean
    coherence rank (tie-averaged among gated pairs per run,
    1 = highest, averaged over gated runs), standout fraction
    (share of gated runs ranked top 5), mean coherence, mean rates.
    Selection is printed in full by the UI (anti-cherry-picking);
    mixed drives / perturbation modes warn, never refuse."""
    recs = [load_record(net, fn) for fn in files]
    n_pairs = len(net.pairs)
    rank_sum = np.zeros(n_pairs); coh_sum = np.zeros(n_pairs)
    n_gated = np.zeros(n_pairs, dtype=int)
    standout = np.zeros(n_pairs, dtype=int)
    rate_a = np.zeros(n_pairs); rate_b = np.zeros(n_pairs)
    for rec in recs:
        # recurring runs: coherence over full run, gate on
        # whole-run rates; single-shot: baseline-window rates
        rates = (rec["rates_whole"]
                 if rec["config"].get("recurring") else rec["rates"])
        coh = rec["pair_coherence"]
        gated = [k for k, pr in enumerate(net.pairs)
                 if rates[pr["a_idx"]] >= 1.0
                 and rates[pr["b_idx"]] >= 1.0]
        ranks = _tie_ranks_desc([coh[k] for k in gated])
        for pos, k in enumerate(gated):
            n_gated[k] += 1
            rank_sum[k] += ranks[pos]
            if ranks[pos] <= 5:
                standout[k] += 1
        for k, pr in enumerate(net.pairs):
            coh_sum[k] += coh[k]
            rate_a[k] += rates[pr["a_idx"]]
            rate_b[k] += rates[pr["b_idx"]]
    driven_sets = [set(r.get("driven", [])) for r in recs]
    driven_union = set().union(*driven_sets) if driven_sets else set()
    rows = []
    for k, pr in enumerate(net.pairs):
        rows.append(dict(
            pair=f'{pr["a"]} <-> {pr["b"]}', a=pr["a"], b=pr["b"],
            S_post=pr["S_post"], S_rank=pr["S_rank"],
            n_gated=int(n_gated[k]),
            mean_coh_rank=(float(rank_sum[k] / n_gated[k])
                           if n_gated[k] else None),
            standout_fraction=(float(standout[k] / n_gated[k])
                               if n_gated[k] else None),
            mean_coherence=float(coh_sum[k] / len(recs)),
            rate_a=float(rate_a[k] / len(recs)),
            rate_b=float(rate_b[k] / len(recs)),
            input_a=pr["a"] in driven_union,
            input_b=pr["b"] in driven_union))
    meas = [r for r in rows if r["n_gated"] > 0]
    meas_input = [r for r in meas if r["input_a"] or r["input_b"]]
    rho = _spearman([r["S_post"] for r in meas],
                    [r["mean_coh_rank"] for r in meas])
    auc = None
    if len(meas) >= 8:
        by_s = sorted(meas, key=lambda r: -r["S_post"])
        q = len(by_s) // 4
        hi = [r["mean_coh_rank"] for r in by_s[:q]]
        lo = [r["mean_coh_rank"] for r in by_s[-q:]]
        wins = sum(1.0 if a < b else 0.5 if a == b else 0.0
                   for a in hi for b in lo)
        auc = wins / (len(hi) * len(lo))
    if meas and len(meas_input) == len(meas):
        scope = (f"among the {len(meas)} driven-input-touching pairs "
                 f"active enough to rank (of {n_pairs} reciprocal "
                 f"pairs), higher S aligns with better mean coherence "
                 f"rank" if rho is not None and rho < 0 else
                 f"among the {len(meas)} driven-input-touching pairs "
                 f"active enough to rank (of {n_pairs} reciprocal pairs)")
    elif meas:
        scope = (f"among the {len(meas)} pairs active enough to rank "
                 f"(of {n_pairs} reciprocal pairs; "
                 f"{len(meas_input)} of them touch a driven input "
                 f"neuron, {len(meas) - len(meas_input)} do not)")
    else:
        scope = ("no pair was active enough to rank in the selected "
                 "runs — the comparison is empty, not negative")
    izh_tables = {json.dumps(
        validate_izhikevich(r["config"].get("izhikevich")),
        sort_keys=True) + "|" + str(r["config"].get("tau_m_ms", TAU_M))
        for r in recs}
    compounds = sorted({r["config"].get("inhib_compound", "none")
                        for r in recs})
    recurring_flags = {bool(r["config"].get("recurring"))
                       for r in recs}
    drives = sorted({tuple(ch["drive"] for ch in
                            r["config"]["channels"] if ch["enabled"])
                     for r in recs})
    pert_modes = sorted({pert_desc_from_config(r["config"])
                         for r in recs})
    return dict(
        selection=[dict(file=r["saved_to"], gain=r["config"]["gain"],
                        drive=", ".join(
                            f"{ch['name']}={ch['drive']:g}"
                            for ch in r["config"]["channels"]
                            if ch["enabled"]) or "none",
                        delta_b=r["config"]["delta_b"],
                        tone_saturation=r["config"].get(
                            "tone_saturation"),
                        pert=pert_desc_from_config(r["config"]),
                        channel=", ".join(
                            ch["name"] for ch in
                            r["config"]["channels"]
                            if ch["enabled"]) or "none",
                        inhib=inhib_desc(r["config"]),
                        duration_ms=r["config"].get("duration_ms", 3000),
                        recurring=bool(r["config"].get("recurring")),
                        off_interval_ms=r["config"].get(
                            "off_interval_ms"),
                        interval_ms=r["config"].get("interval_ms"),
                        izh=izh_desc(r["config"]).strip(),
                        backfilled=bool(r.get("backfilled")))
                   for r in recs],
        warnings=(["mixed drives/perturbation modes: coherence ranks "
                   "averaged across unlike regimes — interpret with care"]
                  if len(drives) > 1 or len(pert_modes) > 1 else [])
        + (["mixed inhibition compounds (" + ", ".join(compounds) +
            "): coherence ranks averaged across unlike drug "
            "conditions — interpret with care"]
           if len(compounds) > 1 else [])
        + (["differing Izhikevich settings / tau_m across selected "
            "runs: coherence ranks averaged across unlike neuron "
            "dynamics — interpret with care"]
           if len(izh_tables) > 1 else [])
        + (["mixed recurring and single-shot runs: pair coherence "
            "windows differ (full run vs steady 500 -> 2000 ms) "
            "and gating rates differ (whole-run vs baseline) — "
            "interpret with care"]
           if len(recurring_flags) > 1 else []),
        input_sets_differ=len({frozenset(d) for d in driven_sets}) > 1,
        n_pairs=n_pairs, n_measurable=len(meas),
        n_measurable_input=len(meas_input),
        spearman_S_mean_coh_rank=rho, auc_top_bottom_S_quartile=auc,
        scope=scope, rows=rows)



# --------------------------------------- hemibrain morphology (3D panel)
# Saul, 2026-12-18/19: rotatable 3D view of the 417 hemibrain
# skeletons, coloured by whole-run firing rate. Display only — no
# simulation, PCI or saved-run behaviour depends on this. The
# coordinates file is NOT embedded (binary .gz cannot travel with
# the script through the text-only repo push): it is searched
# beside this script first, then in the --data-dir folder, and the
# panel states that placement step plainly when it is absent.
MORPHOLOGY_FILENAME = "hemibrain_coordinates_417.json.gz"
_MORPHOLOGY_CACHE = {"key": None, "payload": None}


def morphology_search_paths():
    """data/raw_coordinates/ first (Saul, 2026-12-19: coordinate
    files live in the repo data/ folder, synapse point cloud to
    come), then ./data/raw_coordinates/, raw_coordinates/ beside
    the script, beside the script, then --data-dir variants.
    Inside raw_coordinates/ any *.json.gz / *.json name is
    accepted (exact name first), so renaming the file is fine."""
    folders = [os.path.join(HERE, "..", "data", "raw_coordinates"),
               os.path.join(HERE, "data", "raw_coordinates"),
               os.path.join(HERE, "raw_coordinates"), HERE]
    if DATA_DIR:
        folders += [os.path.join(DATA_DIR, "raw_coordinates"),
                    DATA_DIR]
    out = []
    for d in folders:
        exact = os.path.normpath(os.path.join(d, MORPHOLOGY_FILENAME))
        cands = [exact]
        if os.path.basename(d) == "raw_coordinates" and os.path.isdir(d):
            for fn in sorted(os.listdir(d)):
                if fn.endswith((".json.gz", ".json")):
                    cands.append(os.path.normpath(os.path.join(d, fn)))
        for cand in cands:
            if cand not in out:
                out.append(cand)
    return out


def morphology_payload(names):
    """Compact line-segment geometry in dataset (META.names) order.

    Returns positions (Float32, centred on the bounds midrange, as
    in the approved WebGL sample) and a per-vertex neuron index
    (Uint16), both base64 — the client builds colours per run and
    uploads geometry once. Parent pointers in the file are 1-based
    SWC style (-1 = root); a segment joins each point to its
    parent. Missing neurons are named, never silently dropped;
    extra file entries not in the dataset are reported too.
    """
    searched = morphology_search_paths()
    path = next((c for c in searched if os.path.isfile(c)), None)
    if path is None:
        return dict(
            found=False, filename=MORPHOLOGY_FILENAME,
            searched=searched, matched=0, n_neurons=len(names),
            missing=list(names), extra=[],
            instruction=(
                "Morphology file not found. Place the .gz file "
                "(no unpacking needed; any *.json.gz name works) "
                "in data/raw_coordinates/ (the repo data/ "
                "folder) "
                "and restart the dashboard. Looked in: "
                + "; ".join(searched)))
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size, tuple(names))
    if _MORPHOLOGY_CACHE["key"] == key:
        return _MORPHOLOGY_CACHE["payload"]
    try:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as f:
            raw = json.load(f)
        neurons = raw["neurons"]
        if not isinstance(neurons, dict):
            raise ValueError("'neurons' is not an object")
    except Exception as exc:
        return dict(
            found=False, filename=MORPHOLOGY_FILENAME,
            searched=searched, matched=0, n_neurons=len(names),
            missing=list(names), extra=[],
            instruction=(
                "Morphology file found at " + path
                + " but could not be read (" + type(exc).__name__
                + ": " + str(exc) + "). Replace it with a valid "
                + MORPHOLOGY_FILENAME + " beside "
                "phase5_setup_dashboard.py (the phase5/ folder) "
                "and restart the dashboard."))
    missing = [nm for nm in names if nm not in neurons]
    extra = sorted(nm for nm in neurons if nm not in set(names))
    # centre on the bounds midrange over matched neurons (matches
    # the approved sample's framing)
    lo = [float("inf")] * 3
    hi = [float("-inf")] * 3
    n_points = 0
    point_counts = []
    for nm in names:
        rec = neurons.get(nm)
        if not rec:
            continue
        pts = rec.get("points") or []
        point_counts.append(len(pts))
        n_points += len(pts)
        for pt in pts:
            for k in range(3):
                if pt[k] < lo[k]:
                    lo[k] = pt[k]
                if pt[k] > hi[k]:
                    hi[k] = pt[k]
    centre = [(lo[k] + hi[k]) / 2.0 if point_counts else 0.0
              for k in range(3)]
    positions = array("f")
    neuron_index = array("H")
    n_segments = 0
    for i, nm in enumerate(names):
        rec = neurons.get(nm)
        if not rec:
            continue
        pts = rec.get("points") or []
        parents = rec.get("parent") or []
        for j, parent in enumerate(parents):
            # parent is 1-based; -1 (or 0) = root, no segment
            if parent and 1 <= parent <= len(pts) and j < len(pts):
                a = pts[parent - 1]
                b = pts[j]
                positions.extend((a[0] - centre[0],
                                  a[1] - centre[1],
                                  a[2] - centre[2],
                                  b[0] - centre[0],
                                  b[1] - centre[1],
                                  b[2] - centre[2]))
                neuron_index.extend((i, i))
                n_segments += 1
    point_counts.sort()
    median_points = (point_counts[len(point_counts) // 2]
                     if point_counts else 0)
    payload = dict(
        found=True, filename=os.path.basename(path), path=path,
        matched=len(names) - len(missing), n_neurons=len(names),
        missing=missing, extra=extra, names=list(names),
        n_points=n_points, median_points=median_points,
        n_segments=n_segments, n_vertices=len(neuron_index),
        centre=[round(c, 2) for c in centre],
        positions_b64=base64.b64encode(
            positions.tobytes()).decode("ascii"),
        neuron_index_b64=base64.b64encode(
            neuron_index.tobytes()).decode("ascii"))
    _MORPHOLOGY_CACHE["key"] = key
    _MORPHOLOGY_CACHE["payload"] = payload
    return payload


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
 .cols{display:flex;gap:4px;align-items:flex-start}
 .side{flex:0 0 var(--side-w,362px);box-sizing:border-box;
      position:sticky;top:8px;height:calc(100vh - 16px);
      overflow-y:auto;overflow-x:auto;overscroll-behavior:contain}
 .main{flex:1 1 auto;min-width:0}
 #splitter{flex:0 0 12px;align-self:stretch;cursor:col-resize;
      border-radius:4px;position:relative;touch-action:none;
      outline:none}
 #splitter::after{content:"⋮";position:sticky;top:46vh;display:block;
      text-align:center;color:#6A6A6A;font-size:18px;line-height:1}
 #splitter:hover,#splitter:focus-visible,#splitter.dragging{
      background:#3A3A3A}
 #splitter:hover::after,#splitter:focus-visible::after,
 #splitter.dragging::after{color:#FFD700}
 body.side-dragging{cursor:col-resize;user-select:none}
 table.izh td,table.izh th{padding-right:6px}
 table.izh input[type=number]{box-sizing:border-box}
 table.izh select{box-sizing:border-box;max-width:92px}
 .note{color:#9A9A9A;font-size:12px;line-height:1.5}
 label{font-size:12.5px}
 .ctl{margin:8px 0}
 .ctl label{display:block;color:#D4D4D4;margin-bottom:2px}
 .plabel{color:#FFD700;font-weight:bold}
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
 button#sweep-btn{background:#FF8C00;color:#1E1E1E;font-weight:bold;
      font-size:14px;padding:7px 20px;border:none}
 button#sweep-btn:hover{background:#FFA500}
 button#sweep-btn:disabled{background:#3A3A3A;color:#9A9A9A}
 button#dose-sweep-btn{border:1px solid #4EC9B0;color:#4EC9B0;
      font-weight:bold}
 .side h2{color:#4EC9B0;font-weight:bold}
 .run-bar{position:sticky;top:-12px;z-index:20;background:#252526;
      margin:-12px -16px 10px;padding:10px 16px;
      border-bottom:1px solid #3A3A3A;border-radius:6px 6px 0 0;
      box-shadow:0 6px 12px rgba(0,0,0,.35);
      display:flex;align-items:center;gap:10px;flex-wrap:wrap}
 .run-bar .summary{font-size:12.5px;color:#D4D4D4;line-height:1.45}
 .run-bar .save-cfg{font-size:12.5px;color:#D4D4D4;cursor:pointer;
      display:inline-flex;align-items:center;gap:5px}
 .run-bar .run-status,.run-bar .err{flex-basis:100%;margin:0}
 .headline-panel{position:sticky;top:8px;z-index:15;background:#252526;
      max-height:44vh;overflow:auto;padding:8px 14px;
      box-shadow:0 8px 16px rgba(0,0,0,.45)}
 .headline-panel h2{margin:0 0 4px}
 .headline-panel .cards{gap:6px}
 .headline-panel .card{padding:5px 10px;min-width:92px}
 .headline-panel .card .v{font-size:17px}
 .headline-panel .note{font-size:11px;line-height:1.4;margin:4px 0}
 .headline-panel canvas{height:46px}
 .cards{display:flex;flex-wrap:wrap;gap:10px}
 .card{background:#1E1E1E;border:1px solid #3A3A3A;border-radius:6px;
      padding:8px 14px;min-width:105px}
 .card .v{font-size:21px;font-weight:bold}
 .card .k{font-size:11px;color:#9A9A9A}
 table{border-collapse:collapse;font-size:12.5px}
 td,th{padding:2px 10px 2px 0;text-align:right}
 th{color:#DCDCAA} td:first-child,th:first-child{text-align:left}
 canvas{display:block;width:100%;background:#1E1E1E}
 #morph-canvas{height:520px;cursor:grab;touch-action:none}
 #morph-canvas:active{cursor:grabbing}
 button#morph-reset{border:1px solid #4EC9B0;color:#4EC9B0;
      font-weight:bold}
 .morph-legend span{display:inline-block;margin:0 10px 2px 0;
      font-size:12px}
 details{margin:4px 0} summary{cursor:pointer;color:#D4D4D4;font-size:12.5px}
 .chk label{display:block;font-size:12px;padding:1px 0;cursor:pointer}
 .hist details.hist-entry{padding:4px 6px;border-bottom:1px solid #3A3A3A;
      font-size:12.5px}
 .hist details.hist-entry:hover{background:#2D2D30}
 .hist details.hist-entry.viewing{outline:1px solid #C586C0;
      outline-offset:-1px}
 .hist summary.hist-title{cursor:pointer;color:#D4D4D4;font-weight:bold;
      line-height:1.45;overflow-wrap:anywhere}
 .hist summary.hist-title:hover{color:#FFFFFF}
 .hist .hist-actions{margin:6px 0 4px}
 .hist .kv{margin:4px 0 6px 14px}
 .hist .kv-row{display:grid;grid-template-columns:minmax(118px,42%) 1fr;
      gap:8px;padding:2px 0;border-bottom:1px solid rgba(58,58,58,.55);
      line-height:1.4}
 .hist .kv-row:last-child{border-bottom:none}
 .hist .kv-label{color:#FFD700;font-weight:bold}
 .hist .kv-value{color:#D4D4D4;overflow-wrap:anywhere}
 .viewing-banner{margin:2px 0 8px;padding:6px 9px;border:1px solid #C586C0;
      border-radius:5px;background:rgba(197,134,192,.13);color:#F2D7F1;
      font-size:13px;font-weight:bold;line-height:1.45;
      overflow-wrap:anywhere}
 .err{color:#F44747;white-space:pre-wrap}
 .warn{background:#3A2E14;border:1px solid #DCDCAA;color:#DCDCAA;
      border-radius:6px;padding:8px 12px;font-size:12.5px;margin:8px 0}
 table.grid td,table.grid th{text-align:center;padding:4px 8px;
      border:1px solid #3A3A3A}
 table.grid td.nearest{outline:3px solid #C586C0;outline-offset:-3px}
 table.codex td{text-align:left;vertical-align:top;padding:8px 10px;
      border-bottom:1px solid #3A3A3A;font-size:12.5px;line-height:1.55}
 .eqline{margin:4px 0;font-size:14px}
 a.fn{color:#C586C0;text-decoration:none;font-size:11.5px}
 .pairs-wrap{max-height:560px;overflow:auto}
 table.pairs td,table.pairs th{padding:2px 8px;white-space:nowrap}
 table.pairs th{cursor:pointer;position:sticky;top:0;background:#252526}
 .hist label{display:inline}
 button.del{color:#F44747}
 input[type=text]{background:#2D2D30;color:#D4D4D4;
      border:1px solid #3A3A3A;border-radius:4px;padding:3px 6px;
      width:190px}
 table.sweep td{cursor:pointer;min-width:104px;vertical-align:top}
 table.sweep td.selcell{outline:3px solid #FFFFFF;outline-offset:-3px}
 table.sweep td.curcell{outline:3px solid #C586C0;outline-offset:-3px}
 table.sweep canvas{width:100%;height:28px;background:transparent}
 .sweep-legend{height:10px;border:1px solid #3A3A3A;
      background:linear-gradient(90deg,rgb(68,1,84),rgb(64,67,135),
      rgb(38,130,142),rgb(53,183,121),rgb(180,222,44),
      rgb(253,231,37))}
</style></head><body>
<h1 id="top">Phase 5 simulation setup</h1>
<p class="note" id="meta-line">loading network…</p>
<div class="cols">
<div class="panel side">
 <div class="run-bar">
  <button class="run" id="run-btn" onclick="doRun()">RUN</button>
  <label class="save-cfg"
   title="Save this run and its config to run history; uncheck for exploratory runs that should not clutter history. Dose sweep always saves.">
   <input type="checkbox" id="save-config" checked> <span class="plabel">Save Config:</span> </label>
  <span class="summary" id="run-summary">no run yet</span>
  <p class="note run-status" id="run-status"></p>
  <p class="err" id="run-err"></p>
 </div>
 <h2 style="margin-top:2px">Controls: (all declared)</h2>
 <div class="ctl"><label><span class="plabel">Gain:</span> Coupling gain γ (1 -&gt; 150)</label>
  <input type="range" id="gain-r" min="1" max="150" step="1" value="20">
  <input type="number" id="gain" value="20" step="1"></div>
 <p class="note">Drive is per input channel (below); gain and Δb
  are global.</p>
 <div class="ctl"><label><span class="plabel">Δb:</span> monoamine tone m -&gt; b modulation
  (occupancy saturation [17]; slider 0 -&gt; 0.12, step 0.005;
  Δb 0.06 at m=1 = old unbounded Δb 0.03)</label>
  <input type="range" id="delta_b-r" min="0" max="0.12"
   step="0.005" value="0">
  <button onclick="setDb(0)">0</button><button onclick="setDb(0.06)">0.06</button>
  <button onclick="setDb(0.12)">0.12</button>
  <input type="number" id="delta_b" value="0" step="0.005">
  <p class="note" id="delta_b-note"></p></div>
 <div class="ctl"><label><span class="plabel">Noise:</span> Background noise σ (Idea B; 0 = off;
  variance split into transmitter-class components in dataset
  proportions, each scaled by its class impact factor, monoamine
  spared [16] — noise substitutes background synaptic
  bombardment; since 2026-12-17)</label>
  <input type="number" id="noise_sigma" value="0" step="0.1" min="0"
   oninput="inhibPreview()">
  <span class="plabel">Seed:</span> <input type="number" id="noise_seed" value="1" step="1">
  <p class="note" id="noise-eff-note"></p></div>
 <div class="ctl"><label><span class="plabel">Duration:</span> Simulation duration (ms; 3000 -&gt; 60000;
  PCI windows stay anchored 500 -&gt; 2000 / 2000 -&gt; 3000)</label>
  <input type="range" id="duration_ms-r" min="3000" max="60000"
   step="1000" value="3000">
  <input type="number" id="duration_ms" value="3000" step="1000"
   min="3000" max="60000" onchange="durationChanged()">
  <p class="note" id="duration-note"></p></div>
 <h2>Input channels: (tonic, whole run)</h2>
 <p class="note">Each enabled channel drives its explicit neuron
  list at its own <b>Drive</b> (peak current). A neuron may belong
  to only one enabled channel — overlaps are refused, naming the
  holding channel. Channel definitions live in
  input_channels.json; the run config snapshots every channel
  object in full. Gain and Δb stay global.</p>
 <div id="channel-list"></div>
 <div class="ctl"><button id="create-channel-btn"
  onclick="openChannelEditor(null)">Create channel</button>
  <span class="note" id="channel-info"></span></div>
 <div id="channel-editor" style="display:none;border:1px solid #3A3A3A;padding:8px">
  <div class="ctl"><label><span class="plabel">Name:</span>
   <input type="text" id="ed-name"></label></div>
  <div class="ctl"><label><span class="plabel">Profile:</span>
   <select id="ed-profile" onchange="editorProfileChanged()">
    <option value="flat">flat (all listed neurons, weight 1)</option>
    <option value="bump">bump (Gaussian over positions)</option>
   </select></label></div>
  <div class="ctl"><label><span class="plabel">Drive:</span> peak current (0 -&gt; 60)
   <input type="number" id="ed-drive" value="10" step="0.5" min="0" max="60"></label></div>
  <div class="ctl"><label><span class="plabel">Neurons:</span>
   explicit list, comma/space separated — pick a family in the
   dataset browser below or edit the list directly
   <textarea id="ed-neurons" rows="4" style="width:100%"></textarea></label></div>
  <div id="ed-bump-controls">
   <div class="ctl"><label id="ed-bump-centre-label"><span class="plabel">Bump centre:</span>
    <input type="number" id="ed-bump_centre" value="4.5" step="0.25"></label></div>
   <div class="ctl"><label><span class="plabel">Bump width:</span> σ
    <input type="number" id="ed-bump_sigma" value="1.5" step="0.25" min="0.1"></label></div>
   <div class="ctl"><label><span class="plabel">Two-patch:</span> bump
    (patch positions approximate/declared)</label>
    <label><input type="radio" name="ed_two_patch" value="off" checked> Off</label>
    <label><input type="radio" name="ed_two_patch" value="max"> Max of the two patches</label>
    <label><input type="radio" name="ed_two_patch" value="sum"> Sum, capped at 1</label>
    <p class="note">Weights peak-normalised (drive = peak current).
    Centre/width clamped server-side to the channel coordinate
    range.</p></div>
  </div>
  <details><summary><span class="plabel">Dataset browser:</span>
   parser rules group names into families — choosing one fills the
   explicit neuron list above (runs never parse names)</summary>
   <div id="browser"></div></details>
  <div class="ctl"><button onclick="saveChannelEditor()">Save channel</button>
   <button onclick="closeChannelEditor()">Cancel</button>
   <span class="err" id="ed-err"></span></div>
 </div>
 <h2>Perturbation: (starts 2000 ms, fixed)</h2>
 <div class="ctl"><label><span class="plabel">Type:</span> Cell type (families in the loaded dataset)</label>
  <select id="pert_type" onchange="pertTypeChanged(true)"></select></div>
 <div class="ctl"><label><span class="plabel">Instance:</span> </label>
  <select id="pert_instance" onchange="pertMechanism()"></select>
  <p class="note" id="pert-mechanism"></p></div>
 <div class="ctl"><label><span class="plabel">Amplitude:</span> (extra current units)</label>
  <input type="number" id="pert_amp" value="15" step="1"></div>
 <div class="ctl"><label><span class="plabel">Duration:</span> Pulse duration (on, ms; window 2000 -&gt;
  2000+duration)</label>
  <input type="number" id="pert_dur" value="10" step="10" min="0.5"
   max="1000" onchange="recurringChanged()"></div>
 <div class="ctl"><label><input type="checkbox" id="recurring"
   onchange="recurringChanged()"> <span class="plabel">Recurring:</span> perturbation
  (optogenetic-style repeated pulses until run end)</label>
  <label><span class="plabel">Off interval:</span> (gap between pulses, ms; minimum 10)</label>
  <input type="number" id="off_interval_ms" value="1000" step="100"
   min="10" max="60000" onchange="recurringChanged()">
  <p class="note" id="period-note">Period (on + off): — ms</p>
  <p class="note" id="recurring-note">Single-shot: one perturbation
  at 2000 ms, PCI calculated. Recurring: pulses at 2000 ms, then
  on/off until run end; PCI is NOT calculated (no single
  response window) — readout is entrainment/following in traces,
  raster, rates and coherence.</p></div>
 <h2>Inhibition: (anesthetic) [16]</h2>
 <div class="ctl"><label><span class="plabel">Compound:</span> (impact factor per transmitter
  class; W untouched, monoamine release unscaled)</label>
  <select id="inhib_compound" onchange="compoundChanged()">
   <option value="none">None</option>
   <option value="ethanol">Ethanol</option>
   <option value="isoflurane">Isoflurane</option>
   <option value="gaboxadol">Gaboxadol (GABA agonist: GABA impact up)</option>
   <option value="ketamine">Ketamine (declared assumption: Glu impact down)</option>
   <option value="custom">Custom</option>
  </select>
  <p class="note" id="inhib-note"></p></div>
 <div class="ctl"><label><span class="plabel">Dose:</span> (normalised 0 -&gt; 1)</label>
  <input type="range" id="inhib_dose-r" min="0" max="1" step="0.05" value="0"
   oninput="inhibPreview()">
  <input type="number" id="inhib_dose" value="0" step="0.05" min="0" max="1"
   oninput="inhibPreview()"></div>
 <div class="ctl"><label><span class="plabel">EC50:</span> (0 -&gt; 1) · <span class="plabel">Hill:</span> slope</label>
  <input type="number" id="inhib_ec50" value="0.5" step="0.05" min="0" max="1"
   oninput="inhibPreview()">
  <input type="number" id="inhib_hill" value="2" step="0.5" min="0.1" max="10"
   oninput="inhibPreview()"></div>
 <div class="ctl"><label><span class="plabel">Onset:</span> delay ms (0 = whole run) · <span class="plabel">Ramp:</span> ms
  (real onset seconds / washout minutes, time-compressed)</label>
  <input type="number" id="inhib_onset_ms" value="0" step="100" min="0" max="60000">
  <input type="number" id="inhib_ramp_ms" value="250" step="50" min="0" max="60000"></div>
 <div class="ctl"><label><span class="plabel">Emax:</span> per class (adjustable; negative =
  impact enhanced) ACh · Glu · GABA</label>
  <input type="number" id="inhib_emax_ach" value="0.9" step="0.1"
   oninput="inhibPreview()">
  <input type="number" id="inhib_emax_glu" value="0.2" step="0.1"
   oninput="inhibPreview()">
  <input type="number" id="inhib_emax_gaba" value="0.2" step="0.1"
   oninput="inhibPreview()">
  <p class="note" id="inhib-preview"></p></div>
 <div class="ctl">
  <button id="dose-sweep-btn" onclick="doDoseSweep()">
   PCI vs dose sweep (11 runs, saved)</button>
  <span class="note" id="dose-sweep-info">current config at
  dose 0, 0.1, … 1.0</span></div>
 <details id="izh-details"><summary><h2 style="display:inline">
  Izhikevich settings: (per transmitter class) [3]</h2></summary>
 <p class="note">Every parameter is a guess until recordings lock
  the defaults — so they are accessible here, recorded in every run
  config, and reset is one click. Factory default: RS
  (a 0.02, b 0.2, c -65, d 8) for every class, identical and
  declared; any class difference in a run is one you set.
  b<sub>eff</sub> = b<sub>class</sub> + Δb·occupancy [6][17].</p>
 <p class="note" id="izh-default-note">Active defaults: factory RS
  + tau_m 250 ms.</p>
 <table class="izh"><tr><th></th><th>preset</th><th>a</th><th>b</th><th>c</th>
  <th>d</th></tr>
  <tr><td><span class="plabel">ACh:</span></td>
   <td><select id="izh-acetylcholine-preset" onchange="izhPreset('acetylcholine')">
    <option>RS</option><option>IB</option><option>CH</option>
    <option>FS</option><option>LTS</option><option>Custom</option>
   </select></td>
   <td><input type="number" id="izh-acetylcholine-a" value="0.02" step="0.01"
    style="width:58px" oninput="izhEdited('acetylcholine')"></td>
   <td><input type="number" id="izh-acetylcholine-b" value="0.2" step="0.01"
    style="width:58px" oninput="izhEdited('acetylcholine')"></td>
   <td><input type="number" id="izh-acetylcholine-c" value="-65" step="1"
    style="width:58px" oninput="izhEdited('acetylcholine')"></td>
   <td><input type="number" id="izh-acetylcholine-d" value="8" step="0.5"
    style="width:58px" oninput="izhEdited('acetylcholine')"></td></tr>
  <tr><td><span class="plabel">Glu:</span></td>
   <td><select id="izh-glutamate-preset" onchange="izhPreset('glutamate')">
    <option>RS</option><option>IB</option><option>CH</option>
    <option>FS</option><option>LTS</option><option>Custom</option>
   </select></td>
   <td><input type="number" id="izh-glutamate-a" value="0.02" step="0.01"
    style="width:58px" oninput="izhEdited('glutamate')"></td>
   <td><input type="number" id="izh-glutamate-b" value="0.2" step="0.01"
    style="width:58px" oninput="izhEdited('glutamate')"></td>
   <td><input type="number" id="izh-glutamate-c" value="-65" step="1"
    style="width:58px" oninput="izhEdited('glutamate')"></td>
   <td><input type="number" id="izh-glutamate-d" value="8" step="0.5"
    style="width:58px" oninput="izhEdited('glutamate')"></td></tr>
  <tr><td><span class="plabel">GABA:</span></td>
   <td><select id="izh-gaba-preset" onchange="izhPreset('gaba')">
    <option>RS</option><option>IB</option><option>CH</option>
    <option>FS</option><option>LTS</option><option>Custom</option>
   </select></td>
   <td><input type="number" id="izh-gaba-a" value="0.02" step="0.01"
    style="width:58px" oninput="izhEdited('gaba')"></td>
   <td><input type="number" id="izh-gaba-b" value="0.2" step="0.01"
    style="width:58px" oninput="izhEdited('gaba')"></td>
   <td><input type="number" id="izh-gaba-c" value="-65" step="1"
    style="width:58px" oninput="izhEdited('gaba')"></td>
   <td><input type="number" id="izh-gaba-d" value="8" step="0.5"
    style="width:58px" oninput="izhEdited('gaba')"></td></tr>
  <tr><td><span class="plabel">DA:</span></td>
   <td><select id="izh-dopamine-preset" onchange="izhPreset('dopamine')">
    <option>RS</option><option>IB</option><option>CH</option>
    <option>FS</option><option>LTS</option><option>Custom</option>
   </select></td>
   <td><input type="number" id="izh-dopamine-a" value="0.02" step="0.01"
    style="width:58px" oninput="izhEdited('dopamine')"></td>
   <td><input type="number" id="izh-dopamine-b" value="0.2" step="0.01"
    style="width:58px" oninput="izhEdited('dopamine')"></td>
   <td><input type="number" id="izh-dopamine-c" value="-65" step="1"
    style="width:58px" oninput="izhEdited('dopamine')"></td>
   <td><input type="number" id="izh-dopamine-d" value="8" step="0.5"
    style="width:58px" oninput="izhEdited('dopamine')"></td></tr>
  <tr><td><span class="plabel">SER:</span></td>
   <td><select id="izh-serotonin-preset" onchange="izhPreset('serotonin')">
    <option>RS</option><option>IB</option><option>CH</option>
    <option>FS</option><option>LTS</option><option>Custom</option>
   </select></td>
   <td><input type="number" id="izh-serotonin-a" value="0.02" step="0.01"
    style="width:58px" oninput="izhEdited('serotonin')"></td>
   <td><input type="number" id="izh-serotonin-b" value="0.2" step="0.01"
    style="width:58px" oninput="izhEdited('serotonin')"></td>
   <td><input type="number" id="izh-serotonin-c" value="-65" step="1"
    style="width:58px" oninput="izhEdited('serotonin')"></td>
   <td><input type="number" id="izh-serotonin-d" value="8" step="0.5"
    style="width:58px" oninput="izhEdited('serotonin')"></td></tr>
 </table>
 <div class="ctl"><label><span class="plabel">tau_m:</span> monoamine
  tone decay (50 -&gt; 2000 ms; per-spike increment rescales so
  steady 20 Hz input still gives tone m = 1)</label>
  <input type="range" id="tau_m_ms-r" min="50" max="2000" step="10"
   value="250">
  <input type="number" id="tau_m_ms" value="250" step="10" min="50"
   max="2000"></div>
 <div class="ctl">
  <button onclick="izhReset()">Reset to RS factory (+ tau_m 250)</button>
  <button onclick="izhSaveDefaults()">Save as my defaults (lock)</button>
  <p class="note" id="izh-status"></p></div>
 </details>
 <div class="ctl"><label><input type="checkbox" id="save_traces_csv"> <span class="plabel">Traces CSV:</span> 
  Also save traces CSV (display resolution, large file)</label></div>
 <h2>Representative runs:</h2>
 <div class="ctl"><label><span class="plabel">Preset:</span> (fills controls and runs; the setup
  dashboard's equivalent of the v8 dashboard run drop-down)</label>
  <select id="preset" onchange="runPreset()">
   <option value="">— choose a preset —</option>
   <option value="anchor">Anchor: γ20 drive16, FB5U pulse, Δb 0 (PCI 0.374)</option>
   <option value="drive2">Drive-2 collapse: γ20 drive2, FB5U pulse, Δb 0 (PCI 0.018)</option>
   <option value="ep_L1">FB4Y_L_1 episode: γ20 drive10, Δb 0.12</option>
   <option value="ep_L2">FB4Y_L_2 episode: γ20 drive10, Δb 0.12</option>
   <option value="ep_R1">FB4Y_R_1 episode: γ20 drive10, Δb 0.12</option>
   <option value="ep_R2">FB4Y_R_2 episode: γ20 drive10, Δb 0.12</option>
   <option value="ep_all">All 4 FB4Y combined: γ20 drive10, Δb 0.12</option>
   <option value="ep_all0">All 4 FB4Y combined, Δb 0 control: γ20 drive10</option>
  </select>
  <p class="note">Episode timing here: stimulation 2000 -&gt; 3000 ms
  (setup-dashboard window), not the v8 episode window
  1500 -&gt; 2500 ms — same neurons and dose, shifted window, so PCI
  stays comparable with the grid.</p></div>
 <h2>Gain / drive sweep:</h2>
 <div class="ctl"><label><span class="plabel">Gain values:</span> γ (comma list, 1-8 values)</label>
  <input type="text" id="sweep-gains" value="10,20,30,60,100"></div>
 <div class="ctl"><label><span class="plabel">Drive values:</span> (comma list, 1-8 values)</label>
  <input type="text" id="sweep-drives" value="2,4,6,10,16"></div>
 <div class="ctl">
  <button id="sweep-btn" onclick="doSweep()">Run sweep</button>
  <span class="note" id="sweep-info"></span>
  <p class="note">Base config = current controls (input channels,
  perturbation, Δb, noise, inhibition all as set); only gain and
  drive vary per cell — the drive axis sets EVERY enabled
  channel's drive to the axis value. Sweep duration capped at 3000 ms (PCI
  windows anchored 500 -&gt; 2000 / 2000 -&gt; 3000 ms); same noise
  seed in every cell. Recurring perturbation is refused (PCI n/a).
  Saved as one history record when Save Config is checked.</p></div>
 <h2>Run history:</h2>
 <p class="note">Runs are saved as JSON in output/ beside the script when <b>Save Config</b> (top bar) is checked — uncheck it for exploratory runs that should not clutter this list; saved runs from earlier sessions load here too. Each entry is titled by run ID, date/time and PCI — click its triangle to expand the labelled config and headline values. <b>View dashboard</b> re-runs that exact config (deterministic, seed included) and shows its full dashboard without saving a duplicate; <b>load config</b> only fills the controls; <b>delete</b> removes
 the run file (and its traces CSV) after confirmation. Tick runs and
 press <b>combined statistics</b> for the multi-run pairs table.</p>
 <div>
  <button id="combine-btn" onclick="doCombine()" disabled>
   combined statistics (selected runs)</button>
  <span class="note" id="combine-info">tick runs to combine</span>
 </div>
 <div class="hist" id="history"></div>
</div>
<div id="splitter" role="separator" aria-orientation="vertical"
 tabindex="0" title="Drag to resize the controls column; double-click to reset its width"></div>
<div class="main">
 <div class="panel headline-panel"><h2>Headline</h2>
  <div class="viewing-banner" id="viewing-banner">No run yet</div>
  <div class="cards" id="cards"><p class="note">No run yet — press RUN.
  Defaults reproduce the v8 operating point (gain 20, drive 10).</p></div>
  <p class="note">PCI readout is FIXED for comparability with the v8 grid:
  ACh neurons only (166), baseline 500 -&gt; 2000 ms, response
  2000 -&gt; 3000 ms, k = 2, 4 ms bins, LZ76 entropy-normalised —
  anchored however long the run; not calculated for recurring
  perturbation. Mean rate card: baseline window 500 -&gt; 2000 ms
  and whole run.
  Regime label uses the v8 definition (mean rate &lt; 1 Hz = silent;
  mean pair coherence ≥ 0.98 = locked) — under revision at 417 scope,
  treat as a label, not a verdict.</p>
  <canvas id="pci-strip" height="64"></canvas>
  <p class="note">PCI context (v8 grid): drive-2 collapse ≈ 0.02 at every
  gain; high-drive plateau ≈ 0.35; peak cell 0.374 (gain 20, drive 16)
  is a plateau, not a special point. PCI tracks drive more than regime.</p>
 </div>
 <div class="panel" id="morph-panel"><details id="morph-details" open>
  <summary style="color:#4EC9B0;font-weight:bold;font-size:15px">
  3D active neurons (hemibrain) — eye candy, collapse to get it
  out of the way</summary>
  <div>
   <label><span class="plabel">Colour:</span>
    <select id="morph-mode" onchange="morphModeChanged()">
     <option value="activity" selected>Activity (whole-run Hz)</option>
     <option value="type">Cell type</option>
    </select></label>
   <label title="Activity mode only: uncheck to hide 0 Hz neurons">
    <input type="checkbox" id="morph-show-silent" checked
     onchange="updateMorphColours()">
    <span class="plabel">Show silent</span></label>
   <label title="Activity mode only: driven = white, perturbed = magenta, overriding rate colour">
    <input type="checkbox" id="morph-mark" checked
     onchange="updateMorphColours()">
    <span class="plabel">Mark driven/perturbed</span></label>
   <button id="morph-reset" onclick="resetMorphView()">Reset view</button>
   <label title="Raises far/background neuron brightness; front stays brightest">
    <span class="plabel">Background light:</span>
    <input type="range" id="morph-ambient" min="0" max="100" value="35"
     style="width:110px;vertical-align:middle" oninput="drawMorph()"></label>
   <button id="morph-play" onclick="toggleMorphPlay()">▶ Play voltage</button>
   <label title="Playback speed relative to simulated time">
    <span class="plabel">Speed:</span>
    <select id="morph-speed">
     <option value="0.1">0.1×</option>
     <option value="0.25">0.25×</option>
     <option value="0.5" selected>0.5×</option>
     <option value="1">1×</option>
    </select></label>
   <span class="note" id="morph-time"></span>
   <span class="note" id="morph-info">loading morphology…</span>
  </div>
  <canvas id="morph-canvas" height="520"></canvas>
  <p class="note" id="morph-status"></p>
  <p class="note"><b>Colour:</b> Activity = whole-run firing rate
  of the current/viewed run, viridis on a fixed 0 -&gt; 25 Hz scale
  (the same scale as the population-rate chart; at/above 25 Hz is
  the yellow end), 0 Hz = dark grey. With
  <b>Mark driven/perturbed</b> on, driven neurons are white and
  perturbed neurons are magenta (magenta wins if a neuron is both);
  marking overrides the rate colour and marked neurons stay visible
  even when <b>Show silent</b> is off. <b>Cell type</b> = one
  golden-angle hue per type (legend below; the two checkboxes apply
  to Activity mode only). Before the first run every neuron is dark
  grey. Skeleton lines are hemibrain 1.2 morphology via
  FlyBrainLab, downsampled to ~500 points per neuron; lines are
  opaque and depth-tested, brighter near and darker far, so far
  lines do not show through near ones. Drag to rotate,
  middle/right-drag (or Shift+drag) to pan, wheel to zoom,
  Reset view recentres. <b>Background light</b> raises far-neuron
  brightness so background arbors stay visible while front ones
  stay brightest. <b>Play voltage</b> animates the current run's
  voltage traces on active neurons only (whole-run rate ≥ 1 Hz;
  colour = spike glow on viridis, bright = recently spiked/
  spiking — one standard alpha-function spike curve
  (rise + exponential fade, τ = 15 ms simulated time) for every
  neuron, a display glow rather than the real voltage waveform,
  so spikes fade in/out instead of blinking; inactive neurons
  follow <b>Show silent</b> — uncheck
  it and they vanish instead of covering the active ones — and
  <b>Mark driven/perturbed</b> white/magenta is conserved during
  playback) at the chosen speed
  relative to simulated time; pause or finish restores the
  Activity/Cell-type colouring. Updates on RUN and when viewing a saved run; display only,
  not saved in the run config.</p>
  <details id="morph-legend-details">
   <summary>Cell-type legend<span id="morph-legend-count"></span></summary>
   <div class="morph-legend" id="morph-legend"></div>
  </details>
  </details>
 </div>
 <div class="panel" id="dose-panel"><h2 style="margin-top:2px">
  PCI vs dose (inhibition sweep)</h2>
  <div id="dose-body"><p class="note">No sweep yet. Choose a compound
  and press "PCI vs dose sweep" — the current config runs at dose
  0, 0.1, … 1.0, each run saved to history.</p></div>
 </div>
 <div class="panel"><h2 style="margin-top:2px">Voltage traces + spike raster</h2>
  <div>
   <button id="active-btn" onclick="selActive()">active neurons
    (≥1 Hz)</button>
   <button onclick="addRel('down')">+ downstream</button>
   <button onclick="addRel('up')">+ upstream</button>
   <button onclick="selAll()">all</button>
   <button onclick="selNone()">none</button>
   <label title="Display only — not saved in the run config">
    <span class="plabel">Min rate:</span> Minimum display rate (Hz)
    <input type="number" id="min-rate" value="1" min="0" step="0.5"
     style="width:64px" oninput="applyDisplaySet()"></label>
   <label title="Display only — not saved in the run config">
    <span class="plabel">Display set:</span> 
    <select id="display-set" onchange="applyDisplaySet()">
     <option value="above" selected>At/above minimum</option>
     <option value="below">Below minimum</option>
     <option value="nil">Nil (0 Hz only)</option>
    </select></label>
   <span class="note" id="sel-info"></span>
   <div class="note">Minimum rate and display set are display
   controls only — they persist across runs in this session and
   are not saved in the run config.</div>
  </div>
  <canvas id="chart" height="340"></canvas>
  <canvas id="tone-chart" height="110"></canvas>
  <div style="margin-top:6px">
   <b style="color:#4EC9B0">Population firing rate</b>
   <label title="Trailing running-mean window; display only">
    <span class="plabel">Window:</span> 
    <input type="range" id="pop-window" min="0" max="5" step="1"
     value="2" style="width:180px;vertical-align:middle"
     oninput="drawPopRate()">
    <span id="pop-window-label">100 ms</span></label>
   <span class="note">running mean over the previous window,
   Hz per neuron; selected neurons coloured by Hz on a fixed
   0 -&gt; 25 Hz scale (same colour = same Hz every run),
   faint grey = all neurons; solid coloured lines = enabled
   input channels, mean Hz per neuron in that channel, same
   window (toggle below; future recording input will overlay
   dashed in the channel colour); dashed magenta = effective
   noise sigma, dashed white = ACh impact (sedation; 1 = none)</span>
  </div>
  <canvas id="poprate-chart" height="130"></canvas>
  <div id="pop-channel-legend" class="note"></div>
  <p class="note" id="poprate-info">No run yet.</p>
  <canvas id="raster" height="190"></canvas>
  <p class="note" id="raster-info">Traces transferred at display
  resolution (2 ms at 3000 ms, coarser for longer runs; analysis
  at full 0.5 ms). Purple bands = perturbation pulses.
  Raster lists selected neurons that spiked, sorted by spike count.</p>
  <div id="checkboxes"></div>
 </div>
 <div class="panel"><details id="family-details">
  <summary style="color:#4EC9B0;font-weight:bold;font-size:15px">Firing rates by family
  (steady window 500 -&gt; 2000 ms)<span id="family-count"></span></summary>
  <div id="family-table"><p class="note">No run yet.</p></div>
  </details>
 </div>
 <div class="panel"><details>
  <summary><b>Protocol, parameters and network accounting</b>
  (v8 reference; setup-dashboard differences noted)</summary>
  <p class="note" style="font-size:12.5px;color:#D4D4D4">
  STEADY INPUT (default): 8 neurons receive tonic bump drive for the
  whole run — hDeltaH_01_C1_1, hDeltaH_03_C2_1, hDeltaH_04_C3_1,
  hDeltaH_07_C4_1, hDeltaH_08_C5_1, hDeltaH_11_C6_1, hDeltaH_12_C7_1,
  hDeltaH_14_C8_1 — Gaussian bump over columns C1 -&gt; C8
  (sigma 1.5 columns, centred between C4 and C5, peak-normalised;
  weights ~ [0.07, 0.26, 0.64, 1.00, 1.00, 0.64, 0.26, 0.07], sum
  3.94 vs 8 flat; drive value = PEAK drive). No other neuron receives
  external input unless you change the input channel (channels are
  explicit vetted lists in input_channels.json; bump centre / width /
  two-patch are setup-dashboard additions;
  two-patch positions are approximate/declared).
  Model: Izhikevich simple model [3]; a/b/c/d set per transmitter
  class in Izhikevich settings (factory default regular-spiking
  a=0.02, b=0.2 baseline, c=-65, d=8 for every class, identical and
  declared — guesses until recordings lock them; non-RS settings are
  flagged in run history) — integrators by
  design, so any resonance is loop-born. dt = 0.5 ms, two-half-step
  voltage update. One run = 3000 ms by default (duration control
  3000 -&gt; 60000 ms; PCI/steady windows anchored 500 -&gt; 2000 /
  2000 -&gt; 3000 ms however long the run); steady window
  500 -&gt; 2000 ms; perturbation starts 2000 ms (setup dashboard:
  FB5U pulse +15, 10 ms, or FB4Y episode +10, 2000 -&gt; 3000 ms —
  the static v8 episodes ran 1500 -&gt; 2500 ms; same neurons and
  dose, shifted window). Recurring perturbation repeats the pulse
  on/off (period = pulse duration + off interval) until run end
  (optogenetic-style); PCI is not
  calculated then (no single response window) and pair coherence
  is over the full run, gated by whole-run rates.
  NETWORK ACCOUNTING: the dataset has 417 neurons, all labelled in
  transmitters_417.json (341 Codex aggregation, 67 family-match,
  4 identity, 2 literature, 3 assumed-glutamate entries flagged);
  0 excluded. Simulated: 417 neurons, 1,157 reciprocal pairs.
  FAST COUPLING: sign(transmitter of source) x |w| x gain gamma [4];
  ACh +1, Glu -1 (GluCl convention), GABA -1. Synapses: exponential
  current, tau_syn = 5 ms. W rebuilt from the 417-neuron prepost3
  parsed_graph.json with the Phase 02 rule [1]; S computed in-script
  from the same pairs [2]. S and P are readouts compared afterwards —
  they never enter the dynamics.
  MONOAMINE -&gt; b MODULATION [6]: dopamine / serotonin / octopamine
  neurons send NO fast coupling. Each neuron j has a monoamine tone m_j — a
  leaky integral (tau_m = 250 ms) of the summed spike train of j's
  monoaminergic presynaptic partners (partners = nonzero W edge; tone
  not weighted by |w|); tau_m is a control (50 -&gt; 2000 ms, default
  250) and the per-spike increment rescales with it (0.2 at 250 ms),
  so a steady 20 Hz total input rate always gives m_j = 1. Neuron j
  integrates with b_j = b_class + delta_b*m_j/(1+m_j) at every step
  (soft saturation,
  receptor-occupancy form [17]; raw m readout unchanged).
  delta_b = 0 is the built-in
  control (monoamine neurons inert downstream).
  PERTURB QUEUE (v8): the 4 FB4Y instances only; the other 61
  monoamine instances (45 of them PFR dopamine) modulate b if
  recruited but are not stimulated. Background noise sigma (Idea B)
  is a setup-dashboard addition, default 0 = v8 exactly; noise
  inflates PCI strongly, so sigma = 0 is the control in any PCI
  comparison. Since 2026-12-17 noise variance is split into
   transmitter-class components in the loaded dataset proportions,
   each scaled by its class impact factor (monoamine spared):
   sigma_eff(t) = sigma * sqrt(sum_c frac_c * impact_c(t)^2) [16].
   Declared best-effort: exact only if all neurons innervating the
   NOI set were included, which they are not; improves with larger
   datasets. Runs earlier on 2026-12-17 used sigma*impact(ACh) and
   before that UNSCALED noise, so PCI values with sigma &gt; 0 +
   compound are not comparable across those changes. REGIME DEFINITIONS [11]: silent = mean steady-window
  rate across the network &lt; 1 Hz; locked = mean peak pair
  coherence &gt;= 0.98; otherwise partial — under revision at 417
  scope. PCI [15]: one simulation-analogue value per run, ACh readout
  (166 neurons), the only PCI number in this dashboard. The static
  v8 dashboard remains the declared-protocol record of the sweep;
  this tool is for exploration, and combined statistics here always
  print their exact run selection.
  INHIBITION (ANESTHETIC) [16], setup-dashboard addition per Bruno
  (2026-12-14): per-class impact factor scales fast synaptic effect
  (gamma * w * impact(source class, t)), driven input current and
   (since 2026-12-17) background noise sigma; W untouched,
   monoamine release/tone unscaled. General anesthetics
  impair excitatory (ACh) transmission strongly, inhibitory
  (Glu/GABA) little — adjustable Emax per class. Gaboxadol enhances
  GABA impact (opposite-mechanism control). Ketamine modelled as
  glutamate-impact suppression — declared assumption, mechanism
  unsure. Dose normalised 0 -&gt; 1, EC50 in 0 -&gt; 1, Hill curve,
  onset-delay + ramp (declared time compression).</p>
 </details></div>
 <div class="panel" id="sweep-panel"><h2 style="margin-top:2px">
  Gain / drive sweep map (current config)</h2>
  <div id="sweep-body"><p class="note">No sweep yet. Set the
  controls as you want them, choose gain/drive values in the left
  panel (above Run history) and press "Run sweep". Each cell:
  PCI on a fixed 0 -&gt; 0.8 colour scale, active-neuron count,
  regime, and the selected-set population-rate sparkline
  (100 ms bins, fixed y scale across cells). Click a cell for
  detail.</p></div>
  <div id="sweep-detail"></div>
 </div>
 <div class="panel"><details>
  <summary><b>Regime map + PCI grid — v8 reference only</b> (fixed
  protocol: gain x drive, delta_b = 0, bump, FB5U pulse, no noise;
  superseded for exploration by the sweep map above)</summary>
  <p class="note">Left: regime + Spearman(S_post, coherence), real W.
  Right: PCI (ACh readout). Purple outline = cell nearest the current
  run's gain/drive. Reference only — your run may differ in delta_b,
  noise, input or perturbation.</p>
  <div style="display:flex;gap:18px;flex-wrap:wrap">
   <div id="regime-grid"></div><div id="pci-grid"></div>
  </div>
 </details></div>
 <div class="panel" id="combined-panel"><details open id="combined-details">
  <summary><b>Combined statistics — reciprocal pairs table</b>
  (selected history runs)</summary>
  <div id="combined-body"><p class="note">No combined run yet. Tick
  history runs in the left panel and press "combined statistics".
  Per pair: mean coherence rank over runs where both neurons fire
  &gt;= 1 Hz (tie-averaged, 1 = highest), standout fraction (share of
  those runs ranked top 5), mean coherence and rates. Green rows =
  one/both partners receive steady input. Silent pairs (never both
  firing) are dimmed and unranked.</p></div>
 </details></div>
 <div class="panel"><details>
  <summary><b>Computational codex</b> (17 entries; [1]-[15] as v8
  dashboard, [16] inhibition)</summary>
  <table class="codex"><tr id="eq1"><td>[1]<br><a class="fn" href="#top" onclick="history.back();return false">&#8593; return</a></td><td style="width:42%"><b>Unified weight w (Phase 02)</b><div class="eqline"><math><mrow><mi>w</mi><mo>=</mo><mi>s</mi><mo>·</mo><mi>tanh</mi><mo>(</mo><mi>α</mi><mo>·</mo><mi>ln</mi><mfrac><msub><mtext>post</mtext><mi>z</mi></msub><mrow><msub><mtext>pre</mtext><mi>z</mi></msub><mo>+</mo><mi>ε</mi></mrow></mfrac><mo>)</mo></mrow></math></div><div class="eqline"><math><mrow><mi>s</mi><mo>=</mo><mfrac><mrow><msub><mtext>pre</mtext><mi>z</mi></msub><mo>+</mo><msub><mtext>post</mtext><mi>z</mi></msub></mrow><mn>2</mn></mfrac></mrow></math></div><div class="eqline"><math><mrow><mi>α</mi><mo>=</mo><mn>1</mn><mo>,</mo><mtext>&nbsp;&nbsp;</mtext><mi>ε</mi><mo>=</mo><mn>0.1</mn></mrow></math></div></td><td>One signed number per directed connection, built from the two FlyBrainLab prominence scores (pre_z, post_z). The sign says which side's z is larger — pre- vs post-dominance — NOT excitation vs inhibition. |w| feeds the coupling [4] and G [2].<div class='refs' style='margin-top:6px;border-top:1px dotted #3A3A3A;padding-top:4px'><b>References</b> — status: Literature (dataset provenance) + declared convention (the w formula itself). pre_z/post_z are FlyBrainLab prominence scores over hemibrain-derived connectivity; the signed tanh/log combination into w is this project&#x27;s Phase 02 construction, with no literature precedent claimed.<ul style='margin:2px 0 2px 16px;padding:0'><li>Lazar, A. A., Liu, T., Turkcan, M. K. &amp; Zhou, Y. (2021). Accelerating with FlyBrainLab the discovery of the functional logic of the Drosophila brain in the connectomic era. eLife 10: e62362. DOI: 10.7554/eLife.62362</li><li>Scheffer, L. K. et al. (2020). A connectome and analysis of the adult Drosophila central brain. eLife 9: e57443. DOI: 10.7554/eLife.57443</li></ul></div></td></tr><tr id="eq2"><td>[2]<br><a class="fn" href="#top" onclick="history.back();return false">&#8593; return</a></td><td style="width:42%"><b>Resonator score S_post</b><div class="eqline"><math><mrow><mi>G</mi><mo>=</mo><msqrt><mrow><mo>|</mo><msub><mi>w</mi><mtext>ab</mtext></msub><mo>|</mo><mo>·</mo><mo>|</mo><msub><mi>w</mi><mtext>ba</mtext></msub><mo>|</mo></mrow></msqrt></mrow></math></div><div class="eqline"><math><mrow><msub><mi>E</mi><mtext>post</mtext></msub><mo>=</mo><msqrt><mrow><msub><mtext>post</mtext><mi>z</mi></msub><mo>(</mo><mi>a</mi><mo>→</mo><mi>b</mi><mo>)</mo><mo>·</mo><msub><mtext>post</mtext><mi>z</mi></msub><mo>(</mo><mi>b</mi><mo>→</mo><mi>a</mi><mo>)</mo></mrow></msqrt></mrow></math></div><div class="eqline"><math><mrow><msub><mi>S</mi><mtext>post</mtext></msub><mo>=</mo><mi>G</mi><mo>·</mo><msub><mi>E</mi><mtext>post</mtext></msub></mrow></math></div></td><td>Defined only for reciprocal pairs (a→b and b→a both present). S rank is the pair's position when all 1,157 reciprocal pairs are ordered by S_post (1 = highest). S is the hypothesis under test: it never enters the dynamics and is only compared against the simulated coherence afterwards [9].<div class='refs' style='margin-top:6px;border-top:1px dotted #3A3A3A;padding-top:4px'><b>References</b> — status: Literature (G) + Saul&#x27;s construction (E_post, S_post). G is the geometric-mean leg strength, in the spirit of Onnela et al.&#x27;s weighted-motif intensity on a 2-cycle. E_post and the conjunction S_post = G·E_post are Saul&#x27;s construction: factors with precedents, conjunction without one.<ul style='margin:2px 0 2px 16px;padding:0'><li>Onnela, J.-P., Saramäki, J., Kertész, J. &amp; Kaski, K. (2005). Intensity and coherence of motifs in weighted complex networks. Physical Review E 71(6 Pt 2): 065103. DOI: 10.1103/PhysRevE.71.065103</li></ul></div></td></tr><tr id="eq3"><td>[3]<br><a class="fn" href="#top" onclick="history.back();return false">&#8593; return</a></td><td style="width:42%"><b>Neuron equations (Izhikevich; a/b/c/d per transmitter class)</b><div class="eqline"><math><mrow><mfrac><mrow><mi>d</mi><mi>v</mi></mrow><mrow><mi>d</mi><mi>t</mi></mrow></mfrac><mo>=</mo><mn>0.04</mn><msup><mi>v</mi><mn>2</mn></msup><mo>+</mo><mn>5</mn><mi>v</mi><mo>+</mo><mn>140</mn><mo>−</mo><mi>u</mi><mo>+</mo><mi>I</mi></mrow></math></div><div class="eqline"><math><mrow><mfrac><mrow><mi>d</mi><mi>u</mi></mrow><mrow><mi>d</mi><mi>t</mi></mrow></mfrac><mo>=</mo><mi>a</mi><mo>(</mo><mi>b</mi><mi>v</mi><mo>−</mo><mi>u</mi><mo>)</mo></mrow></math></div><div class="eqline"><math><mrow><mi>v</mi><mo>≥</mo><mn>30</mn><mo>⇒</mo><mi>v</mi><mo>←</mo><mi>c</mi><mo>,</mo><mtext>&nbsp;&nbsp;</mtext><mi>u</mi><mo>←</mo><mi>u</mi><mo>+</mo><mi>d</mi></mrow></math></div><div class="eqline"><math><mrow><mtext>factory&nbsp;default&nbsp;RS&nbsp;every&nbsp;class:&nbsp;</mtext><mi>a</mi><mo>=</mo><mn>0.02</mn><mo>,</mo><mtext>&nbsp;</mtext><mi>b</mi><mo>=</mo><mn>0.2</mn><mo>,</mo><mtext>&nbsp;</mtext><mi>c</mi><mo>=</mo><mo>−</mo><mn>65</mn><mo>,</mo><mtext>&nbsp;</mtext><mi>d</mi><mo>=</mo><mn>8</mn><mtext>;&nbsp;per-class&nbsp;controls&nbsp;2026-12-17</mtext><mo>;</mo><mtext>&nbsp;&nbsp;dt&nbsp;=&nbsp;0.5&nbsp;ms</mtext></mrow></math></div></td><td>v is voltage, u the recovery variable (the brake: u is pulled toward b·v and subtracts from v's growth). Regular-spiking parameters make every neuron an integrator by design — no neuron rings on its own, so any resonance is loop-born. I is the total input current: bump drive [5] plus synaptic current [4].<div class='refs' style='margin-top:6px;border-top:1px dotted #3A3A3A;padding-top:4px'><b>References</b> — status: Literature. Regular-spiking parameter set as in Izhikevich&#x27;s canonical table.<ul style='margin:2px 0 2px 16px;padding:0'><li>Izhikevich, E. M. (2003). Simple model of spiking neurons. IEEE Transactions on Neural Networks 14(6): 1569–1572. DOI: 10.1109/TNN.2003.820440</li><li>Izhikevich, E. M. (2007). Dynamical Systems in Neuroscience: The Geometry of Excitability and Bursting. MIT Press. ISBN 978-0-262-09043-8. DOI: 10.7551/mitpress/2526.001.0001</li></ul></div></td></tr><tr id="eq4"><td>[4]<br><a class="fn" href="#top" onclick="history.back();return false">&#8593; return</a></td><td style="width:42%"><b>Fast coupling</b><div class="eqline"><math><mrow><mi>C</mi><mo>[</mo><mtext>to,&nbsp;from</mtext><mo>]</mo><mo>=</mo><mtext>sign(transmitter&nbsp;of&nbsp;source)</mtext><mo>·</mo><mo>|</mo><mi>w</mi><mo>|</mo></mrow></math></div><div class="eqline"><math><mrow><mtext>ACh&nbsp;</mtext><mo>+</mo><mn>1</mn><mo>,</mo><mtext>&nbsp;Glu&nbsp;</mtext><mo>−</mo><mn>1</mn><mo>,</mo><mtext>&nbsp;GABA&nbsp;</mtext><mo>−</mo><mn>1</mn><mo>,</mo><mtext>&nbsp;monoamine&nbsp;</mtext><mn>0</mn></mrow></math></div><div class="eqline"><math><mrow><mtext>spike:&nbsp;</mtext><msub><mi>I</mi><mtext>syn</mtext></msub><mo>+=</mo><mi>γ</mi><mo>·</mo><mi>C</mi><mo>[</mo><mtext>to,&nbsp;from</mtext><mo>]</mo><mo>,</mo><mtext>&nbsp;decay&nbsp;</mtext><msup><mi>e</mi><mrow><mo>−</mo><mi>t</mi><mo>/</mo><msub><mi>τ</mi><mtext>syn</mtext></msub></mrow></msup><mo>,</mo><mtext>&nbsp;</mtext><msub><mi>τ</mi><mtext>syn</mtext></msub><mo>=</mo><mn>5</mn><mtext>&nbsp;ms</mtext></mrow></math></div><div class="eqline"><math><mrow><mi>γ</mi><mo>∈</mo><mo>{</mo><mn>10</mn><mo>,</mo><mn>20</mn><mo>,</mo><mn>30</mn><mo>,</mo><mn>60</mn><mo>,</mo><mn>100</mn><mo>}</mo><mtext>&nbsp;(sweep&nbsp;axis)</mtext></mrow></math></div></td><td>The sign of a synapse comes from the source's transmitter class, never from the sign of w [1]. γ converts the dimensionless w into current units; it is declared and swept because the Phase 02 rule discarded the absolute synaptic scale. Monoamine neurons have no fast coupling at all — they act through [6].<div class='refs' style='margin-top:6px;border-top:1px dotted #3A3A3A;padding-top:4px'><b>References</b> — status: Literature (transmitter labels) + declared convention (sign rule, gamma, tau_syn). Transmitter classes from FlyWire/Codex annotation and EM-based transmitter prediction; FB4Y serotonergic on Wolff et al. evidence. The sign-by-source-class rule (incl. Glu inhibitory via GluCl), gamma sweep and tau_syn = 5 ms are declared conventions.<ul style='margin:2px 0 2px 16px;padding:0'><li>Dorkenwald, S. et al.; FlyWire Consortium (2024). Neuronal wiring diagram of an adult brain. Nature 634(8032): 124–138. DOI: 10.1038/s41586-024-07558-y</li><li>Schlegel, P. et al.; FlyWire Consortium (2024). Whole-brain annotation and multi-connectome cell typing of Drosophila. Nature 634(8032): 139–152. DOI: 10.1038/s41586-024-07686-5</li><li>Eckstein, N. et al. (2024). Neurotransmitter classification from electron microscopy images at synaptic sites in Drosophila melanogaster. Cell 187(10): 2574–2594.e23. DOI: 10.1016/j.cell.2024.03.016</li><li>Wolff, T., Eddison, M., Chen, N., Nern, A., Sundaramurthi, P., Sitaraman, D. &amp; Rubin, G. M. (2025). Cell type-specific driver lines targeting the Drosophila central complex and their use to investigate neuropeptide expression and sleep regulation. eLife 14: RP104764. DOI: 10.7554/eLife.104764</li></ul></div></td></tr><tr id="eq5"><td>[5]<br><a class="fn" href="#top" onclick="history.back();return false">&#8593; return</a></td><td style="width:42%"><b>Bump input (tonic drive)</b><div class="eqline"><math><mrow><msub><mi>I</mi><mi>i</mi></msub><mo>=</mo><mtext>drive</mtext><mo>·</mo><mfrac><mrow><mi>exp</mi><mo>(</mo><mo>−</mo><msup><mrow><mo>(</mo><msub><mtext>col</mtext><mi>i</mi></msub><mo>−</mo><mtext>centre</mtext><mo>)</mo></mrow><mn>2</mn></msup><mo>/</mo><mo>(</mo><mn>2</mn><msup><mi>σ</mi><mn>2</mn></msup><mo>)</mo><mo>)</mo></mrow><mtext>peak</mtext></mfrac></mrow></math></div><div class="eqline"><math><mrow><mi>σ</mi><mo>=</mo><mn>1.5</mn><mtext>&nbsp;columns;&nbsp;centre&nbsp;between&nbsp;C4&nbsp;and&nbsp;C5</mtext></mrow></math></div><div class="eqline"><math><mrow><mtext>weights&nbsp;[0.07,&nbsp;0.26,&nbsp;0.64,&nbsp;1.00,&nbsp;1.00,&nbsp;0.64,&nbsp;0.26,&nbsp;0.07]&nbsp;over&nbsp;C1–C8</mtext></mrow></math></div><div class="eqline"><math><mrow><mtext>drive</mtext><mo>∈</mo><mo>{</mo><mn>2</mn><mo>,</mo><mn>4</mn><mo>,</mo><mn>6</mn><mo>,</mo><mn>10</mn><mo>,</mo><mn>16</mn><mo>}</mo><mtext>&nbsp;(peak&nbsp;current)</mtext></mrow></math></div></td><td>Constant current into the eight hDeltaH neurons for the whole run, shaped as a Gaussian bump over their true column order. The sweep's drive value is the PEAK current (an isolated neuron's rheobase is I ≈ 4, so drive 4 is threshold at the bump centre). One fixed bump position; no other neuron receives tonic drive.<div class='refs' style='margin-top:6px;border-top:1px dotted #3A3A3A;padding-top:4px'><b>References</b> — status: Literature (bump phenomenon) + declared convention (tonic drive). Activity bumps / ring-attractor dynamics in the central complex are established; representing input as a fixed tonic Gaussian current is a declared simplification.<ul style='margin:2px 0 2px 16px;padding:0'><li>Seelig, J. D. &amp; Jayaraman, V. (2015). Neural dynamics for landmark orientation and angular path integration. Nature 521(7551): 186–191. DOI: 10.1038/nature14446</li><li>Kim, S. S., Rouault, H., Druckmann, S. &amp; Jayaraman, V. (2017). Ring attractor dynamics in the Drosophila central brain. Science 356(6340): 849–853. DOI: 10.1126/science.aal4835</li></ul></div></td></tr><tr id="eq6"><td>[6]<br><a class="fn" href="#top" onclick="history.back();return false">&#8593; return</a></td><td style="width:42%"><b>Monoamine tone m and b modulation</b><div class="eqline"><math><mrow><msub><mi>m</mi><mi>j</mi></msub><mo>:</mo><mtext>&nbsp;leaky&nbsp;integral,&nbsp;</mtext><msub><mi>τ</mi><mi>m</mi></msub><mtext>&nbsp;control&nbsp;50&nbsp;-&gt;&nbsp;2000&nbsp;ms&nbsp;(default&nbsp;250),&nbsp;increment&nbsp;rescales&nbsp;(+0.2&nbsp;at&nbsp;250&nbsp;ms)</mtext></mrow></math></div><div class="eqline"><math><mrow><mtext>steady&nbsp;20&nbsp;Hz&nbsp;input</mtext><mo>⇒</mo><msub><mi>m</mi><mi>j</mi></msub><mo>=</mo><mn>1</mn></mrow></math></div><div class="eqline"><math><mrow><msub><mi>b</mi><mi>j</mi></msub><mo>=</mo><msub><mi>b</mi><mn>0</mn></msub><mo>+</mo><mi>Δ</mi><mi>b</mi><mo>·</mo><mfrac><msub><mi>m</mi><mi>j</mi></msub><mrow><mn>1</mn><mo>+</mo><msub><mi>m</mi><mi>j</mi></msub></mrow></mfrac><mtext>&nbsp;[17]</mtext></mrow></math></div><div class="eqline"><math><mrow><msub><mi>b</mi><mn>0</mn></msub><mo>=</mo><msub><mi>b</mi><mtext>class</mtext></msub><mtext>&nbsp;(0.2&nbsp;factory)</mtext><mo>,</mo><mtext>&nbsp;&nbsp;</mtext><mi>Δ</mi><mi>b</mi><mo>∈</mo><mn>0</mn><mtext>&nbsp;-&gt;&nbsp;</mtext><mn>0.12</mn><mtext>&nbsp;(slider, step 0.005; occupancy scale [17])</mtext></mrow></math></div></td><td>The declared monoamine convention: dopamine / serotonin / octopamine neurons send no fast current [4]; instead their activity builds a slow monoamine tone m in each target. m here is this model's notation for monoamine tone, not the Hodgkin–Huxley sodium activation gate m. that re-tunes the target's brake sensitivity b [3]. Δb = 0 is the inert control — same stimulation, no downstream effect. The prediction being read out: f0 [12] and damping [13] move together while the monoamine tone m is up. The dashboard headline and strip chart report monoamine tone m (mean/max over the perturbed monoamine neurons' targets, or over all neurons receiving any monoamine input when the perturbation is not monoamine) plus occupancy m/(1+m) mean/max [17] and the resulting b_eff range, so the delivered modulation is visible beside the Δb knob (slider 0 -> 0.12, step 0.005, occupancy scale; see [17] for saturation and legacy doubling).<div class='refs' style='margin-top:6px;border-top:1px dotted #3A3A3A;padding-top:4px'><b>References</b> — status: Literature (Gs/cAMP/HCN pathway) + declared convention (tone-to-b mapping). Monoamine GPCR -&gt; cAMP modulation of HCN channels is established physiology; compressing it into tone m raising Izhikevich b, with tau_m = 250 ms and +0.2/spike, is this model&#x27;s declared convention. Saturation of the effect: see [17].<ul style='margin:2px 0 2px 16px;padding:0'><li>Robinson, R. B. &amp; Siegelbaum, S. A. (2003). Hyperpolarization-activated cation currents: from molecules to physiological function. Annual Review of Physiology 65: 453–480. DOI: 10.1146/annurev.physiol.65.092101.142734</li></ul></div></td></tr><tr id="eq7"><td>[7]<br><a class="fn" href="#top" onclick="history.back();return false">&#8593; return</a></td><td style="width:42%"><b>Firing rate and the activity gate</b><div class="eqline"><math><mrow><mtext>rate</mtext><mo>=</mo><mfrac><mtext>spikes&nbsp;in&nbsp;window</mtext><mtext>window&nbsp;length</mtext></mfrac><mtext>&nbsp;(Hz);&nbsp;steady&nbsp;window&nbsp;500–2000&nbsp;ms</mtext></mrow></math></div><div class="eqline"><math><mrow><mtext>gate:&nbsp;</mtext><msub><mtext>rate</mtext><mi>A</mi></msub><mo>≥</mo><mn>1</mn><mtext>&nbsp;Hz&nbsp;and&nbsp;</mtext><msub><mtext>rate</mtext><mi>B</mi></msub><mo>≥</mo><mn>1</mn><mtext>&nbsp;Hz</mtext></mrow></math></div></td><td>Rate A / rate B are each neuron's mean rate over the partial grid points [11]. The gate exists because coherence [8] between two quiet traces reads ≈ 1.000 without any synchrony — pairs that never pass are marked (silent) and get no rank.<div class='refs' style='margin-top:6px;border-top:1px dotted #3A3A3A;padding-top:4px'><b>References</b> — status: Declared convention. The 1 Hz activity gate is this project&#x27;s convention to exclude quiet-trace coherence artefacts; no literature reference.</div></td></tr><tr id="eq8"><td>[8]<br><a class="fn" href="#top" onclick="history.back();return false">&#8593; return</a></td><td style="width:42%"><b>Coherence (per pair)</b><div class="eqline"><math><mrow><msub><mi>C</mi><mtext>xy</mtext></msub><mo>(</mo><mi>f</mi><mo>)</mo><mo>=</mo><mfrac><msup><mrow><mo>|</mo><msub><mi>P</mi><mtext>xy</mtext></msub><mo>(</mo><mi>f</mi><mo>)</mo><mo>|</mo></mrow><mn>2</mn></msup><mrow><msub><mi>P</mi><mtext>xx</mtext></msub><mo>(</mo><mi>f</mi><mo>)</mo><mo>·</mo><msub><mi>P</mi><mtext>yy</mtext></msub><mo>(</mo><mi>f</mi><mo>)</mo></mrow></mfrac><mtext>&nbsp;(Welch)</mtext></mrow></math></div><div class="eqline"><math><mrow><mtext>pair&nbsp;value</mtext><mo>=</mo><munder><mi>max</mi><mrow><mn>2</mn><mo>≤</mo><mi>f</mi><mo>≤</mo><mn>80</mn><mtext>&nbsp;Hz</mtext></mrow></munder><msub><mi>C</mi><mtext>xy</mtext></msub><mo>(</mo><mi>f</mi><mo>)</mo></mrow></math></div><div class="eqline"><math><mrow><mtext>512-sample&nbsp;(256&nbsp;ms)&nbsp;Hann&nbsp;segments,&nbsp;50%&nbsp;overlap,&nbsp;steady&nbsp;window</mtext></mrow></math></div><div class="eqline"><math><mrow><mtext>mean&nbsp;coherence</mtext><mo>=</mo><mtext>average&nbsp;over&nbsp;partial&nbsp;points&nbsp;[11]</mtext></mrow></math></div></td><td>Coherence measures phase-consistency — how reliably the two traces move together at some frequency. It tests togetherness, not loop structure: a reciprocal resonator, one-way entrainment, and shared input can all score high, which is why the shuffled control [9] and the perturbation readouts [12][13] carry the discriminating weight.<div class='refs' style='margin-top:6px;border-top:1px dotted #3A3A3A;padding-top:4px'><b>References</b> — status: Literature. Welch averaged-periodogram spectral estimation; band/segment choices declared in the entry.<ul style='margin:2px 0 2px 16px;padding:0'><li>Welch, P. D. (1967). The use of fast Fourier transform for the estimation of power spectra: a method based on time averaging over short, modified periodograms. IEEE Transactions on Audio and Electroacoustics 15(2): 70–73. DOI: 10.1109/TAU.1967.1161901</li></ul></div></td></tr><tr id="eq9"><td>[9]<br><a class="fn" href="#top" onclick="history.back();return false">&#8593; return</a></td><td style="width:42%"><b>Spearman ρ and the shuffled control</b><div class="eqline"><math><mrow><mi>ρ</mi><mo>=</mo><mi>corr</mi><mo>(</mo><mi>rank</mi><mo>(</mo><msub><mi>S</mi><mtext>post</mtext></msub><mo>)</mo><mo>,</mo><mi>rank</mi><mo>(</mo><mtext>coherence</mtext><mo>)</mo><mo>)</mo><mtext>&nbsp;per&nbsp;grid&nbsp;point</mtext></mrow></math></div><div class="eqline"><math><mrow><mtext>headline</mtext><mo>=</mo><mtext>mean&nbsp;</mtext><mi>ρ</mi><mtext>&nbsp;over&nbsp;partial&nbsp;points&nbsp;[11];&nbsp;gated&nbsp;</mtext><mi>ρ</mi><mtext>:&nbsp;pairs&nbsp;passing&nbsp;gate&nbsp;[7]</mtext></mrow></math></div><div class="eqline"><math><mrow><mtext>control:&nbsp;off-diagonal&nbsp;</mtext><mi>C</mi><mtext>&nbsp;values&nbsp;permuted&nbsp;(seed&nbsp;7)</mtext></mrow></math></div></td><td>This is the test of S: if S nominates real resonators, high-S pairs should cohere more than low-S pairs, and more than the same pairs do under shuffled wiring. The regime map shows raw ρ per grid point (real W); the headline reports raw and gated means, real vs shuffled.<div class='refs' style='margin-top:6px;border-top:1px dotted #3A3A3A;padding-top:4px'><b>References</b> — status: Literature (Spearman) + declared convention (shuffled control). Rank correlation after Spearman; the off-diagonal permutation control is this project&#x27;s declared null.<ul style='margin:2px 0 2px 16px;padding:0'><li>Spearman, C. (1904). The proof and measurement of association between two things. American Journal of Psychology 15(1): 72–101. DOI: 10.2307/1412159</li></ul></div></td></tr><tr id="eq10"><td>[10]<br><a class="fn" href="#top" onclick="history.back();return false">&#8593; return</a></td><td style="width:42%"><b>Coherence rank and standout fraction</b><div class="eqline"><math><mrow><mtext>rank:&nbsp;firing&nbsp;pairs&nbsp;ordered&nbsp;by&nbsp;coherence,&nbsp;1&nbsp;=&nbsp;highest,&nbsp;ties&nbsp;averaged</mtext></mrow></math></div><div class="eqline"><math><mrow><mtext>mean&nbsp;coherence&nbsp;rank</mtext><mo>=</mo><mtext>mean&nbsp;position&nbsp;over&nbsp;ranked&nbsp;points</mtext></mrow></math></div><div class="eqline"><math><mrow><mtext>standout&nbsp;fraction</mtext><mo>=</mo><mfrac><mtext>ranked&nbsp;points&nbsp;in&nbsp;top&nbsp;5</mtext><mtext>ranked&nbsp;points</mtext></mfrac></mrow></math></div></td><td>Where the pair actually sits in the coherence queue, as opposed to where S predicted it would sit [2]. A standout fraction of 0.36 means the pair made the coherence top 5 at 36% of the points where it could be ranked.<div class='refs' style='margin-top:6px;border-top:1px dotted #3A3A3A;padding-top:4px'><b>References</b> — status: Declared convention. Coherence rank / standout fraction are this project&#x27;s descriptive summaries; no literature reference.</div></td></tr><tr id="eq11"><td>[11]<br><a class="fn" href="#top" onclick="history.back();return false">&#8593; return</a></td><td style="width:42%"><b>Regimes (per grid point)</b><div class="eqline"><math><mrow><mtext>silent:&nbsp;mean&nbsp;rate</mtext><mo>&lt;</mo><mn>1</mn><mtext>&nbsp;Hz</mtext></mrow></math></div><div class="eqline"><math><mrow><mtext>locked:&nbsp;mean&nbsp;peak&nbsp;coherence</mtext><mo>≥</mo><mn>0.98</mn></mrow></math></div><div class="eqline"><math><mrow><mtext>else&nbsp;partial&nbsp;(from&nbsp;the&nbsp;real-W&nbsp;run)</mtext></mrow></math></div></td><td>Only partial points can discriminate S [9]: in silent points nothing fires, in locked points everything coheres with everything. All headline and per-pair statistics average over the partial points only.<div class='refs' style='margin-top:6px;border-top:1px dotted #3A3A3A;padding-top:4px'><b>References</b> — status: Declared convention. Silent/locked/partial regime thresholds are this project&#x27;s declared definitions (under revision at 417 scope); no literature reference.</div></td></tr><tr id="eq12"><td>[12]<br><a class="fn" href="#top" onclick="history.back();return false">&#8593; return</a></td><td style="width:42%"><b>f0 and Δf0 (perturbation readout)</b><div class="eqline"><math><mrow><msub><mi>f</mi><mn>0</mn></msub><mo>=</mo><mi>argmax</mi><mtext>&nbsp;FFT&nbsp;peak,&nbsp;mean-centred&nbsp;window,&nbsp;2–80&nbsp;Hz</mtext></mrow></math></div><div class="eqline"><math><mrow><mi>Δ</mi><msub><mi>f</mi><mn>0</mn></msub><mo>=</mo><msub><mi>f</mi><mn>0</mn></msub><mtext>(stim&nbsp;1500–2500&nbsp;ms)</mtext><mo>−</mo><msub><mi>f</mi><mn>0</mn></msub><mtext>(baseline&nbsp;500–1500&nbsp;ms)</mtext></mrow></math></div><div class="eqline"><math><mrow><mtext>column</mtext><mo>=</mo><mtext>mean&nbsp;over&nbsp;targets,&nbsp;then&nbsp;9&nbsp;grid&nbsp;points&nbsp;[14]</mtext></mrow></math></div><div class="eqline"><math><mrow><mo>|</mo><mi>Δ</mi><msub><mi>f</mi><mn>0</mn></msub><mo>|</mo><mo>=</mo><mtext>mean&nbsp;of&nbsp;|per-target&nbsp;</mtext><mi>Δ</mi><msub><mi>f</mi><mn>0</mn></msub><mo>|</mo></mrow></math></div></td><td>The signed column carries direction (rhythm sped up or slowed down) and cancels when targets move opposite ways; the |Δ| column carries typical size, direction-blind. Together they show direction-consistency: |signed| ≈ |Δ| means every target moved the same way.<div class='refs' style='margin-top:6px;border-top:1px dotted #3A3A3A;padding-top:4px'><b>References</b> — status: Literature (standard method). FFT peak frequency is a standard spectral readout; window/band choices declared.<ul style='margin:2px 0 2px 16px;padding:0'><li>Cooley, J. W. &amp; Tukey, J. W. (1965). An algorithm for the machine calculation of complex Fourier series. Mathematics of Computation 19(90): 297–301. DOI: 10.1090/S0025-5718-1965-0178586-1</li><li>Welch, P. D. (1967). The use of fast Fourier transform for the estimation of power spectra: a method based on time averaging over short, modified periodograms. IEEE Transactions on Audio and Electroacoustics 15(2): 70–73. DOI: 10.1109/TAU.1967.1161901</li></ul></div></td></tr><tr id="eq13"><td>[13]<br><a class="fn" href="#top" onclick="history.back();return false">&#8593; return</a></td><td style="width:42%"><b>Damping proxy and Δdamping (perturbation readout)</b><div class="eqline"><math><mrow><msub><mi>τ</mi><mtext>damp</mtext></msub><mo>=</mo><mtext>first&nbsp;lag&nbsp;</mtext><mi>τ</mi><mtext>&nbsp;with&nbsp;</mtext><mfrac><mrow><mi>R</mi><mo>(</mo><mi>τ</mi><mo>)</mo></mrow><mrow><mi>R</mi><mo>(</mo><mn>0</mn><mo>)</mo></mrow></mfrac><mo>&lt;</mo><mfrac><mn>1</mn><mi>e</mi></mfrac></mrow></math></div><div class="eqline"><math><mrow><mi>Δ</mi><mtext>damping</mtext><mo>,</mo><mtext>&nbsp;</mtext><mo>|</mo><mi>Δ</mi><mtext>damping</mtext><mo>|</mo><mtext>&nbsp;formed&nbsp;exactly&nbsp;as&nbsp;in&nbsp;[12]</mtext></mrow></math></div></td><td>R(τ) is the window's autocorrelation at lag τ, so the damping time is a decorrelation time: how long the trace keeps resembling itself, in ms (linearly interpolated; right-censored at the window length if R never falls below 1/e; NaN for a zero-variance window). Positive Δ = the trace decorrelates more slowly during stimulation (longer memory); negative = faster. It is a proxy measured on the trace, not a fitted decay constant and not the brake parameter b itself [3][6] — it can plateau when traces switch regime, so f0 [12] is the cleaner of the two readouts.<div class='refs' style='margin-top:6px;border-top:1px dotted #3A3A3A;padding-top:4px'><b>References</b> — status: Declared convention (standard quantity). Autocorrelation 1/e decorrelation time is a standard quantity; its use as a damping proxy here is declared, not a fitted decay constant.</div></td></tr><tr id="eq14"><td>[14]<br><a class="fn" href="#top" onclick="history.back();return false">&#8593; return</a></td><td style="width:42%"><b>Perturbation protocol</b><div class="eqline"><math><mrow><mtext>stimulate&nbsp;one&nbsp;monoamine&nbsp;neuron:&nbsp;</mtext><mo>+</mo><mn>10</mn><mtext>&nbsp;units,&nbsp;1500–2500&nbsp;ms</mtext></mrow></math></div><div class="eqline"><math><mrow><mtext>baseline&nbsp;500–1500&nbsp;ms;&nbsp;recovery&nbsp;1000&nbsp;ms;&nbsp;bump&nbsp;[5]&nbsp;on&nbsp;throughout</mtext></mrow></math></div><div class="eqline"><math><mrow><mn>9</mn><mtext>&nbsp;grid&nbsp;points&nbsp;</mtext><mo>×</mo><mtext>&nbsp;</mtext><mi>Δ</mi><mi>b</mi><mtext>&nbsp;[6]</mtext></mrow></math></div><div class="eqline"><math><mrow><mtext>targets:&nbsp;nonzero&nbsp;</mtext><mi>W</mi><mtext>&nbsp;edge&nbsp;from&nbsp;perturbed;&nbsp;non-targets:&nbsp;all&nbsp;others</mtext></mrow></math></div><div class="eqline"><math><mrow><mtext>mean&nbsp;monoamine&nbsp;tone&nbsp;m</mtext><mo>=</mo><mtext>mean&nbsp;</mtext><msub><mi>m</mi><mi>j</mi></msub><mtext>&nbsp;over&nbsp;targets&nbsp;(stim&nbsp;window),&nbsp;averaged&nbsp;over&nbsp;episodes</mtext></mrow></math></div></td><td>The Δb = 0 rows are the control: the same stimulation with the modulation switched off must move nothing downstream. Target vs non-target contrast is the specificity test — a real b-modulation effect moves targets and leaves non-targets put. Setup dashboard: perturbation is generic (cell type / instance / All) and can be RECURRING — optogenetic-style pulses from 2000 ms, on/off with period = pulse duration + off interval, until run end (duration 3000 -&gt; 60000 ms). Recurring mode has no single response window, so PCI [15] is not calculated (n/a); readout is entrainment/following, pair coherence is over the full run gated by whole-run rates, and combining recurring with single-shot runs warns because coherence windows differ.<div class='refs' style='margin-top:6px;border-top:1px dotted #3A3A3A;padding-top:4px'><b>References</b> — status: Declared convention + literature (genetic perturbation tools). The episode/recurring protocol is this project&#x27;s design, modelled on optogenetic excitation and conditional silencing (shibire^ts after Kitamoto).<ul style='margin:2px 0 2px 16px;padding:0'><li>Kitamoto, T. (2001). Conditional modification of behavior in Drosophila by targeted expression of a temperature-sensitive shibire allele in defined neurons. Journal of Neurobiology 47(2): 81–92. DOI: 10.1002/neu.1018</li></ul></div></td></tr><tr id="eq15"><td>[15]<br><a class="fn" href="#top" onclick="history.back();return false">&#8593; return</a></td><td style="width:42%"><b>PCI grid (perturbational complexity, simulation analogue)</b><div class="eqline"><math><mrow><msub><mi>x</mi><mi>j</mi></msub><mo>(</mo><mi>t</mi><mo>)</mo><mo>=</mo><mn>1</mn><mtext>&nbsp;iff&nbsp;</mtext><mtext>mean&nbsp;</mtext><msub><mi>v</mi><mi>j</mi></msub><mtext>&nbsp;in&nbsp;bin&nbsp;</mtext><mi>t</mi><mo>&gt;</mo><msub><mi>μ</mi><mi>j</mi></msub><mo>+</mo><mi>k</mi><msub><mi>σ</mi><mi>j</mi></msub></mrow></math></div><div class="eqline"><math><mrow><msub><mi>μ</mi><mi>j</mi></msub><mo>,</mo><mtext>&nbsp;</mtext><msub><mi>σ</mi><mi>j</mi></msub><mtext>&nbsp;from&nbsp;baseline&nbsp;bins&nbsp;500–2000&nbsp;ms;&nbsp;</mtext><mi>k</mi><mo>=</mo><mn>2</mn><mtext>,&nbsp;bin&nbsp;</mtext><mn>4</mn><mtext>&nbsp;ms</mtext></mrow></math></div><div class="eqline"><math><mrow><mtext>response&nbsp;2000–3000&nbsp;ms&nbsp;(FB5U&nbsp;pulse&nbsp;onset&nbsp;to&nbsp;run&nbsp;end);&nbsp;166&nbsp;ACh&nbsp;neurons&nbsp;×&nbsp;250&nbsp;bins</mtext></mrow></math></div><div class="eqline"><math><mrow><mi>p</mi><mo>=</mo><mtext>density&nbsp;of&nbsp;1s</mtext><mo>,</mo><mtext>&nbsp;&nbsp;</mtext><mi>H</mi><mo>=</mo><mo>−</mo><mi>p</mi><msub><mi>log</mi><mn>2</mn></msub><mi>p</mi><mo>−</mo><mo>(</mo><mn>1</mn><mo>−</mo><mi>p</mi><mo>)</mo><msub><mi>log</mi><mn>2</mn></msub><mo>(</mo><mn>1</mn><mo>−</mo><mi>p</mi><mo>)</mo></mrow></math></div><div class="eqline"><math><mrow><mi>L</mi><mo>=</mo><mn>166</mn><mo>×</mo><mn>250</mn><mo>=</mo><mn>41500</mn><mtext>&nbsp;bits,&nbsp;flattened&nbsp;neuron-by-neuron</mtext></mrow></math></div><div class="eqline"><math><mrow><mi>c</mi><mo>=</mo><mtext>LZ76&nbsp;phrase&nbsp;count</mtext><mo>,</mo><mtext>&nbsp;&nbsp;</mtext><msub><mi>c</mi><mtext>max</mtext></msub><mo>=</mo><mfrac><mrow><mi>L</mi><mi>H</mi></mrow><mrow><msub><mi>log</mi><mn>2</mn></msub><mo>(</mo><mi>L</mi><mi>H</mi><mo>)</mo></mrow></mfrac></mrow></math></div><div class="eqline"><math><mrow><mtext>PCI</mtext><mo>=</mo><mfrac><mi>c</mi><msub><mi>c</mi><mtext>max</mtext></msub></mfrac><mtext>&nbsp;(density&nbsp;0&nbsp;or&nbsp;1&nbsp;⇒&nbsp;PCI&nbsp;=&nbsp;0)</mtext></mrow></math></div></td><td>One PCI value per gain × drive grid point, from that point's real-W sweep run: the perturbation is the FB5U pulse at 2000 ms, the readout is the 166 acetylcholine neurons only (the cholinergic population a recording can see; the other 251 neurons are simulated but not read out here). Each neuron's voltage is binarised against its own baseline: active in a 4 ms response bin when the bin-mean voltage exceeds the baseline bin-mean mean μ plus k = 2 baseline SDs σ (population SD over the 500–2000 ms baseline bins). The binary matrix is flattened neuron-by-neuron and compressed with Lempel-Ziv (LZ76): c counts the distinct phrases in the parsing, and the Casali normalisation divides by the theoretical maximum phrase count for a matrix of this size and density. High PCI = the pulse response is widespread and varied; low PCI = it dies locally or everything does the same thing. This is a SIMULATION ANALOGUE of the clinical PCI (Casali et al.), not the clinical index: no source modelling, ground-truth neurons instead of electrodes, and a 10 ms current pulse instead of TMS. Caveat: where the baseline is silent, σ ≈ 0 and binarisation is nearly trivial — almost any depolarisation counts as active — so PCI there can saturate or mostly measure ignition size; the grid exists to show where PCI actually discriminates. Threshold and bin-width sensitivity (k = 1.5, 3; bins 2, 8 ms) is in phase5-sim-v8-sweep.csv, not the dashboard: this grid is deliberately the only PCI number shown.<div class='refs' style='margin-top:6px;border-top:1px dotted #3A3A3A;padding-top:4px'><b>References</b> — status: Literature + declared simulation analogue. PCI after Casali et al., Lempel-Ziv phrase count after Lempel &amp; Ziv, binary entropy after Shannon. Binarisation, ACh-only readout and pulse-instead-of-TMS are declared adaptations: a simulation analogue, not the clinical index.<ul style='margin:2px 0 2px 16px;padding:0'><li>Casali, A. G. et al. (2013). A theoretically based index of consciousness independent of sensory processing and behavior. Science Translational Medicine 5(198): 198ra105. DOI: 10.1126/scitranslmed.3006294</li><li>Lempel, A. &amp; Ziv, J. (1976). On the complexity of finite sequences. IEEE Transactions on Information Theory 22(1): 75–81. DOI: 10.1109/TIT.1976.1055501</li><li>Shannon, C. E. (1948). A mathematical theory of communication. Bell System Technical Journal 27(3): 379–423 (continued 27(4): 623–656). DOI: 10.1002/j.1538-7305.1948.tb01338.x</li></ul></div></td></tr><tr id="eq16"><td>[16]<br><a class="fn" href="#top" onclick="history.back();return false">&#8593; return</a></td><td style="width:42%"><b>Inhibition (anesthetic) impact factor</b><div class="eqline"><math><mrow><mtext>effective coupling</mtext><mo>=</mo><mi>γ</mi><mo>·</mo><mi>w</mi><mo>·</mo><mtext>impact(source class,&nbsp;t)</mtext></mrow></math></div><div class="eqline"><math><mrow><mtext>impact</mtext><mo>=</mo><mtext>max(0.02,&nbsp;1&nbsp;−&nbsp;E</mtext><msub><mtext>max</mtext><mtext>class</mtext></msub><mtext>&nbsp;·&nbsp;Hill)</mtext></mrow></math></div><div class="eqline"><math><mrow><mtext>Hill</mtext><mo>=</mo><mfrac><msup><mtext>dose</mtext><mi>n</mi></msup><mrow><msup><mtext>EC50</mtext><mi>n</mi></msup><mo>+</mo><msup><mtext>dose</mtext><mi>n</mi></msup></mrow></mfrac><mtext>&nbsp;&nbsp;dose, EC50 ∈ [0,1]</mtext></mrow></math></div><div class="eqline"><math><mrow><mtext>onset: impact 1 -&gt; full over [onset, onset+ramp] ms (smoothstep)</mtext></mrow></math></div><div class="eqline"><math><msub><mi>σ</mi><mtext>eff</mtext></msub><mo>(</mo><mi>t</mi><mo>)</mo><mo>=</mo><mi>σ</mi><mo>·</mo><msqrt><mrow><mo>Σ</mo><msub><mi>frac</mi><mi>c</mi></msub><mo>·</mo><msup><mrow><mtext>impact</mtext><msub><mi></mi><mi>c</mi></msub><mo>(</mo><mi>t</mi><mo>)</mo></mrow><mn>2</mn></msup></mrow></msqrt></math><mtext>&nbsp;&nbsp;background noise class components [16], since 2026-12-17</mtext></div></td><td>Bruno's spec (2026-12-14): anesthetics impair excitatory transmission, small effect on inhibitory — applied as known, adjustable. The synapses are still there but have less effect, so an impact factor scales synaptic effect [4] and driven input current; the weight W [1] is untouched, and monoamine release / tone [6] is NOT scaled (delta_b modulation survives anesthesia in this model). Compounds: ethanol / isoflurane (ACh Emax 0.9, Glu/GABA 0.2); gaboxadol, a GABA agonist, ENHANCES GABA impact (Emax -1.0, impact up to 2x, ACh near normal) — sedation by the opposite mechanism, a control condition; ketamine mechanism unsure (Bruno) — modelled as glutamate-impact suppression (Glu Emax 0.8), a DECLARED ASSUMPTION, not a claim. Dose is normalised 0 -&gt; 1 with EC50 in 0 -&gt; 1 (Bruno's preference, not mg/ml or %atm); graded Hill dose-response. Onset delay + ramp model drug application partway through a run; real onset is seconds and washout minutes, so sim ms are a declared time compression. Perturbation current injection itself is unscaled (it is an experimental stimulus, not transmission); its synaptic consequences are scaled. The PCI-vs-dose sweep runs the current config at dose 0, 0.1, … 1.0 (each saved) — the curve Bruno asked to see. ADDENDUM (2026-12-17, revised same day): background noise variance is split into transmitter-class components in the proportions of the loaded dataset (417 set: ACh 166, Glu 164, GABA 22, monoamine 65), each component scaled by its class impact factor, monoamine spared: sigma_eff(t) = sigma * sqrt(sum_c frac_c * impact_c(t)^2), onset ramp included, same sigma_eff for all neurons (background mixture). Rationale: injected noise substitutes background synaptic bombardment from outside the modelled set; under isoflurane only its cholinergic component is strongly suppressed, Glu/GABA components little, monoamine not at all — scaling the whole noise by ACh impact (the first version that morning) overstated suppression. Declared best-effort approximation: exact only if ALL neurons innervating the NOI set were included in the dataset, which they are not; it is better than full bombardment and improves with larger datasets (Saul). Before 2026-12-17 noise was unscaled and PCI stayed high at full dose (sham control showed PCI then mostly measured noise complexity); runs earlier on 2026-12-17 with ach_impact scaling, and earlier unscaled runs, with sigma &gt; 0 + compound are not directly comparable with class-component runs. The population-rate chart overlays sigma_eff(t) (dashed magenta, inner right axis) and impact(ACh, t) itself (dashed white, outer right axis 0 -&gt; 1) as a readout of the applied sedation time course (1 = no sedation).<div class='refs' style='margin-top:6px;border-top:1px dotted #3A3A3A;padding-top:4px'><b>References</b> — status: Literature (anesthetic pharmacology) + declared spec (Bruno, 2026-12-14). Most direct fly evidence: isoflurane impairs release at excitatory cholinergic synapses, sparing GABAergic/glutamatergic (Hines et al. 2024, Bruno's lab). General anesthetics act on specific transmitter-gated targets (Franks; Hemmings et al.); gaboxadol is a selective extrasynaptic GABA_A agonist (Wafford &amp; Ebert); excitatory-depress/inhibitory-enhance is agent-specific (Platholi &amp; Hemmings); fly isoflurane fragments ensembles rather than silencing (Troup et al.; Cohen et al.) and sensitivity is gated by monoaminergic modulation of fan-shaped-body sleep neurons (Kottler et al.) — relevant to the monoamine-spared assumption; ketamine NMDA antagonism (Zanos &amp; Gould) and ethanol transmitter systems (Chvilicek et al.) ground the declared compound presets. Per-class Emax values, normalised dose/EC50 and the ketamine assumption are declared, adjustable, per Bruno&#x27;s spec.<ul style='margin:2px 0 2px 16px;padding:0'><li>Hines, D. J., Kewin, A., Van De Poll, M., Anggono, V., Bademosi, A. T. &amp; van Swinderen, B. (2024). Synapse-specific trapping of SNARE machinery proteins in the anesthetized Drosophila brain. Journal of Neuroscience 44(24): e0588232024. DOI: 10.1523/JNEUROSCI.0588-23.2024 (free full text: PMC11170680) — isoflurane impaired synaptopHluorin-reported release at excitatory cholinergic synapses, little/no effect GABAergic/glutamatergic, MBON excitability unaffected: direct fly evidence for per-class impact factor, presynaptic locus.</li><li>Franks, N. P. (2008). General anaesthesia: from molecular targets to neuronal pathways of sleep and arousal. Nature Reviews Neuroscience 9(5): 370–386. DOI: 10.1038/nrn2372</li><li>Hemmings, H. C. Jr et al. (2019). Towards a comprehensive understanding of anesthetic mechanisms of action: a decade of discovery. Trends in Pharmacological Sciences 40(7): 464–481. DOI: 10.1016/j.tips.2019.05.001</li><li>Wafford, K. A. &amp; Ebert, B. (2006). Gaboxadol — a new awakening in sleep. Current Opinion in Pharmacology 6(1): 30–36. DOI: 10.1016/j.coph.2005.10.004</li><li>Platholi, J. &amp; Hemmings, H. C. Jr (2022). Effects of general anesthetics on synaptic transmission and plasticity. Current Neuropharmacology 20(1): 27–54. DOI: 10.2174/1570159X19666210803105232</li><li>Troup, M., Tainton-Heap, L. A. L. &amp; van Swinderen, B. (2023). Neural ensemble fragmentation in the anesthetized Drosophila brain. Journal of Neuroscience 43(14): 2537–2551. DOI: 10.1523/JNEUROSCI.1657-22.2023</li><li>Kottler, B. et al. (2013). A sleep/wake circuit controls isoflurane sensitivity in Drosophila. Current Biology 23(7): 594–598. DOI: 10.1016/j.cub.2013.02.021</li><li>Cohen, D., Zalucki, O. H., van Swinderen, B. &amp; Tsuchiya, N. (2016). Local versus global effects of isoflurane anesthesia on visual processing in the fly brain. eNeuro 3(4): ENEURO.0116-16.2016. DOI: 10.1523/ENEURO.0116-16.2016</li><li>Zanos, P. &amp; Gould, T. D. (2018). Mechanisms of ketamine action as an antidepressant. Molecular Psychiatry 23(4): 801–811. DOI: 10.1038/mp.2017.255</li><li>Chvilicek, M. M., Titos, I. &amp; Rothenfluh, A. (2020). The neurotransmitters involved in Drosophila alcohol-induced behaviors. Frontiers in Behavioral Neuroscience 14: 607700. DOI: 10.3389/fnbeh.2020.607700</li><li>Hill, A. V. (1910). The possible effects of the aggregation of the molecules of haemoglobin on its dissociation curves. Journal of Physiology 40: iv–vii (Proceedings of the Physiological Society). DOI: 10.1113/jphysiol.1910.sp001386</li></ul></div></td></tr><tr id="eq17"><td>[17]<br><a class="fn" href="#top" onclick="history.back();return false">&#8593; return</a></td><td style="width:42%"><b>Monoamine tone saturation (Hill/Langmuir occupancy)</b><div class="eqline"><math><mrow><mtext>occupancy</mtext><mo>=</mo><mfrac><msub><mi>m</mi><mi>j</mi></msub><mrow><mn>1</mn><mo>+</mo><msub><mi>m</mi><mi>j</mi></msub></mrow></mfrac></mrow></math></div><div class="eqline"><math><mrow><msub><mi>b</mi><mi>j</mi></msub><mo>=</mo><msub><mi>b</mi><mn>0</mn></msub><mo>+</mo><mi>Δ</mi><mi>b</mi><mo>·</mo><mtext>occupancy</mtext></mrow></math></div><div class="eqline">m = 1 (steady 20 Hz input) =&gt; occupancy 0.5; m -&gt; infinity =&gt; occupancy -&gt; 1</div></td><td>Standalone note, cross-linked from [6] (Saul, 2026-12-16). Raw monoamine tone m is unbounded as a leaky integral, but the biological quantity it stands in for — receptor occupancy / downstream signalling — cannot exceed 100%. Unbounded tone (b_eff = b0 + Δb·m) let recurring FB4Y stimulation drive m to 32.85 and b_eff to 1.186 at Δb = 0.03: a positive-feedback artefact with no biological counterpart, ruled out on principle. A hard cap min(m,1) has the right family but the wrong curve (a corner where biology is smooth). The adopted form is soft saturation, occupancy = m/(1+m): the standard Hill/Langmuir occupancy curve. Calibration: m = 1 gives occupancy 0.5, so the Δb slider was recalibrated 0 -&gt; 0.12 (Δb = 0.06 at m = 1 equals the old unbounded Δb = 0.03 effect); legacy saved configs have Δb doubled once on load, with a note, and new configs carry tone_saturation:"hill". Raw m readout (headline/strip) is unchanged; occupancy mean/max is reported beside it, and b_eff range is computed from occupancy.<div class='refs' style='margin-top:6px;border-top:1px dotted #3A3A3A;padding-top:4px'><b>References</b> — status: Literature (occupancy form) + declared calibration. Saturating occupancy m/(1+m) is the Hill/Langmuir form; K = 1 in tone units (m = 1 at steady 20 Hz input) and the doubled delta_b scale are declared calibration choices.<ul style='margin:2px 0 2px 16px;padding:0'><li>Hill, A. V. (1910). The possible effects of the aggregation of the molecules of haemoglobin on its dissociation curves. Journal of Physiology 40: iv–vii (Proceedings of the Physiological Society). DOI: 10.1113/jphysiol.1910.sp001386</li><li>Langmuir, I. (1918). The adsorption of gases on plane surfaces of glass, mica and platinum. Journal of the American Chemical Society 40(9): 1361–1403. DOI: 10.1021/ja02242a004</li></ul></div></td></tr></table><div class='refs-all' style='margin-top:10px'><b>Consolidated references (codex [1]-[17], deduplicated)</b><p class='note'>Status per entry is stated in each entry's References block: literature, declared convention, or Saul's construction. Also exported as phase5/codex-references.md in the repository.</p><ol style='margin:4px 0 4px 20px;padding:0'><li>Lazar, A. A., Liu, T., Turkcan, M. K. &amp; Zhou, Y. (2021). Accelerating with FlyBrainLab the discovery of the functional logic of the Drosophila brain in the connectomic era. eLife 10: e62362. DOI: 10.7554/eLife.62362</li><li>Scheffer, L. K. et al. (2020). A connectome and analysis of the adult Drosophila central brain. eLife 9: e57443. DOI: 10.7554/eLife.57443</li><li>Onnela, J.-P., Saramäki, J., Kertész, J. &amp; Kaski, K. (2005). Intensity and coherence of motifs in weighted complex networks. Physical Review E 71(6 Pt 2): 065103. DOI: 10.1103/PhysRevE.71.065103</li><li>Izhikevich, E. M. (2003). Simple model of spiking neurons. IEEE Transactions on Neural Networks 14(6): 1569–1572. DOI: 10.1109/TNN.2003.820440</li><li>Izhikevich, E. M. (2007). Dynamical Systems in Neuroscience: The Geometry of Excitability and Bursting. MIT Press. ISBN 978-0-262-09043-8. DOI: 10.7551/mitpress/2526.001.0001</li><li>Dorkenwald, S. et al.; FlyWire Consortium (2024). Neuronal wiring diagram of an adult brain. Nature 634(8032): 124–138. DOI: 10.1038/s41586-024-07558-y</li><li>Schlegel, P. et al.; FlyWire Consortium (2024). Whole-brain annotation and multi-connectome cell typing of Drosophila. Nature 634(8032): 139–152. DOI: 10.1038/s41586-024-07686-5</li><li>Eckstein, N. et al. (2024). Neurotransmitter classification from electron microscopy images at synaptic sites in Drosophila melanogaster. Cell 187(10): 2574–2594.e23. DOI: 10.1016/j.cell.2024.03.016</li><li>Wolff, T., Eddison, M., Chen, N., Nern, A., Sundaramurthi, P., Sitaraman, D. &amp; Rubin, G. M. (2025). Cell type-specific driver lines targeting the Drosophila central complex and their use to investigate neuropeptide expression and sleep regulation. eLife 14: RP104764. DOI: 10.7554/eLife.104764</li><li>Seelig, J. D. &amp; Jayaraman, V. (2015). Neural dynamics for landmark orientation and angular path integration. Nature 521(7551): 186–191. DOI: 10.1038/nature14446</li><li>Kim, S. S., Rouault, H., Druckmann, S. &amp; Jayaraman, V. (2017). Ring attractor dynamics in the Drosophila central brain. Science 356(6340): 849–853. DOI: 10.1126/science.aal4835</li><li>Robinson, R. B. &amp; Siegelbaum, S. A. (2003). Hyperpolarization-activated cation currents: from molecules to physiological function. Annual Review of Physiology 65: 453–480. DOI: 10.1146/annurev.physiol.65.092101.142734</li><li>Welch, P. D. (1967). The use of fast Fourier transform for the estimation of power spectra: a method based on time averaging over short, modified periodograms. IEEE Transactions on Audio and Electroacoustics 15(2): 70–73. DOI: 10.1109/TAU.1967.1161901</li><li>Spearman, C. (1904). The proof and measurement of association between two things. American Journal of Psychology 15(1): 72–101. DOI: 10.2307/1412159</li><li>Cooley, J. W. &amp; Tukey, J. W. (1965). An algorithm for the machine calculation of complex Fourier series. Mathematics of Computation 19(90): 297–301. DOI: 10.1090/S0025-5718-1965-0178586-1</li><li>Kitamoto, T. (2001). Conditional modification of behavior in Drosophila by targeted expression of a temperature-sensitive shibire allele in defined neurons. Journal of Neurobiology 47(2): 81–92. DOI: 10.1002/neu.1018</li><li>Casali, A. G. et al. (2013). A theoretically based index of consciousness independent of sensory processing and behavior. Science Translational Medicine 5(198): 198ra105. DOI: 10.1126/scitranslmed.3006294</li><li>Lempel, A. &amp; Ziv, J. (1976). On the complexity of finite sequences. IEEE Transactions on Information Theory 22(1): 75–81. DOI: 10.1109/TIT.1976.1055501</li><li>Shannon, C. E. (1948). A mathematical theory of communication. Bell System Technical Journal 27(3): 379–423 (continued 27(4): 623–656). DOI: 10.1002/j.1538-7305.1948.tb01338.x</li><li>Franks, N. P. (2008). General anaesthesia: from molecular targets to neuronal pathways of sleep and arousal. Nature Reviews Neuroscience 9(5): 370–386. DOI: 10.1038/nrn2372</li><li>Hemmings, H. C. Jr et al. (2019). Towards a comprehensive understanding of anesthetic mechanisms of action: a decade of discovery. Trends in Pharmacological Sciences 40(7): 464–481. DOI: 10.1016/j.tips.2019.05.001</li><li>Wafford, K. A. &amp; Ebert, B. (2006). Gaboxadol — a new awakening in sleep. Current Opinion in Pharmacology 6(1): 30–36. DOI: 10.1016/j.coph.2005.10.004</li><li>Hill, A. V. (1910). The possible effects of the aggregation of the molecules of haemoglobin on its dissociation curves. Journal of Physiology 40: iv–vii (Proceedings of the Physiological Society). DOI: 10.1113/jphysiol.1910.sp001386</li><li>Langmuir, I. (1918). The adsorption of gases on plane surfaces of glass, mica and platinum. Journal of the American Chemical Society 40(9): 1361–1403. DOI: 10.1021/ja02242a004</li><li>Platholi, J. &amp; Hemmings, H. C. Jr (2022). Effects of general anesthetics on synaptic transmission and plasticity. Current Neuropharmacology 20(1): 27–54. DOI: 10.2174/1570159X19666210803105232</li><li>Troup, M., Tainton-Heap, L. A. L. &amp; van Swinderen, B. (2023). Neural ensemble fragmentation in the anesthetized Drosophila brain. Journal of Neuroscience 43(14): 2537–2551. DOI: 10.1523/JNEUROSCI.1657-22.2023</li><li>Kottler, B. et al. (2013). A sleep/wake circuit controls isoflurane sensitivity in Drosophila. Current Biology 23(7): 594–598. DOI: 10.1016/j.cub.2013.02.021</li><li>Cohen, D., Zalucki, O. H., van Swinderen, B. &amp; Tsuchiya, N. (2016). Local versus global effects of isoflurane anesthesia on visual processing in the fly brain. eNeuro 3(4): ENEURO.0116-16.2016. DOI: 10.1523/ENEURO.0116-16.2016</li><li>Zanos, P. &amp; Gould, T. D. (2018). Mechanisms of ketamine action as an antidepressant. Molecular Psychiatry 23(4): 801–811. DOI: 10.1038/mp.2017.255</li><li>Chvilicek, M. M., Titos, I. &amp; Rothenfluh, A. (2020). The neurotransmitters involved in Drosophila alcohol-induced behaviors. Frontiers in Behavioral Neuroscience 14: 607700. DOI: 10.3389/fnbeh.2020.607700</li><li>Hines, D. J., Kewin, A., Van De Poll, M., Anggono, V., Bademosi, A. T. &amp; van Swinderen, B. (2024). Synapse-specific trapping of SNARE machinery proteins in the anesthetized Drosophila brain. Journal of Neuroscience 44(24): e0588232024. DOI: 10.1523/JNEUROSCI.0588-23.2024 (free full text: PMC11170680)</li></ol></div>
 </details></div>

</div>
</div>
<script>
"use strict";
const PALETTE = ["#F44747","#4EC9B0","#569CD6","#DCDCAA","#C586C0","#CE9178",
  "#B5CEA8","#FFD700","#FF8000","#00FFFF","#FF00FF","#9CDCFE"];
let META = null, RUN = null, selected = new Set(), history = [];
let SWEEP = null, sweepCell = -1;
let CHANNELS = [], FAMILIES = [];
let combineSel = new Set(), COMBINED = null, pairSort = {key:"S_rank",dir:1};
const REF_GRID = [{"gain": 10.0, "drive": 2.0, "regime": "silent", "pci": 0.0199, "rho": null}, {"gain": 10.0, "drive": 4.0, "regime": "silent", "pci": 0.1907, "rho": 0.09}, {"gain": 10.0, "drive": 6.0, "regime": "silent", "pci": 0.2072, "rho": 0.05}, {"gain": 10.0, "drive": 10.0, "regime": "silent", "pci": 0.1808, "rho": 0.05}, {"gain": 10.0, "drive": 16.0, "regime": "silent", "pci": 0.3563, "rho": 0.06}, {"gain": 20.0, "drive": 2.0, "regime": "silent", "pci": 0.0177, "rho": null}, {"gain": 20.0, "drive": 4.0, "regime": "silent", "pci": 0.1995, "rho": 0.05}, {"gain": 20.0, "drive": 6.0, "regime": "silent", "pci": 0.1543, "rho": 0.06}, {"gain": 20.0, "drive": 10.0, "regime": "silent", "pci": 0.2139, "rho": 0.05}, {"gain": 20.0, "drive": 16.0, "regime": "silent", "pci": 0.3738, "rho": 0.04}, {"gain": 30.0, "drive": 2.0, "regime": "silent", "pci": 0.0175, "rho": null}, {"gain": 30.0, "drive": 4.0, "regime": "silent", "pci": 0.2424, "rho": 0.05}, {"gain": 30.0, "drive": 6.0, "regime": "silent", "pci": 0.2294, "rho": 0.05}, {"gain": 30.0, "drive": 10.0, "regime": "silent", "pci": 0.3117, "rho": 0.05}, {"gain": 30.0, "drive": 16.0, "regime": "silent", "pci": 0.3682, "rho": 0.06}, {"gain": 60.0, "drive": 2.0, "regime": "silent", "pci": 0.0155, "rho": null}, {"gain": 60.0, "drive": 4.0, "regime": "silent", "pci": 0.271, "rho": 0.06}, {"gain": 60.0, "drive": 6.0, "regime": "silent", "pci": 0.2786, "rho": 0.04}, {"gain": 60.0, "drive": 10.0, "regime": "partial", "pci": 0.311, "rho": 0.06}, {"gain": 60.0, "drive": 16.0, "regime": "partial", "pci": 0.351, "rho": 0.07}, {"gain": 100.0, "drive": 2.0, "regime": "silent", "pci": 0.0136, "rho": null}, {"gain": 100.0, "drive": 4.0, "regime": "partial", "pci": 0.3243, "rho": -0.04}, {"gain": 100.0, "drive": 6.0, "regime": "partial", "pci": 0.2597, "rho": 0.0}, {"gain": 100.0, "drive": 10.0, "regime": "partial", "pci": 0.3321, "rho": -0.01}, {"gain": 100.0, "drive": 16.0, "regime": "partial", "pci": 0.347, "rho": 0.01}];
function renderGrids(){
  const gains=[...new Set(REF_GRID.map(r=>r.gain))].sort((a,b)=>b-a);
  const drives=[...new Set(REF_GRID.map(r=>r.drive))].sort((a,b)=>a-b);
  let nearest=null;
  if (RUN){
    let best=1e9;
    for (const r of REF_GRID){
      const d=Math.pow(Math.log(r.gain/RUN.config.gain),2)+
              Math.pow((r.drive-(((RUN.config.channels||[]).find(ch=>ch.enabled)||{}).drive||10))/8,2);
      if (d<best){best=d;nearest=r;}
    }
  }
  const cell=(r,txt,bg,fg)=>"<td class='"+
    (nearest===r?"nearest":"")+"' style='background:"+bg+";color:"+fg+
    "'>"+txt+"</td>";
  const head="<tr><th>gain \\ drive</th>"+
    drives.map(d=>"<th>"+d+"</th>").join("")+"</tr>";
  const RC={silent:"#404040",partial:"#4EC9B0",locked:"#C586C0"};
  const RT={silent:"#9A9A9A",partial:"#10241F",locked:"#2A1530"};
  $("regime-grid").innerHTML="<table class='grid'>"+head+gains.map(g=>
    "<tr><th>"+g+"</th>"+drives.map(d=>{
      const r=REF_GRID.find(x=>x.gain===g&&x.drive===d);
      return cell(r,r.regime+"<br>ρ="+(r.rho===null?"—":r.rho.toFixed(2)),
                  RC[r.regime],RT[r.regime]);}).join("")+"</tr>").join("")+
    "</table>";
  $("pci-grid").innerHTML="<table class='grid'>"+head+gains.map(g=>
    "<tr><th>"+g+"</th>"+drives.map(d=>{
      const r=REF_GRID.find(x=>x.gain===g&&x.drive===d);
      const a=Math.min(1,r.pci/0.4);
      return cell(r,r.pci.toFixed(3),
        "rgba(197,134,192,"+(0.08+0.75*a)+")","#FFFFFF");}).join("")+
    "</tr>").join("")+"</table>";
}
const $ = id => document.getElementById(id);

function setDb(v){ $("delta_b").value = v; $("delta_b-r").value = v; }
function bindPair(r, n){
  $(r).addEventListener("input", () => { $(n).value = $(r).value; });
  $(n).addEventListener("input", () => { $(r).value = $(n).value; });
}
bindPair("gain-r","gain");
bindPair("delta_b-r","delta_b");
bindPair("inhib_dose-r","inhib_dose");
bindPair("duration_ms-r","duration_ms");
bindPair("tau_m_ms-r","tau_m_ms");
const IZH_CLASSES = ["acetylcholine","glutamate","gaba","dopamine",
  "serotonin"];
const IZH_PRESETS = {RS:{a:0.02,b:0.2,c:-65,d:8},
  IB:{a:0.02,b:0.2,c:-55,d:4}, CH:{a:0.02,b:0.2,c:-50,d:2},
  FS:{a:0.1,b:0.2,c:-65,d:2}, LTS:{a:0.02,b:0.25,c:-65,d:2}};
function izhPreset(cls){
  const p = IZH_PRESETS[$("izh-"+cls+"-preset").value];
  if (!p) return;
  for (const k of ["a","b","c","d"]) $("izh-"+cls+"-"+k).value = p[k];
}
function izhEdited(cls){
  const row = {}; for (const k of ["a","b","c","d"])
    row[k] = parseFloat($("izh-"+cls+"-"+k).value);
  const name = Object.keys(IZH_PRESETS).find(n =>
    ["a","b","c","d"].every(k => IZH_PRESETS[n][k] === row[k]));
  $("izh-"+cls+"-preset").value = name || "Custom";
}
function readIzh(){
  const t = {};
  for (const cls of IZH_CLASSES){ t[cls] = {};
    for (const k of ["a","b","c","d"])
      t[cls][k] = parseFloat($("izh-"+cls+"-"+k).value); }
  return t;
}
function writeIzh(t, tau){
  for (const cls of IZH_CLASSES){
    const row = (t && t[cls]) || IZH_PRESETS.RS;
    for (const k of ["a","b","c","d"])
      $("izh-"+cls+"-"+k).value = row[k];
    izhEdited(cls);
  }
  const tv = (tau === undefined || tau === null) ? 250 : tau;
  $("tau_m_ms").value = tv; $("tau_m_ms-r").value = tv;
}
function izhReset(){
  writeIzh(null, 250);
  $("izh-status").textContent =
    "Reset to RS factory defaults + tau_m 250 ms (not saved as " +
    "your defaults until you press Save as my defaults).";
}
async function izhSaveDefaults(){
  try {
    const resp = await fetch("/api/izh_defaults", {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({izhikevich: readIzh(),
        tau_m_ms: parseFloat($("tau_m_ms").value)})});
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || resp.status);
    $("izh-default-note").textContent =
      "Active defaults: your locked defaults from " + data.path +
      " (loaded on page start).";
    $("izh-status").textContent = "Locked defaults saved to " +
      data.path;
  } catch (e) {
    $("izh-status").textContent = "Save defaults failed: " + e.message;
  }
}
function durationChanged(){
  const d = Math.min(60000, Math.max(3000,
    parseFloat($("duration_ms").value) || 3000));
  $("duration_ms").value = d; $("duration_ms-r").value = d;
  $("duration-note").textContent = d > 30000 ?
    "Long run: compute scales with duration (60 s of sim time " +
    "takes roughly half a minute); traces display at coarser " +
    "resolution. PCI windows stay anchored at the start." :
    (d > 3000 ? "PCI windows stay anchored 500 -> 2000 / " +
     "2000 -> 3000 ms; traces/raster span the full run." : "");
  $("inhib_onset_ms").max = d; $("inhib_ramp_ms").max = d;
}
function recurringChanged(){
  const on = $("recurring").checked;
  const dur = parseFloat($("pert_dur").value) || 10;
  const off = $("off_interval_ms");
  off.disabled = !on;
  if ((parseFloat(off.value) || 0) < 10) off.value = 10;
  const period = dur + (parseFloat(off.value) || 0);
  $("period-note").textContent = "Period (on + off): " + dur +
    " + " + off.value + " = " + period + " ms";
  $("recurring-note").textContent = on ?
    "Recurring ON: pulses at 2000 ms, on " + dur + " ms / off " +
    off.value + " ms (period " + period + " ms) until run end. " +
    "PCI not calculated (no single response window); dose sweep " +
    "unavailable. Pair coherence over the full run, gated by " +
    "whole-run rates." :
    "Single-shot: one perturbation at 2000 ms, PCI calculated. " +
    "Recurring: pulses at 2000 ms, then on/off until run end; " +
    "PCI is NOT calculated (no single response window) — readout " +
    "is entrainment/following in traces, raster, rates and coherence.";
}
const COMPOUND_PRESETS = {
  none:       {ach: 0.0, glu: 0.0, gaba: 0.0},
  ethanol:    {ach: 0.9, glu: 0.2, gaba: 0.2},
  isoflurane: {ach: 0.9, glu: 0.2, gaba: 0.2},
  gaboxadol:  {ach: 0.1, glu: 0.1, gaba: -1.0},
  ketamine:   {ach: 0.3, glu: 0.8, gaba: 0.1},
  custom:     {ach: 0.9, glu: 0.2, gaba: 0.2}};
const COMPOUND_NOTES = {
  none: "No inhibition (impact = 1 every class).",
  ethanol: "General anesthetic: excitatory (ACh) transmission " +
    "impaired strongly, inhibitory little (Bruno: known, adjustable).",
  isoflurane: "General anesthetic: excitatory (ACh) transmission " +
    "impaired strongly, inhibitory little (Bruno: known, adjustable).",
  gaboxadol: "GABA agonist: GABA impact ENHANCED on all target " +
    "neurons, ACh near normal — opposite-mechanism control.",
  ketamine: "Declared assumption (mechanism unsure, Bruno): " +
    "modelled as glutamate-impact suppression.",
  custom: "Custom Emax per class (starts from isoflurane values)."};
function compoundChanged(){
  const comp = $("inhib_compound").value;
  const pr = COMPOUND_PRESETS[comp];
  if (pr && comp !== "custom"){
    $("inhib_emax_ach").value = pr.ach;
    $("inhib_emax_glu").value = pr.glu;
    $("inhib_emax_gaba").value = pr.gaba;
  }
  $("inhib-note").textContent = COMPOUND_NOTES[comp] || "";
  inhibPreview();
}
function inhibImpactsJS(){
  const comp = $("inhib_compound").value;
  if (comp === "none") return {ach: 1, glu: 1, gaba: 1};
  const dose = parseFloat($("inhib_dose").value) || 0;
  const ec50 = parseFloat($("inhib_ec50").value) || 0;
  const n = parseFloat($("inhib_hill").value) || 2;
  const hill = dose <= 0 ? 0 : (ec50 <= 0 ? 1 :
    Math.pow(dose, n) / (Math.pow(ec50, n) + Math.pow(dose, n)));
  const f = id => Math.max(0.02,
    1 - (parseFloat($(id).value) || 0) * hill);
  return {ach: f("inhib_emax_ach"), glu: f("inhib_emax_glu"),
          gaba: f("inhib_emax_gaba")};
}
function noiseClassFractions(cfg){
  // Dataset class proportions [16]: from run config if recorded,
  // else counted from META classes (identical to server).
  if (cfg && cfg.noise_class_fractions)
    return cfg.noise_class_fractions;
  const fr = {acetylcholine: 0, glutamate: 0, gaba: 0,
              monoamine: 0};
  if (typeof META !== "undefined" && META && META.classes){
    const names = META.names || Object.keys(META.classes);
    for (const nm of names){
      const cls = META.classes[nm];
      const key = (cls === "dopamine" || cls === "serotonin" ||
        cls === "octopamine") ? "monoamine" : cls;
      if (key in fr) fr[key] += 1;
    }
    const n = Math.max(1, names.length);
    for (const k in fr) fr[k] /= n;
    return fr;
  }
  return {acetylcholine: 166/417, glutamate: 164/417,
          gaba: 22/417, monoamine: 65/417};
}
function inhibPreview(){
  const im = inhibImpactsJS();
  $("inhib-preview").textContent = "Impact at current dose: ACh " +
    im.ach.toFixed(2) + " · Glu " + im.glu.toFixed(2) +
    " · GABA " + im.gaba.toFixed(2) +
    " (monoamine release unscaled; background noise σ split " +
    "into class components, each scaled by its impact [16]).";
  const nn = $("noise-eff-note");
  if (nn){
    const sig = parseFloat($("noise_sigma").value) || 0;
    const comp = $("inhib_compound").value;
    const fr = noiseClassFractions(null);
    const factor = Math.sqrt(fr.acetylcholine * im.ach * im.ach +
      fr.glutamate * im.glu * im.glu +
      fr.gaba * im.gaba * im.gaba + fr.monoamine);
    nn.textContent = sig <= 0 ? "" :
      (comp !== "none" && Math.abs(factor - 1) > 1e-9
        ? "Effective noise σ at full effect: " +
          (sig * factor).toFixed(3) + " (= σ " + sig +
          " × class-component factor " + factor.toFixed(3) +
          "; fractions ACh " + fr.acetylcholine.toFixed(3) +
          " Glu " + fr.glutamate.toFixed(3) + " GABA " +
          fr.gaba.toFixed(3) + " monoamine " +
          fr.monoamine.toFixed(3) + " spared); σ_eff(t) " +
          "follows the onset ramp — dashed line, right axis " +
          "of the population-rate chart."
        : "Effective noise σ = " + sig +
          " (no class suppression at current compound/dose).");
  }
}
function inhibDesc(c){
  const comp = c.inhib_compound || "none";
  return comp === "none" ? "" :
    " · " + comp + " dose " + (c.inhib_dose || 0);
}
async function doDoseSweep(){
  const cfg = readConfig();
  if (cfg.recurring){
    $("run-err").textContent = "Dose sweep plots PCI, which is " +
      "not calculated for recurring perturbation — turn " +
      "recurring off.";
    return;
  }
  if (cfg.inhib_compound === "none"){
    $("run-err").textContent =
      "Dose sweep needs a compound (not None).";
    return;
  }
  const btn = $("dose-sweep-btn");
  const sweepNote = $("save-config").checked ? "" :
    " (Save Config is unchecked, but dose sweep always saves —" +
    " the curve is the record)";
  btn.disabled = true; $("run-err").textContent = "";
  $("dose-sweep-info").textContent =
    "running 11 doses (each saved)…" + sweepNote;
  $("dose-body").innerHTML = "<p class='note'>sweep running…</p>";
  try {
    const resp = await fetch("/api/dose_sweep", {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({config: cfg})});
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || resp.status);
    renderDoseSweep(data);
    $("dose-sweep-info").textContent = data.compound +
      " sweep done; 11 runs saved to history" + sweepNote;
    const hr = await fetch("/api/history");
    if (hr.ok){ history = await hr.json(); viewing = -1;
      renderHistory(); }
    $("dose-panel").scrollIntoView({behavior: "smooth"});
  } catch (e) {
    $("dose-body").innerHTML =
      "<p class='err'>Dose sweep failed: " + e.message + "</p>";
    $("dose-sweep-info").textContent = "sweep failed";
  } finally { btn.disabled = false; }
}
function renderDoseSweep(data){
  const pts = data.points;
  $("dose-body").innerHTML =
    "<p class='note'><b>" + data.compound + "</b> · EC50 " +
    data.ec50 + " · Hill " + data.hill + " · onset " + data.onset_ms +
    " ms, ramp " + data.ramp_ms + " ms · Emax ACh " + data.emax.ach +
    " / Glu " + data.emax.glu + " / GABA " + data.emax.gaba +
    ". Each point is a saved history run.</p>" +
    "<canvas id='dose-canvas' height='220'></canvas>" +
    "<table><tr><th>dose</th><th>PCI</th><th>density p</th>" +
    "<th>mean rate (Hz)</th><th>impact ACh/Glu/GABA</th><th>file</th></tr>" +
    pts.map(pt => "<tr><td>" + pt.dose.toFixed(1) + "</td><td>" +
      pt.pci.toFixed(3) + "</td><td>" + pt.p.toFixed(4) + "</td><td>" +
      pt.mean_rate.toFixed(2) + "</td><td>" +
      pt.impact.acetylcholine.toFixed(2) + " / " +
      pt.impact.glutamate.toFixed(2) + " / " +
      pt.impact.gaba.toFixed(2) + "</td><td>" + pt.saved_to +
      "</td></tr>").join("") + "</table>";
  const cv = $("dose-canvas"), ctx = cv.getContext("2d");
  const W = cv.clientWidth || 800, H = 220;
  cv.width = W; cv.height = H;
  ctx.fillStyle = "#1E1E1E"; ctx.fillRect(0, 0, W, H);
  const x0 = 46, x1 = W - 16, y0 = 12, y1 = H - 30;
  const ymax = Math.max(0.45, ...pts.map(pt => pt.pci)) * 1.1;
  const X = d => x0 + (x1 - x0) * d;
  const Y = v => y1 - (y1 - y0) * v / ymax;
  ctx.strokeStyle = "#3A3A3A"; ctx.fillStyle = "#9A9A9A";
  ctx.font = "11px sans-serif";
  for (const d of [0, 0.25, 0.5, 0.75, 1]){
    ctx.fillText(d.toFixed(2), X(d) - 10, H - 10);
    ctx.beginPath(); ctx.moveTo(X(d), y0); ctx.lineTo(X(d), y1);
    ctx.stroke();
  }
  for (const v of [0, 0.1, 0.2, 0.3, 0.4]){
    if (v > ymax) continue;
    ctx.fillText(v.toFixed(1), 14, Y(v) + 4);
    ctx.beginPath(); ctx.moveTo(x0, Y(v)); ctx.lineTo(x1, Y(v));
    ctx.stroke();
  }
  ctx.fillText("dose (normalised)", x1 - 110, H - 10);
  ctx.fillText("PCI", 14, y0 + 2);
  ctx.strokeStyle = "#C586C0"; ctx.lineWidth = 2; ctx.beginPath();
  pts.forEach((pt, i) => {
    if (i === 0) ctx.moveTo(X(pt.dose), Y(pt.pci));
    else ctx.lineTo(X(pt.dose), Y(pt.pci));
  });
  ctx.stroke(); ctx.lineWidth = 1;
  ctx.fillStyle = "#C586C0";
  for (const pt of pts){
    ctx.beginPath();
    ctx.arc(X(pt.dose), Y(pt.pci), 4, 0, 7); ctx.fill();
  }
}
function parseSweepList(id, name, hi){
  const txt = $(id).value.trim();
  const parts = txt.split(",").map(x => x.trim()).filter(x => x !== "");
  if (parts.length < 1 || parts.length > 8)
    throw new Error(name + " list needs 1 to 8 comma-separated values");
  const vals = parts.map(x => {
    const v = parseFloat(x);
    if (!isFinite(v) || v <= 0 || v > hi)
      throw new Error(name + " value '" + x + "' out of range " +
        "(must be > 0 and <= " + hi + ")");
    return v;
  });
  return [...new Set(vals)].sort((a, b) => a - b);
}
function viridisColour(t){
  t = Math.min(1, Math.max(0, t));
  const x = t * (VIRIDIS.length - 1), i = Math.min(
    VIRIDIS.length - 2, Math.floor(x)), f = x - i;
  const c = VIRIDIS[i].map((v, k) =>
    Math.round(v + (VIRIDIS[i + 1][k] - v) * f));
  return "rgb(" + c.join(",") + ")";
}
async function doSweep(){
  const cfg = readConfig();
  const btn = $("sweep-btn");
  try {
    if (cfg.recurring)
      throw new Error("gain/drive sweep maps PCI, which is not " +
        "calculated for recurring perturbation — turn recurring off");
    const gains = parseSweepList("sweep-gains", "gain", 300);
    const drives = parseSweepList("sweep-drives", "drive", 60);
    if (gains.length * drives.length > 64)
      throw new Error("sweep is limited to 64 cells");
    const save = $("save-config").checked;
    btn.disabled = true; $("run-err").textContent = "";
    $("sweep-info").textContent = "running " +
      (gains.length * drives.length) + " cells (3000 ms each)…";
    $("sweep-body").innerHTML =
      "<p class='note'>sweep running…</p>";
    $("sweep-detail").innerHTML = "";
    const resp = await fetch("/api/sweep", {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({config: cfg, gains: gains,
        drives: drives, save: save})});
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || resp.status);
    sweepCell = -1;
    renderSweep(data);
    $("sweep-info").textContent = "done in " + data.runtime_s +
      " s; " + (save ? "saved output/" + data.saved_to :
      "not saved (Save Config unchecked)");
    if (save){
      const hr = await fetch("/api/history");
      if (hr.ok){
        history = await hr.json();
        viewing = history.findIndex(h => h.saved_to === data.saved_to);
        renderHistory();
      }
    }
    setViewingBanner(save ?
      "Current sweep — saved as " + runTitle(data) :
      "Current sweep (not saved) · " + runTitle(data));
    $("sweep-panel").scrollIntoView({behavior: "smooth"});
  } catch (e) {
    $("run-err").textContent = "Sweep failed: " + e.message;
    $("sweep-info").textContent = "sweep failed";
    if (!SWEEP) $("sweep-body").innerHTML =
      "<p class='err'>Sweep failed: " + e.message + "</p>";
  } finally { btn.disabled = false; }
}
function drawSpark(cv, series, ymax, colour){
  const W = cv.clientWidth || 104, H = cv.clientHeight || 28;
  cv.width = W; cv.height = H;
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = colour; ctx.lineWidth = 1.5; ctx.beginPath();
  series.forEach((v, i) => {
    const x = series.length > 1 ? i / (series.length - 1) * (W - 2) + 1 : 1;
    const y = H - 2 - (H - 4) * Math.min(1, v / ymax);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
  // perturbation onset marker at 2000 ms (bin 20 of 30)
  ctx.strokeStyle = "rgba(255,255,255,.45)"; ctx.lineWidth = 1;
  const mx = 20 / (series.length - 1) * (W - 2) + 1;
  ctx.beginPath(); ctx.moveTo(mx, 0); ctx.lineTo(mx, H); ctx.stroke();
}
function renderSweep(data){
  SWEEP = data;
  const gainsDesc = [...data.gains].sort((a, b) => b - a);
  const ymax = Math.max(1, ...data.cells.flatMap(c => c.rate_series));
  const cur = (RUN && RUN.config) || data.config;
  const c = data.config;
  let html = "<p class='note'>Base config: γ/drive vary per cell; " +
    "Δb " + c.delta_b + ", σ<sub>noise</sub> " + c.noise_sigma +
    " (seed " + c.noise_seed + ", same every cell), channel " +
    channelsDesc(c) + ", pert " + pertDesc(c) +
    inhibDesc(c) + "; duration capped 3000 ms. Cell colour = PCI " +
    "on a fixed 0 -&gt; 0.8 scale (same colour = same PCI every " +
    "sweep); sparkline = selected-set population rate, 100 ms " +
    "bins, fixed y scale 0 -&gt; " + ymax.toFixed(1) +
    " Hz/neuron across cells, white tick = perturbation onset " +
    "2000 ms. Purple outline = current run's gain/drive cell.</p>" +
    "<div class='sweep-legend'></div>" +
    "<p class='note' style='display:flex;justify-content:space-between'>" +
    "<span>PCI 0</span><span>0.2</span><span>0.4</span>" +
    "<span>0.6</span><span>0.8+</span></p>" +
    "<table class='grid sweep'><tr><th>gain \\ drive</th>" +
    data.drives.map(d => "<th>" + d + "</th>").join("") + "</tr>";
  for (const g of gainsDesc){
    html += "<tr><th>" + g + "</th>";
    for (const d of data.drives){
      const idx = data.cells.findIndex(
        x => x.gain === g && x.drive === d);
      const cell = data.cells[idx];
      const fg = cell.pci / 0.8 > 0.55 ? "#10241F" : "#FFFFFF";
      const curDrive = ((cur.channels || []).find(ch => ch.enabled)
        || {}).drive;
      const isCur = cur && Math.abs(cur.gain - g) < 1e-9 &&
        Math.abs(curDrive - d) < 1e-9;
      html += "<td class='" + (idx === sweepCell ? "selcell" :
        isCur ? "curcell" : "") + "' style='background:" +
        viridisColour(cell.pci / 0.8) + ";color:" + fg +
        "' onclick='selectSweepCell(" + idx + ")' title='gain " +
        g + ", drive " + d + " — click for detail'>" +
        "<b>" + cell.pci.toFixed(3) + "</b><br>" +
        cell.active_neurons + " active · " + cell.regime +
        "<canvas class='sweep-spark' data-idx='" + idx +
        "' height='28'></canvas></td>";
    }
    html += "</tr>";
  }
  html += "</table>";
  $("sweep-body").innerHTML = html;
  document.querySelectorAll(".sweep-spark").forEach(cv => {
    const cell = data.cells[parseInt(cv.dataset.idx, 10)];
    drawSpark(cv, cell.rate_series, ymax,
      cell.pci / 0.8 > 0.55 ? "#10241F" : "#FFFFFF");
  });
  if (sweepCell >= 0 && sweepCell < data.cells.length)
    renderSweepDetail();
  else $("sweep-detail").innerHTML =
    "<p class='note'>Click a cell for its rate line and detail.</p>";
}
function selectSweepCell(idx){
  sweepCell = idx;
  renderSweep(SWEEP);
}
function renderSweepDetail(){
  const cell = SWEEP.cells[sweepCell];
  const ymax = Math.max(1, ...SWEEP.cells.flatMap(c => c.rate_series));
  $("sweep-detail").innerHTML =
    "<p><b>Cell gain " + cell.gain + ", drive " + cell.drive +
    "</b> — PCI " + cell.pci.toFixed(3) + " (density p " +
    cell.p.toFixed(4) + "), " + cell.active_neurons +
    " active ≥1 Hz (steady window), regime " + cell.regime +
    ", mean rate " + cell.mean_rate.toFixed(2) +
    " Hz/neuron (500 -&gt; 2000 ms). Selected set (" +
    cell.n_selected + " neurons): baseline 500 -&gt; 2000 ms " +
    cell.rate_baseline.toFixed(2) + " Hz/neuron, response " +
    "2000 -&gt; 3000 ms " + cell.rate_response.toFixed(2) +
    " Hz/neuron.</p>" +
    "<canvas id='sweep-detail-canvas' height='120'></canvas>" +
    "<p class='note'>Selected-set population rate, 100 ms bins, " +
    "y scale 0 -&gt; " + ymax.toFixed(1) +
    " Hz/neuron (same fixed scale as the sparklines); white tick " +
    "= perturbation onset 2000 ms.</p>" +
    "<button onclick='loadSweepCell()'>load cell config " +
    "(base config at gain " + cell.gain + ", drive " + cell.drive +
    ")</button>";
  drawSpark($("sweep-detail-canvas"), cell.rate_series, ymax,
    "#4EC9B0");
}
function loadSweepCell(){
  const cell = SWEEP.cells[sweepCell];
  writeConfig(SWEEP.config);
  $("gain").value = cell.gain; $("gain-r").value = cell.gain;
  CHANNELS.forEach(ch => { if (ch.enabled) ch.drive = cell.drive; });
  renderChannels();
  $("run-status").textContent = "loaded sweep cell config: gain " +
    cell.gain + ", drive " + cell.drive +
    " (press RUN for the full dashboard)";
  window.scrollTo({top: 0, behavior: "smooth"});
}
const MONO_CLASSES = ["dopamine", "serotonin", "octopamine"];
function pertFamily(type){
  return FAMILIES.find(f => f.family === type) || null;
}
function pertClasses(type){
  const fam = pertFamily(type);
  if (!fam) return [];
  return [...new Set(fam.neurons.map(nm => META.classes[nm]))].sort();
}
function pertMechanism(){
  const type = $("pert_type").value;
  const el = $("pert-mechanism");
  if (type === "none"){ el.textContent = "No perturbation."; return; }
  const cls = pertClasses(type);
  const mono = cls.filter(c => MONO_CLASSES.includes(c));
  const fast = cls.filter(c => !MONO_CLASSES.includes(c));
  let txt = type + " transmitter class: " + cls.join(", ") + ". ";
  if (mono.length && !fast.length)
    txt += "Monoamine: spikes raise monoamine tone m(t) in " +
      "partners, " +
      "Δb modulates b (episode defaults +10, 1000 ms).";
  else if (fast.length && !mono.length)
    txt += "Fast transmitter: direct current injection, signed " +
      "synaptic output; Δb acts only via recruited monoamine " +
      "neurons (pulse defaults +15, 10 ms).";
  else
    txt += "Mixed classes (" + mono.join("/") + " monoamine, " +
      fast.join("/") + " fast): monoamine instances act via " +
      "monoamine tone m -> Δb, fast instances via signed " +
      "synaptic output.";
  el.textContent = txt;
}
function renderPertTypes(keep){
  const sel = $("pert_type");
  const cur = keep || sel.value || "FB5U";
  sel.innerHTML = "<option value='none'>None</option>" +
    FAMILIES.map(f => "<option value='" +
      f.family.replace(/'/g, "&#39;") + "'>" + f.family + " (" +
      f.neurons.length + ")</option>").join("");
  sel.value = (cur === "none" || pertFamily(cur)) ? cur : "FB5U";
  pertTypeChanged(false);
}
function pertTypeChanged(manual){
  const type = $("pert_type").value;
  const fam = pertFamily(type);
  const inst = $("pert_instance");
  const prev = inst.value;
  if (!fam){
    inst.innerHTML = "<option>All</option>";
    inst.disabled = true;
  } else {
    inst.disabled = false;
    inst.innerHTML = "<option>All</option>" + fam.neurons.map(nm =>
      "<option>" + nm + "</option>").join("");
    if ([...inst.options].some(o => o.value === prev)) inst.value = prev;
  }
  if (manual && fam){
    // mechanism defaults, as the old radio buttons set them
    const monoOnly = pertClasses(type).every(
      c => MONO_CLASSES.includes(c));
    if (monoOnly){ $("pert_amp").value = 10; $("pert_dur").value = 1000; }
    else { $("pert_amp").value = 15; $("pert_dur").value = 10; }
  }
  pertMechanism();
}
function pertDesc(c){
  if (c.pert_type){
    if (c.pert_type === "none") return "none";
    return c.pert_type + " / " + (c.pert_instance || "All") +
      (c.recurring ? " recurring on " + c.pert_dur + "ms/off " +
       (c.off_interval_ms !== undefined ? c.off_interval_ms :
        (c.interval_ms || 1010) - c.pert_dur) + "ms" : "");
  }
  if (c.pert_mode === "pulse") return "FB5U / All";
  if (c.pert_mode === "fb4y_single") return "FB4Y / " + c.pert_neuron;
  if (c.pert_mode === "fb4y_all") return "FB4Y / All";
  return "none";
}

function channelByName(name){
  return CHANNELS.find(c => c.name === name) || null;
}
let EDITING_CHANNEL = null;
function escAttr(x){ return String(x).replace(/'/g, "&#39;")
  .replace(/"/g, "&quot;"); }
const CHANNEL_COLOURS = ["#F44747", "#4FC1FF", "#FFD700",
  "#FF6B9D", "#7EE787", "#FFA657", "#C586C0", "#4EC9B0"];
function channelColour(i){
  return CHANNEL_COLOURS[i % CHANNEL_COLOURS.length];
}
const POP_CHANNEL_HIDDEN = new Set();
let POP_CHANNEL_LEGEND_SIG = "";
function renderChannels(){
  let enabledRank = -1;
  $("channel-list").innerHTML = CHANNELS.map((c, i) => {
    if (c.enabled) enabledRank += 1;
    const chip = c.enabled
      ? "<span title='Channel colour in population chart' " +
        "style='display:inline-block;width:11px;height:11px;" +
        "border-radius:2px;background:" +
        channelColour(enabledRank) + "'></span> "
      : "<span style='display:inline-block;width:11px;" +
        "height:11px;border-radius:2px;border:1px solid #666'>" +
        "</span> ";
    return (
    "<div class='ctl' style='display:flex;gap:6px;align-items:center'>" +
    "<label title='Enable for runs'><input type='checkbox' " +
    (c.enabled ? "checked " : "") + (c.disabled ? "disabled " : "") +
    "onchange='toggleChannel(" + i + ", this.checked)'></label>" +
    "<span style='flex:1'>" + chip + "<b>" + escHtml(c.name) +
    "</b> (" +
    c.neurons.length + " neurons, " + c.profile + ", drive " +
    (c.drive === undefined ? 10 : c.drive) + ")" +
    (c.disabled ? " — DISABLED, missing: " +
      escHtml((c.missing || []).join(", ") || "empty list") : "") +
    "</span>" +
    "<button onclick='openChannelEditor(" + i + ")'>Edit</button>" +
    "<button class='del' onclick='deleteChannel(" + i +
    ")'>Delete</button></div>"); }).join("") ||
    "<p class='note'>No channels — create one below.</p>";
  const en = CHANNELS.filter(c => c.enabled);
  $("channel-info").textContent = en.length +
    " enabled channel(s)" + (en.length ? ": " +
    en.map(c => c.name).join(", ") : " — no tonic input");
}
function overlapHolder(neurons, exceptName){
  for (const c of CHANNELS){
    if (!c.enabled || c.name === exceptName) continue;
    const clash = neurons.find(nm => c.neurons.includes(nm));
    if (clash) return {neuron: clash, holder: c.name};
  }
  return null;
}
async function persistChannel(ch, replace){
  const resp = await fetch("/api/channels/add", {method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({...ch, replace: !!replace,
      generated_by: ch.generated_by || "channel editor",
      note: ch.note || ""})});
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.error || resp.status);
  CHANNELS = data.channels;
}
async function toggleChannel(i, on){
  const c = CHANNELS[i];
  if (on){
    const clash = overlapHolder(c.neurons, c.name);
    if (clash){
      $("run-err").textContent = "Cannot enable '" + c.name +
        "': neuron " + clash.neuron + " is already driven by " +
        "enabled channel '" + clash.holder + "'.";
      renderChannels(); return;
    }
  }
  c.enabled = on;
  try { await persistChannel(c, true); }
  catch (e) { $("run-err").textContent = e.message; }
  renderChannels();
}
function editorProfileChanged(){
  $("ed-bump-controls").style.display =
    $("ed-profile").value === "bump" ? "" : "none";
}
function openChannelEditor(i){
  EDITING_CHANNEL = (i === null || i === undefined) ? null : i;
  const c = EDITING_CHANNEL === null ? null : CHANNELS[i];
  $("ed-name").value = c ? c.name : "";
  $("ed-profile").value = c ? c.profile : "flat";
  $("ed-drive").value = c && c.drive !== undefined ? c.drive : 10;
  $("ed-neurons").value = c ? c.neurons.join(", ") : "";
  $("ed-bump_centre").value =
    c && c.bump_centre !== undefined ? c.bump_centre : 4.5;
  $("ed-bump_sigma").value =
    c && c.bump_sigma !== undefined ? c.bump_sigma : 1.5;
  document.querySelectorAll("input[name=ed_two_patch]").forEach(r =>
    r.checked = (r.value === ((c && c.two_patch) || "off")));
  $("ed-err").textContent = "";
  editorProfileChanged();
  $("channel-editor").style.display = "";
  $("ed-name").focus();
}
function closeChannelEditor(){
  $("channel-editor").style.display = "none";
  EDITING_CHANNEL = null;
}
async function saveChannelEditor(){
  const name = $("ed-name").value.trim();
  const neurons = $("ed-neurons").value.split(/[\s,]+/)
    .filter(x => x.length);
  const old = EDITING_CHANNEL === null ? null :
    CHANNELS[EDITING_CHANNEL];
  const ch = {name: name, neurons: neurons,
    profile: $("ed-profile").value,
    enabled: old ? !!old.enabled : true,
    drive: parseFloat($("ed-drive").value),
    bump_centre: parseFloat($("ed-bump_centre").value),
    bump_sigma: parseFloat($("ed-bump_sigma").value),
    two_patch: document.querySelector(
      "input[name=ed_two_patch]:checked").value,
    coordinate: (old && old.name === name &&
      JSON.stringify(old.neurons) === JSON.stringify(neurons)) ?
      old.coordinate : null,
    generated_by: old ? old.generated_by : "channel editor",
    note: old ? old.note : ""};
  if (!name || !neurons.length){
    $("ed-err").textContent = "name and neuron list required";
    return;
  }
  if (ch.enabled){
    const clash = overlapHolder(neurons, old ? old.name : name);
    if (clash){
      $("ed-err").textContent = "Neuron " + clash.neuron +
        " is already driven by enabled channel '" + clash.holder +
        "' — a neuron may belong to only one enabled channel.";
      return;
    }
  }
  try {
    if (old && old.name !== name){
      await fetch("/api/channels/delete", {method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({name: old.name})});
    }
    await persistChannel(ch, !!old);
    closeChannelEditor(); renderChannels();
    $("run-status").textContent = "channel saved: " + name;
  } catch (e) { $("ed-err").textContent = e.message; }
}
async function deleteChannel(i){
  const name = CHANNELS[i].name;
  if (!confirm("Delete channel '" + name +
      "' from input_channels.json? Saved runs keep their channel " +
      "snapshot and stay viewable.")) return;
  try {
    const resp = await fetch("/api/channels/delete", {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({name: name})});
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || resp.status);
    CHANNELS = data.channels; renderChannels();
    $("run-status").textContent = "channel deleted: " + name;
  } catch (e) {
    $("run-err").textContent = "Delete channel failed: " + e.message;
  }
}
function fillEditorFromFamily(fi, profile){
  const fam = FAMILIES[fi];
  if ($("channel-editor").style.display === "none")
    openChannelEditor(null);
  $("ed-name").value = fam.family + " " + profile;
  $("ed-profile").value = profile;
  $("ed-neurons").value = fam.neurons.join(", ");
  editorProfileChanged();
}
function renderBrowser(){
  $("browser").innerHTML = FAMILIES.map((f, fi) =>
    "<details><summary>" + f.family + " (" + f.neurons.length + ")" +
    (f.rule ? " [rule: " + f.rule + "]" : " [no parser rule matched]") +
    "</summary><p class='note'>" + f.neurons.join(", ") + "</p>" +
    "<button onclick='fillEditorFromFamily(" + fi +
    ", \"flat\")'>use as channel (flat)</button>" +
    "<button onclick='fillEditorFromFamily(" + fi +
    ", \"bump\")'>use as channel (bump)</button></details>").join("");
}
function channelsSnapshot(){
  return CHANNELS.map(c => ({name: c.name, enabled: !!c.enabled,
    neurons: [...c.neurons], profile: c.profile,
    coordinate: c.coordinate || null,
    drive: c.drive === undefined ? 10 : c.drive,
    bump_centre: c.bump_centre === undefined ? 4.5 : c.bump_centre,
    bump_sigma: c.bump_sigma === undefined ? 1.5 : c.bump_sigma,
    two_patch: c.two_patch || "off"}));
}
function channelsDesc(c){
  const en = (c.channels || []).filter(ch => ch.enabled);
  return en.length + " enabled channel(s)" + (en.length ? ": " +
    en.map(ch => ch.name + " (drive " + ch.drive + ")").join(", ")
    : "");
}
function readConfig(){
  const radio = name =>
    document.querySelector("input[name="+name+"]:checked").value;
  return {
    gain: parseFloat($("gain").value),
    delta_b: parseFloat($("delta_b").value),
    tone_saturation: "hill",
    noise_sigma: parseFloat($("noise_sigma").value),
    noise_seed: parseInt($("noise_seed").value, 10),
    channels: channelsSnapshot(),
    pert_type: $("pert_type").value,
    pert_instance: $("pert_instance").value,
    pert_amp: parseFloat($("pert_amp").value),
    pert_dur: parseFloat($("pert_dur").value),
    duration_ms: parseFloat($("duration_ms").value),
    recurring: $("recurring").checked,
    off_interval_ms: parseFloat($("off_interval_ms").value),
    interval_ms: parseFloat($("pert_dur").value) +
      parseFloat($("off_interval_ms").value),
    save_traces_csv: $("save_traces_csv").checked,
    inhib_compound: $("inhib_compound").value,
    inhib_dose: parseFloat($("inhib_dose").value),
    inhib_ec50: parseFloat($("inhib_ec50").value),
    inhib_hill: parseFloat($("inhib_hill").value),
    inhib_onset_ms: parseFloat($("inhib_onset_ms").value),
    inhib_ramp_ms: parseFloat($("inhib_ramp_ms").value),
    inhib_emax_ach: parseFloat($("inhib_emax_ach").value),
    inhib_emax_glu: parseFloat($("inhib_emax_glu").value),
    inhib_emax_gaba: parseFloat($("inhib_emax_gaba").value),
    izhikevich: readIzh(),
    tau_m_ms: parseFloat($("tau_m_ms").value)
  };
}
function writeConfig(c){
  $("gain").value = c.gain; $("gain-r").value = c.gain;
  $("delta_b").value = c.delta_b; $("delta_b-r").value = c.delta_b;
  $("delta_b-note").textContent = "";
  let pType = c.pert_type, pInst = c.pert_instance;
  if (!pType && c.pert_mode){
    if (c.pert_mode === "pulse"){ pType = "FB5U"; pInst = "All"; }
    else if (c.pert_mode === "fb4y_single"){
      pType = "FB4Y"; pInst = c.pert_neuron; }
    else if (c.pert_mode === "fb4y_all"){ pType = "FB4Y"; pInst = "All"; }
    else { pType = "none"; pInst = "All"; }
  }
  if (pType && (pType === "none" || pertFamily(pType))){
    $("pert_type").value = pType;
    pertTypeChanged(false);
    if (pInst && [...$("pert_instance").options]
        .some(o => o.value === pInst))
      $("pert_instance").value = pInst;
    pertMechanism();
  }
  $("pert_amp").value = c.pert_amp; $("pert_dur").value = c.pert_dur;
  $("duration_ms").value = c.duration_ms || 3000;
  $("recurring").checked = !!c.recurring;
  $("off_interval_ms").value = (c.off_interval_ms !== undefined ?
    c.off_interval_ms :
    (c.interval_ms !== undefined ? c.interval_ms - (c.pert_dur || 10)
     : 1000));
  durationChanged(); recurringChanged();
  $("save_traces_csv").checked = !!c.save_traces_csv;
  writeIzh(c.izhikevich, c.tau_m_ms);  // legacy: RS + 250
  // inhibition (legacy configs: compound none)
  $("inhib_compound").value = c.inhib_compound || "none";
  $("inhib_dose").value = c.inhib_dose || 0;
  $("inhib_dose-r").value = c.inhib_dose || 0;
  $("inhib_ec50").value = (c.inhib_ec50 === undefined ? 0.5 : c.inhib_ec50);
  $("inhib_hill").value = c.inhib_hill || 2;
  $("inhib_onset_ms").value = c.inhib_onset_ms || 0;
  $("inhib_ramp_ms").value = (c.inhib_ramp_ms === undefined ?
    250 : c.inhib_ramp_ms);
  if (c.inhib_emax_ach !== undefined){
    $("inhib_emax_ach").value = c.inhib_emax_ach;
    $("inhib_emax_glu").value = c.inhib_emax_glu;
    $("inhib_emax_gaba").value = c.inhib_emax_gaba;
    $("inhib-note").textContent =
      COMPOUND_NOTES[$("inhib_compound").value] || "";
    inhibPreview();
  } else compoundChanged();
  // channels: snapshot replaces enabled/params; unknown channel
  // definitions from the snapshot join the list (viewable/re-runnable)
  if (Array.isArray(c.channels)){
    for (const snap of c.channels){
      let lib = channelByName(snap.name);
      if (!lib){
        lib = {name: snap.name, neurons: snap.neurons,
          profile: snap.profile, coordinate: snap.coordinate,
          generated_by: "saved run config", added: "", note: "",
          missing: [], disabled: false};
        CHANNELS.push(lib);
      }
      Object.assign(lib, {enabled: !!snap.enabled,
        neurons: [...snap.neurons], profile: snap.profile,
        coordinate: snap.coordinate, drive: snap.drive,
        bump_centre: snap.bump_centre, bump_sigma: snap.bump_sigma,
        two_patch: snap.two_patch});
    }
    renderChannels();
  }
}

function setRunning(on){
  const btn = $("run-btn");
  btn.disabled = on;
  btn.textContent = on ? "Running..." : "RUN";
}
function updateRunSummary(){
  if (!RUN){ $("run-summary").textContent = "no run yet"; return; }
  const h = RUN.headline;
  $("run-summary").textContent =
    (h.pci === null ? "PCI n/a (recurring)" :
     "PCI " + h.pci.toFixed(3)) +
    " · " + h.active_neurons + " active ≥1 Hz · " +
    ((h.duration_ms || 3000) / 1000) + " s";
}
async function doRun(){
  const save = $("save-config").checked;
  setRunning(true); $("run-err").textContent = "";
  $("run-status").textContent = "running…";
  try {
    const resp = await fetch("/api/run", {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({config: readConfig(), save: save})});
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || resp.status);
    RUN = data;
    if (save){
      viewing = 0;
      history.unshift(data); renderHistory();
    } else {
      viewing = -1; renderHistory();
    }
    setViewingBanner(save ?
      "Current run — saved as " + runTitle(data) :
      "Current run (not saved) · PCI " +
      (data.headline.pci === null ? "n/a (recurring)" :
       data.headline.pci.toFixed(3)));
    renderResults(); renderGrids();
    if (SWEEP) renderSweep(SWEEP);
    $("run-status").textContent = "done in " + data.headline.runtime_s +
      " s; " + (save ?
        "saved output/" + data.saved_to +
        (data.traces_csv ? " + " + data.traces_csv : "") :
        "not saved (Save Config unchecked)");
  } catch (e) {
    $("run-err").textContent = "Run failed: " + e.message +
      (e.stack ? " | " + e.stack.split("\n").slice(0,3).join(" | ") : "");
    $("run-status").textContent = "";
  } finally { setRunning(false); }
}

let viewing = -1;
function izhDesc(c){
  const devs = [];
  const labels = {acetylcholine:"ACh", glutamate:"Glu", gaba:"GABA",
    dopamine:"DA", serotonin:"SER"};
  for (const cls of IZH_CLASSES){
    const row = (c.izhikevich && c.izhikevich[cls]) || IZH_PRESETS.RS;
    if (["a","b","c","d"].some(k => row[k] !== IZH_PRESETS.RS[k])){
      const name = Object.keys(IZH_PRESETS).find(n =>
        ["a","b","c","d"].every(k => IZH_PRESETS[n][k] === row[k]));
      devs.push(labels[cls] + "=" + (name ||
        "a"+row.a+",b"+row.b+",c"+row.c+",d"+row.d));
    }
  }
  if (c.tau_m_ms !== undefined && c.tau_m_ms !== 250)
    devs.push("tau_m=" + c.tau_m_ms + "ms");
  return devs.length ? " Izh[" + devs.join(", ") + "]" : "";
}
const openHist = new Set();
function escHtml(v){
  return String(v === null || v === undefined ? "—" : v)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;")
    .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
function runIdDate(h){
  const fn = (h && h.saved_to) || "";
  const m = fn.match(/^(run-(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})(?:-\d+)?)\.json$/);
  if (m) return {id: m[1],
    when: m[2] + "-" + m[3] + "-" + m[4] + " " + m[5] + ":" + m[6]};
  return {id: fn ? fn.replace(/\.json$/, "") : "session run",
          when: "date/time not in filename"};
}
function runTitle(h){
  const r = runIdDate(h);
  if (h.type === "sweep")
    return r.id + " · " + r.when + " · gain/drive sweep";
  const pci = h.headline && h.headline.pci;
  return r.id + " · " + r.when + " · PCI " +
    (pci === null || pci === undefined ? "n/a (recurring)" :
     pci.toFixed(3));
}
function setViewingBanner(text){
  const el = $("viewing-banner");
  if (el) el.textContent = text;
}
function fmtVal(v){
  if (v === null || v === undefined || v === "") return "—";
  if (typeof v === "number")
    return Number.isInteger(v) ? String(v) :
      String(Math.round(v * 10000) / 10000);
  if (Array.isArray(v)) return v.join(", ");
  return String(v);
}
function kvRow(label, value){
  return "<div class='kv-row'><span class='kv-label'>" +
    escHtml(label) + ":</span><span class='kv-value'>" +
    escHtml(fmtVal(value)) + "</span></div>";
}
function pertParts(c){
  if (c.pert_type)
    return [c.pert_type, c.pert_instance || "All"];
  if (c.pert_mode === "pulse") return ["FB5U", "All"];
  if (c.pert_mode === "fb4y_single") return ["FB4Y", c.pert_neuron];
  if (c.pert_mode === "fb4y_all") return ["FB4Y", "All"];
  return ["none", "All"];
}
function configRows(c, isSweep){
  const pert = pertParts(c);
  const izh = izhDesc(c).trim().replace(/^Izh\[/, "")
    .replace(/\]$/, "");
  const rows = [
    ["Gain", isSweep ? "varies per cell (base " + fmtVal(c.gain) + ")" :
      c.gain],
    ["Channels", isSweep ?
      channelsDesc(c) + " (drive varies per cell; every enabled " +
      "channel set to the axis value)" : channelsDesc(c)],
    ...((c.channels || []).map(ch => ["Channel " + ch.name,
      (ch.enabled ? "enabled" : "disabled") + ", " + ch.profile +
      ", " + ch.neurons.length + " neurons, drive " + ch.drive +
      (ch.profile === "bump" ? ", centre " + ch.bump_centre +
       ", width " + ch.bump_sigma + ", two-patch " + ch.two_patch
       : "")])),
    ["Δb", fmtVal(c.delta_b)],
    ["Noise σ", c.noise_sigma],
    ["Seed", c.noise_seed],
    ["Duration", fmtVal((c.duration_ms || 3000) / 1000) + " s (" +
      fmtVal(c.duration_ms || 3000) + " ms)" +
      (isSweep ? "; sweep cells capped at 3000 ms" : "")],
    ["Perturbation type", pert[0]],
    ["Perturbation instance", pert[1]],
    ["Perturbation amplitude", c.pert_amp],
    ["Perturbation duration", fmtVal(c.pert_dur) + " ms"],
    ["Recurring", c.recurring ?
      "yes — on " + fmtVal(c.pert_dur) + " ms / off " +
      fmtVal(c.off_interval_ms !== undefined ? c.off_interval_ms :
        (c.interval_ms || 1010) - (c.pert_dur || 10)) + " ms" : "no"],
    ["Compound", c.inhib_compound || "none"],
    ["Dose", c.inhib_dose === undefined ? 0 : c.inhib_dose],
    ["EC50", c.inhib_ec50 === undefined ? 0.5 : c.inhib_ec50],
    ["Hill", c.inhib_hill === undefined ? 2 : c.inhib_hill],
    ["Onset", fmtVal(c.inhib_onset_ms || 0) + " ms"],
    ["Ramp", fmtVal(c.inhib_ramp_ms === undefined ? 250 :
      c.inhib_ramp_ms) + " ms"],
    ["Emax ACh/Glu/GABA",
      [c.inhib_emax_ach, c.inhib_emax_glu, c.inhib_emax_gaba]
        .map(fmtVal).join(" / ")],
    ["Izhikevich", izh || "factory RS, all classes"],
    ["Tau_m", fmtVal(c.tau_m_ms === undefined ? 250 : c.tau_m_ms) +
      " ms"],
  ];
  return rows.map(r => kvRow(r[0], r[1])).join("");
}
function headlineRows(h){
  const hd = h.headline || {};
  const rows = [
    ["PCI", hd.pci === null || hd.pci === undefined ?
      "n/a (recurring)" : hd.pci.toFixed(3)],
    ["Density p", hd.p === null || hd.p === undefined ? "—" :
      hd.p.toFixed(4)],
    ["Phrases c / c_max",
      hd.c === null || hd.c === undefined ? "—" :
      hd.c + " / " + fmtN(hd.c_max, 0)],
    ["Active ≥1 Hz", hd.active_neurons === undefined ? "—" :
      hd.active_neurons + " / " + (hd.n_neurons || 417)],
    ["Regime", hd.regime],
    ["Mean rate", hd.mean_rate === null || hd.mean_rate === undefined ? "—" :
      fmtN(hd.mean_rate,2) + " Hz (500 -> 2000 ms)" +
      (hd.whole_run_mean_rate === null || hd.whole_run_mean_rate === undefined ? "" :
       " / " + fmtN(hd.whole_run_mean_rate,2) + " Hz whole run")],
    ["Mean coherence", hd.mean_coherence === null ||
      hd.mean_coherence === undefined ? "—" :
      hd.mean_coherence.toFixed(3)],
  ];
  return rows.map(r => kvRow(r[0], r[1])).join("");
}
function sweepRows(h){
  const pcis = (h.cells || []).map(c => c.pci)
    .filter(v => v !== null && v !== undefined);
  const rows = [
    ["Gain values", (h.gains || []).join(", ")],
    ["Drive values", (h.drives || []).join(", ")],
    ["Cells", (h.cells || []).length],
    ["PCI range", pcis.length ?
      Math.min(...pcis).toFixed(3) + " -> " +
      Math.max(...pcis).toFixed(3) : "—"],
    ["Sweep duration", "3000 ms per cell (capped)"],
  ];
  return rows.map(r => kvRow(r[0], r[1])).join("");
}
function histEntry(h, i){
  const c = h.config || {};
  const fn = h.saved_to || "";
  const key = fn || ("session-" + i);
  const isSweep = h.type === "sweep";
  const actions = "<div class='hist-actions'>" +
    "<button onclick='viewHist(" + i + ")'>" +
    (isSweep ? "view sweep" : "view dashboard") + "</button>" +
    " <button onclick='reloadHist(" + i + ")'>load config</button>" +
    (fn ? " <button class='del' onclick='deleteHist(" + i +
          ")'>delete</button>" : "") + "</div>";
  const combine = isSweep ? "" :
    "<label onclick='event.stopPropagation()'>" +
    "<input type='checkbox' " +
    (combineSel.has(fn) ? "checked " : "") +
    "onclick='event.stopPropagation()' " +
    "onchange='toggleCombine(\"" + fn + "\", this.checked)'> " +
    "combine</label> ";
  return "<details class='hist-entry" +
    (i === viewing ? " viewing" : "") + "'" +
    (openHist.has(key) ? " open" : "") +
    " ontoggle='histToggled(\"" + key + "\", this.open)'>" +
    "<summary class='hist-title'>" + combine +
    escHtml(runTitle(h)) + "</summary>" + actions +
    "<div class='kv'>" +
    (isSweep ? sweepRows(h) : headlineRows(h)) +
    configRows(c, isSweep) +
    kvRow("File", fn || "not saved") +
    "</div></details>";
}
function histToggled(key, open){
  if (open) openHist.add(key); else openHist.delete(key);
}
function renderHistory(){
  $("history").innerHTML = history.map((h, i) => histEntry(h, i))
    .join("") || "<div>no runs yet</div>";
  $("combine-btn").disabled = combineSel.size < 1;
  $("combine-info").textContent = combineSel.size + " run(s) ticked" +
    (combineSel.size === 1 ? " (meaningful from 2)" : "");
}
function toggleCombine(fn, on){
  if (on) combineSel.add(fn); else combineSel.delete(fn);
  renderHistory();
}
async function deleteHist(i){
  const fn = history[i].saved_to;
  const deletedTitle = runTitle(history[i]);
  const wasViewing = viewing === i;
  if (!fn) return;
  if (!confirm("Delete " + fn + " (and its traces CSV if present)? " +
               "This cannot be undone.")) return;
  try {
    const resp = await fetch("/api/delete", {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({file: fn})});
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || resp.status);
    combineSel.delete(fn);
    openHist.delete(fn);
    history.splice(i, 1);
    if (viewing === i) viewing = -1;
    else if (viewing > i) viewing -= 1;
    renderHistory();
    if (wasViewing)
      setViewingBanner("Viewing deleted run: " + deletedTitle +
        " (file deleted; headline data still in memory)");
    $("run-status").textContent = "deleted " + fn;
  } catch (e) { $("run-err").textContent = "Delete failed: " + e.message; }
}
async function doCombine(){
  const files = [...combineSel];
  if (!files.length) return;
  $("combine-btn").disabled = true;
  $("combined-body").innerHTML = "<p class='note'>combining " +
    files.length + " run(s)… (old-format files re-run once to backfill)</p>";
  try {
    const resp = await fetch("/api/combine", {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({files: files})});
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || resp.status);
    COMBINED = data; pairSort = {key: "S_rank", dir: 1};
    renderCombined();
    $("combined-panel").scrollIntoView({behavior: "smooth"});
  } catch (e) {
    $("combined-body").innerHTML =
      "<p class='err'>Combine failed: " + e.message + "</p>";
  } finally { renderHistory(); }
}
function fmtN(v, nd){ return v === null || v === undefined ? "—" :
  v.toFixed(nd); }
function renderCombined(){
  const d = COMBINED;
  const sel = d.selection.map(r => "<li>" + r.file + " — γ " + r.gain +
    ", drive " + r.drive + ", Δb " + r.delta_b +
"" +
    ", pert " + r.pert +
    (r.inhib && r.inhib !== "none" ? ", inhib " + r.inhib : "") +
    ", " + ((r.duration_ms || 3000) / 1000) + "s" +
    (r.recurring ? " recurring period " + r.interval_ms + "ms" +
     (r.off_interval_ms !== undefined ?
      " (off " + r.off_interval_ms + "ms)" : "") : "") +
    (r.channel ? ", channel " + r.channel : "") +
    (r.backfilled ? " (backfilled by re-run)" : "") + "</li>").join("");
  const warn = d.warnings.map(w =>
    "<div class='warn'>⚠ " + w + "</div>").join("");
  const rho = d.spearman_S_mean_coh_rank;
  const auc = d.auc_top_bottom_S_quartile;
  let head = "<p class='note'><b>Exact selection (" +
    d.selection.length + " run(s)):</b></p><ul class='note'>" + sel +
    "</ul>" + warn +
    (d.input_sets_differ ? "<div class='warn'>⚠ steady-input sets " +
      "differ across selected runs; green marks the union.</div>" : "") +
    "<p><b>Scope:</b> " + d.scope + ".<br>" +
    "Measurable pairs: " + d.n_measurable + " of " + d.n_pairs +
    " (" + d.n_measurable_input + " input-touching). " +
    "Spearman(S, mean coherence rank) = " + fmtN(rho, 3) +
    " (negative = high S, better rank). " +
    "AUC top-vs-bottom S quartile = " + fmtN(auc, 3) +
    " (0.5 = chance). No shuffled-wiring control exists for this " +
    "aggregated statistic — description, not wiring evidence.</p>";
  const cols = [["pair","pair"],["S_post","S_post"],["S_rank","S rank"],
    ["rate_a","rate A (Hz)"],["rate_b","rate B (Hz)"],
    ["standout_fraction","standout"],["mean_coh_rank","mean coh rank"],
    ["mean_coherence","mean coherence"],["n_gated","n gated"]];
  const rows = [...d.rows].sort((x, y) => {
    const k = pairSort.key;
    const sx = x.n_gated === 0, sy = y.n_gated === 0;
    if ((k === "mean_coh_rank" || k === "standout_fraction") && sx !== sy)
      return sx ? 1 : -1;              // silent pinned bottom on rank sorts
    let vx = x[k], vy = y[k];
    if (vx === null) vx = pairSort.dir > 0 ? Infinity : -Infinity;
    if (vy === null) vy = pairSort.dir > 0 ? Infinity : -Infinity;
    if (typeof vx === "string") return pairSort.dir * vx.localeCompare(vy);
    return pairSort.dir * (vx - vy);
  });
  const table = "<div class='pairs-wrap'><table class='pairs'><tr>" +
    cols.map(c => "<th onclick='sortPairs(\"" + c[0] + "\")'>" + c[1] +
      (pairSort.key === c[0] ? (pairSort.dir > 0 ? " ▲" : " ▼") : "") +
      "</th>").join("") + "</tr>" + rows.map(r => {
      const silent = r.n_gated === 0;
      const both = r.input_a && r.input_b;
      const one = r.input_a || r.input_b;
      const bg = both ? "background:rgba(78,201,176,.28)"
               : one ? "background:rgba(78,201,176,.14)" : "";
      const tag = both ? " <span style='color:#4EC9B0'>[both steady input]</span>"
                : one ? " <span style='color:#4EC9B0'>[one steady input]</span>"
                : "";
      return "<tr style='" + bg + (silent ? ";opacity:.45" : "") +
        "'><td>" + r.pair + (silent ? " (silent)" : "") + tag + "</td>" +
        "<td>" + r.S_post.toFixed(3) + "</td><td>" + r.S_rank + "</td>" +
        "<td>" + r.rate_a.toFixed(1) + "</td><td>" +
        r.rate_b.toFixed(1) + "</td><td>" +
        fmtN(r.standout_fraction, 2) + "</td><td>" +
        fmtN(r.mean_coh_rank, 1) + "</td><td>" +
        fmtN(r.mean_coherence,3) + "</td><td>" + r.n_gated +
        "</td></tr>";
    }).join("") + "</table></div>";
  $("combined-body").innerHTML = head + table;
}
function sortPairs(k){
  if (pairSort.key === k) pairSort.dir *= -1;
  else pairSort = {key: k, dir: (k === "S_post" || k === "standout_fraction" ||
    k === "mean_coherence") ? -1 : 1};
  renderCombined();
}
function reloadHist(i){
  writeConfig(history[i].config);
  setViewingBanner("Loaded config from " + runTitle(history[i]) +
    (RUN ? " — headline still shows the previous run; press RUN"
         : " — no run yet; press RUN"));
  $("run-status").textContent = "loaded config from " +
    (history[i].saved_to || "session run");
}
function runPreset(){
  const v = $("preset").value;
  if (!v) return;
  const chan = drive => CHANNELS.map(c => ({
    name: c.name, enabled: c.name === "hDeltaH bump",
    neurons: [...c.neurons], profile: c.profile,
    coordinate: c.coordinate, drive: drive,
    bump_centre: 4.5, bump_sigma: 1.5, two_patch: "off"}));
  const base = {gain: 20, delta_b: 0, noise_sigma: 0,
    noise_seed: 1, channels: chan(10),
    pert_type: "FB5U", pert_instance: "All",
    pert_amp: 15, pert_dur: 10, duration_ms: 3000,
    recurring: false, off_interval_ms: 1000, interval_ms: 1010,
    save_traces_csv: false,
    inhib_compound: "none", inhib_dose: 0, inhib_ec50: 0.5,
    inhib_hill: 2, inhib_onset_ms: 0, inhib_ramp_ms: 250,
    inhib_emax_ach: 0.9, inhib_emax_glu: 0.2, inhib_emax_gaba: 0.2,
    tone_saturation: "hill"};
  const ep = {pert_type: "FB4Y", pert_amp: 10, pert_dur: 1000,
    delta_b: 0.12};
  const fb4y = suf => META.fb4y.find(n => n.endsWith(suf)) || META.fb4y[0];
  const P = {
    anchor: {...base, channels: chan(16)},
    drive2: {...base, channels: chan(2)},
    ep_L1: {...base, ...ep, pert_instance: fb4y("L_1")},
    ep_L2: {...base, ...ep, pert_instance: fb4y("L_2")},
    ep_R1: {...base, ...ep, pert_instance: fb4y("R_1")},
    ep_R2: {...base, ...ep, pert_instance: fb4y("R_2")},
    ep_all: {...base, ...ep, pert_instance: "All"},
    ep_all0: {...base, ...ep, pert_instance: "All", delta_b: 0},
  };
  writeConfig(P[v]);
  doRun();
}
async function viewHist(i){
  const h = history[i];
  writeConfig(h.config);
  if (h.type === "sweep"){
    $("sweep-gains").value = h.gains.join(",");
    $("sweep-drives").value = h.drives.join(",");
    sweepCell = -1;
    viewing = i; renderHistory(); renderSweep(h);
    setViewingBanner("Viewing saved sweep: " + runTitle(h));
    $("run-status").textContent = "viewing sweep " +
      (h.saved_to || "");
    $("sweep-panel").scrollIntoView({behavior: "smooth"});
    return;
  }
  if (h.traces){           // full result already in memory (this session)
    RUN = h; viewing = i; renderHistory();
    setViewingBanner(h.saved_to ?
      "Viewing saved run: " + runTitle(h) :
      "Viewing session run (not saved) · PCI " +
      (h.headline.pci === null ? "n/a (recurring)" :
       h.headline.pci.toFixed(3)));
    renderResults(); renderGrids();
    $("run-status").textContent = "viewing " + (h.saved_to || "session run");
    window.scrollTo({top: 0, behavior: "smooth"});
    return;
  }
  // saved run from an earlier session: re-run exact config, no duplicate save
  $("run-status").textContent = "re-running " + h.saved_to + " …";
  setRunning(true);
  try {
    const resp = await fetch("/api/run", {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({config: h.config, save: false})});
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || resp.status);
    data.saved_to = h.saved_to;
    history[i] = data; RUN = data; viewing = i;
    renderHistory();
    setViewingBanner("Viewing saved run: " + runTitle(data));
    renderResults(); renderGrids();
    $("run-status").textContent = "viewing " + h.saved_to +
      (data.headline.pci === null ?
       " (recurring; PCI n/a)" :
       " (re-run reproduced PCI " +
       data.headline.pci.toFixed(3) + ")");
    window.scrollTo({top: 0, behavior: "smooth"});
  } catch (e) {
    $("run-err").textContent = "View failed: " + e.message;
  } finally { setRunning(false); }
}

function card(k, v, colour){
  return "<div class='card'><div class='v' style='color:" + colour + "'>" +
    v + "</div><div class='k'>" + k + "</div></div>";
}
function renderResults(){
  updateRunSummary();
  const h = RUN.headline;
  const pciNA = h.pci === null;
  $("cards").innerHTML =
    card("PCI (ACh readout)", pciNA ?
      "n/a — recurring perturbation, no single response window" :
      fmtN(h.pci,3), "#C586C0") +
    card("density p", pciNA ? "—" : fmtN(h.p,4), "#CE9178") +
    card("phrases c / c_max", pciNA ? "—" :
      h.c + " / " + fmtN(h.c_max,0), "#DCDCAA") +
    card("mean rate Hz (500->2000 / whole run)",
      fmtN(h.mean_rate,2) + " / " +
      (h.whole_run_mean_rate === undefined ? "—" :
       h.whole_run_mean_rate.toFixed(2)), "#4EC9B0") +
    card("duration / pulses",
      ((h.duration_ms || 3000) / 1000) + " s / " +
      (h.n_pulses === undefined ? 1 : h.n_pulses), "#9CDCFE") +
    card("active ≥1 Hz", h.active_neurons + " / " + h.n_neurons, "#569CD6") +
    card("enabled input channels",
      (h.n_channels_enabled === undefined ?
        (RUN.config.channels || []).filter(ch => ch.enabled).length
        : h.n_channels_enabled) + " (" +
      ((h.channels_enabled || []).join(", ") || "none") + ")",
      "#4EC9B0") +
    card("regime (v8 def.)", h.regime, "#FFD700") +
    card("mean coherence", fmtN(h.mean_coherence,3), "#F44747") +
    (RUN.tone ?
      card("monoamine tone m mean / max (whole run; " +
        RUN.tone.scope + ", n=" + RUN.tone.n_targets +
        "; peak 1 s mean " +
        fmtN(RUN.tone.peak_window_mean,2) + ")",
        fmtN(RUN.tone.mean,2) + " / " +
        fmtN(RUN.tone.max,2), "#D7BA7D") +
      card("occupancy m/(1+m) mean / max [17]",
        (RUN.tone.occupancy_mean === undefined ? "—" :
         RUN.tone.occupancy_mean.toFixed(3) + " / " +
         RUN.tone.occupancy_max.toFixed(3)), "#D7BA7D") +
      card("b_eff range (class b -&gt; at max occupancy; " +
        "Δb " + RUN.config.delta_b + ")",
        fmtN(RUN.tone.b_eff_min,3) + " -> " +
        fmtN(RUN.tone.b_eff_at_max_tone,3),
        "#D7BA7D") :
      card("monoamine tone m", "— (run predates tone readout)",
        "#D7BA7D"));
  $("family-count").textContent =
    " — " + RUN.family_rates.length + " families (click to show/hide)";
  $("family-table").innerHTML = "<table><tr><th>family</th><th>n</th>" +
    "<th>mean rate (Hz)</th></tr>" + RUN.family_rates.map(f =>
      "<tr><td>" + f.family + "</td><td>" + f.n + "</td><td>" +
      fmtN(f.mean_rate,2) + "</td></tr>").join("") + "</table>";
  // default selection (Saul 2026-12-15, "let the neurons tell us
  // what to display"): driven + perturbed always, plus neurons
  // in the current display set relative to the user-set minimum
  // display rate (default 1 Hz, whole-run), capped at 48 total.
  selected = defaultSelection();
  syncCheckboxes(); drawAll(); drawStrip();
  updateMorphColours();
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
  if (RUN && RUN.headline.pci !== null){
    const v = RUN.headline.pci;
    ctx.fillStyle = "#C586C0";
    ctx.beginPath(); ctx.arc(X(Math.min(v, ymax)), 34, 6, 0, 7); ctx.fill();
    ctx.fillText("this run " + v.toFixed(3), X(Math.min(v, ymax)) - 30, 62);
  }
}

let selNote = "";
function drawAll(){ drawChart(); drawTone(); drawPopRate(); drawRaster();
  $("sel-info").textContent = selected.size + " neurons selected" +
    (selNote ? " — " + selNote : ""); }
function forcedIndices(){
  const out = new Set();
  if (!RUN) return out;
  for (const nm of RUN.perturbed.concat(RUN.driven)){
    const i = META.names.indexOf(nm);
    if (i >= 0) out.add(i);
  }
  return out;
}
function displayBar(){
  // user-set minimum display rate (Hz); display only, persists
  // in session, never saved in run config. Clamped at 0.
  const el = $("min-rate");
  let bar = el ? parseFloat(el.value) : 1.0;
  if (!isFinite(bar)) bar = 1.0;
  if (bar < 0){ bar = 0; if (el) el.value = "0"; }
  return bar;
}
function fmtBar(bar){
  return (Math.round(bar * 100) / 100).toString();
}
function rateList(){
  if (!RUN) return [];
  return RUN.rates_whole || RUN.rates || [];
}
function activeIndices(bar){
  // measurable activation at/above the display bar (whole-run);
  // fall back to baseline rates for legacy results lacking them
  if (bar === undefined) bar = displayBar();
  return rateList().map((r, i) => [r, i]).filter(([r]) => r >= bar)
    .sort((a, b) => b[0] - a[0]).map(([, i]) => i);
}
function cappedSelection(candidates, forced){
  const sel = new Set(forced);
  for (const i of candidates){
    if (sel.size >= 48 && !forced.has(i)) break;
    sel.add(i);
  }
  return sel;
}
function displaySetSelection(){
  // Current display set relative to the bar. Driven/perturbed
  // are always included, so sets overlap on those neurons.
  const bar = displayBar();
  const modeEl = $("display-set");
  const mode = modeEl ? modeEl.value : "above";
  const forced = forcedIndices();
  const rates = rateList();
  const btn = $("active-btn");
  if (btn) btn.textContent =
    "active neurons (\u2265" + fmtBar(bar) + " Hz)";
  if (mode === "below"){
    if (bar <= 0){
      selNote = "no neurons below 0 Hz; showing driven/perturbed " +
        "only (" + forced.size + ")";
      return new Set(forced);
    }
    const below = rates.map((r, i) => [r, i])
      .filter(([r]) => r > 0 && r < bar)
      .sort((a, b) => b[0] - a[0]).map(([, i]) => i);
    const sel = cappedSelection(below, forced);
    selNote = "below minimum: " + below.length +
      " neurons with 0 < rate < " + fmtBar(bar) +
      " Hz whole-run (+ driven/perturbed), showing " + sel.size +
      (sel.size < below.length + forced.size -
        below.filter(i => forced.has(i)).length
        ? " highest-rate (cap 48)" : "");
    return sel;
  }
  if (mode === "nil"){
    const nil = rates.map((r, i) => [r, i])
      .filter(([r]) => r === 0).map(([, i]) => i)
      .sort((a, b) => META.names[a].localeCompare(META.names[b]));
    const sel = cappedSelection(nil, forced);
    selNote = "nil: " + nil.length +
      " neurons at 0 Hz whole-run (+ driven/perturbed), showing " +
      sel.size + (nil.length > sel.size ? " (cap 48, by name)" : "");
    return sel;
  }
  const active = activeIndices(bar);
  const sel = cappedSelection(active, forced);
  selNote = (forced.size + active.filter(i => !forced.has(i)).length > 48)
    ? active.length + " neurons at/above " + fmtBar(bar) +
      " Hz, showing " + sel.size +
      " highest-rate (+ driven/perturbed); use all/active buttons " +
      "to see more"
    : "default: driven/perturbed + " + active.length +
      " neurons at/above " + fmtBar(bar) +
      " Hz whole-run, showing " + sel.size;
  return sel;
}
function defaultSelection(){
  return displaySetSelection();
}
function applyDisplaySet(){
  if (!RUN){ displayBar(); return; }
  selected = displaySetSelection();
  syncCheckboxes(); drawAll();
}
function selActive(){
  if (!RUN) return;
  const bar = displayBar();
  const modeEl = $("display-set");
  if (modeEl) modeEl.value = "above";
  const btn = $("active-btn");
  if (btn) btn.textContent =
    "active neurons (\u2265" + fmtBar(bar) + " Hz)";
  const active = activeIndices(bar);
  selected = forcedIndices();
  for (const i of active) selected.add(i);
  selNote = "active neurons: " + active.length +
    " at \u2265" + fmtBar(bar) +
    " Hz whole-run (+ driven/perturbed), showing " +
    selected.size + " (uncapped)";
  syncCheckboxes(); drawAll();
}
function drawChart(){
  const cv = $("chart"), ctx = cv.getContext("2d");
  const W = cv.clientWidth || 800, H = 340;
  cv.width = W; cv.height = H;
  ctx.fillStyle = "#1E1E1E"; ctx.fillRect(0, 0, W, H);
  if (!RUN) return;
  const x0 = 44, x1 = W - 8, y0 = 8, y1 = H - 26;
  const DUR = RUN.config.duration_ms || 3000;
  const X = t => x0 + (x1 - x0) * t / DUR;
  const Y = v => y1 - (y1 - y0) * (v + 95) / 140;   // -95 -> 45 mV
  // perturbation pulse bands
  ctx.fillStyle = "rgba(197,134,192,0.13)";
  for (const st of (RUN.pert_pulse_starts || [2000]))
    ctx.fillRect(X(st), y0,
      Math.max(1, X(st + RUN.config.pert_dur) - X(st)), y1 - y0);
  ctx.strokeStyle = "#3A3A3A"; ctx.fillStyle = "#9A9A9A";
  ctx.font = "11px sans-serif";
  const tickStep = DUR <= 3000 ? 500 : DUR <= 10000 ? 2000 :
    DUR <= 30000 ? 5000 : 10000;
  for (let t = 0; t <= DUR; t += tickStep){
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
function drawTone(){
  // monoamine tone m strip under the traces, same time axis:
  // target-mean line + max envelope, perturbation bands behind.
  const cv = $("tone-chart"); if (!cv) return;
  const ctx = cv.getContext("2d");
  const W = cv.clientWidth || 800, H = 110;
  cv.width = W; cv.height = H;
  ctx.fillStyle = "#1E1E1E"; ctx.fillRect(0, 0, W, H);
  ctx.font = "11px sans-serif"; ctx.fillStyle = "#9A9A9A";
  if (!RUN || !RUN.tone){
    ctx.fillText("monoamine tone m — no run yet", 44, 20); return;
  }
  const x0 = 44, x1 = W - 8, y0 = 18, y1 = H - 22;
  const DUR = RUN.config.duration_ms || 3000;
  const X = t => x0 + (x1 - x0) * t / DUR;
  const ymax = Math.max(1, Math.ceil(RUN.tone.max * 1.1 * 2) / 2);
  const Y = v => y1 - (y1 - y0) * v / ymax;
  ctx.fillStyle = "rgba(197,134,192,0.13)";
  for (const st of (RUN.pert_pulse_starts || [2000]))
    ctx.fillRect(X(st), y0,
      Math.max(1, X(st + RUN.config.pert_dur) - X(st)), y1 - y0);
  ctx.strokeStyle = "#3A3A3A"; ctx.fillStyle = "#9A9A9A";
  const ystep = ymax <= 2 ? 0.5 : ymax <= 5 ? 1 : 2;
  for (let v = 0; v <= ymax + 1e-9; v += ystep){
    ctx.fillText(v.toFixed(ystep < 1 ? 1 : 0), 14, Y(v) + 4);
    ctx.beginPath(); ctx.moveTo(x0, Y(v)); ctx.lineTo(x1, Y(v));
    ctx.stroke();
  }
  // calibration reference: monoamine tone m = 1 (steady 20 Hz input)
  if (ymax >= 1){
    ctx.strokeStyle = "rgba(215,186,125,0.45)";
    ctx.setLineDash([4, 4]); ctx.beginPath();
    ctx.moveTo(x0, Y(1)); ctx.lineTo(x1, Y(1)); ctx.stroke();
    ctx.setLineDash([]);
  }
  const meanS = RUN.tone.mean_series, maxS = RUN.tone.max_series;
  const dt = RUN.tone.dt_ms || RUN.trace_dt_ms;
  // max envelope fill between mean and max
  ctx.fillStyle = "rgba(215,186,125,0.25)"; ctx.beginPath();
  maxS.forEach((v, k) => {
    const px = X(k * dt), py = Y(v);
    if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  for (let k = meanS.length - 1; k >= 0; k--)
    ctx.lineTo(X(k * dt), Y(meanS[k]));
  ctx.closePath(); ctx.fill();
  const line = (series, colour) => {
    ctx.strokeStyle = colour; ctx.beginPath();
    series.forEach((v, k) => {
      const px = X(k * dt), py = Y(v);
      if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
  };
  line(maxS, "#D7BA7D"); line(meanS, "#FFD700");
  ctx.fillStyle = "#D7BA7D";
  ctx.fillText("monoamine tone m — mean (bright) / max envelope, " +
    RUN.tone.scope + " (n=" + RUN.tone.n_targets + "); dashed = m 1 " +
    "(steady 20 Hz input); purple bands = perturbation pulses",
    x0, 12);
  ctx.fillStyle = "#9A9A9A";
  const tickStep = DUR <= 3000 ? 500 : DUR <= 10000 ? 2000 :
    DUR <= 30000 ? 5000 : 10000;
  for (let t = 0; t <= DUR; t += tickStep)
    ctx.fillText(String(t), X(t) - 10, H - 6);
  ctx.fillText("ms", x1 - 18, H - 6);
}
// Population firing rate: spike times already transferred for the
// raster are binned client-side in 5 ms bins (no extra payload),
// then boxcar-smoothed over a trailing window. Recomputed on
// selection / min-rate / display-set / window changes, no re-run.
const POP_BIN_MS = 5;
// Fixed absolute colour scale for selected-set rate: same Hz ->
// same colour every run, so runs compare by colour. Viridis-like
// stops, clamped at 25 Hz.
const POP_COLOUR_MAX = 25;
const VIRIDIS = [[68,1,84],[72,35,116],[64,67,135],[49,104,142],
  [38,130,142],[31,158,137],[53,183,121],[109,205,89],
  [180,222,44],[253,231,37]];
function popColour(hz){
  const t = Math.min(1, Math.max(0, hz / POP_COLOUR_MAX));
  const x = t * (VIRIDIS.length - 1), i = Math.min(
    VIRIDIS.length - 2, Math.floor(x)), f = x - i;
  const c = VIRIDIS[i].map((v, k) =>
    Math.round(v + (VIRIDIS[i + 1][k] - v) * f));
  return "rgb(" + c.join(",") + ")";
}
const POP_WINDOWS = [25, 50, 100, 200, 500, 1000];
function popWindowMs(){
  const el = $("pop-window");
  const idx = el ? Math.min(POP_WINDOWS.length - 1,
    Math.max(0, parseInt(el.value, 10) || 0)) : 2;
  return POP_WINDOWS[idx];
}
function popBinCounts(spikes, indices, durMs){
  const nb = Math.max(1, Math.ceil(durMs / POP_BIN_MS));
  const counts = new Float64Array(nb);
  for (const i of indices)
    for (const t of (spikes[i] || [])){
      const b = Math.floor(t / POP_BIN_MS);
      if (b >= 0 && b < nb) counts[b] += 1;
    }
  return counts;
}
function popRunningRate(counts, nNeurons, windowMs){
  // trailing boxcar: rate at bin i = spikes in (end-window, end]
  // per neuron per second. Bins before the first full window are
  // NaN (not plotted): dividing by elapsed time there makes the
  // initial transient spike dominate the scale and peak readout.
  const wBins = Math.max(1, Math.round(windowMs / POP_BIN_MS));
  const prefix = new Float64Array(counts.length + 1);
  for (let i = 0; i < counts.length; i++)
    prefix[i + 1] = prefix[i] + counts[i];
  const out = new Float64Array(counts.length).fill(NaN);
  if (!nNeurons) return out;
  for (let i = wBins - 1; i < counts.length; i++)
    out[i] = (prefix[i + 1] - prefix[i + 1 - wBins]) /
      (nNeurons * windowMs / 1000);
  return out;
}
function popWindowMean(spikes, indices, t0, t1){
  if (!indices.length || t1 <= t0) return 0;
  let n = 0;
  for (const i of indices)
    for (const t of (spikes[i] || []))
      if (t >= t0 && t < t1) n += 1;
  return n / (indices.length * (t1 - t0) / 1000);
}
function impactAt(cfg, tMs, emaxKey){
  // impact(class, t) [16]: full-effect Hill impact approached
  // via the onset smoothstep ramp (onset <= 0 = full effect
  // whole run). Formula/ramp match the server exactly.
  let ach = 1;
  if (cfg.inhib_compound && cfg.inhib_compound !== "none"){
    const dose = cfg.inhib_dose || 0, ec50 = cfg.inhib_ec50;
    const n = cfg.inhib_hill || 2;
    const hill = dose <= 0 ? 0 : (ec50 <= 0 ? 1 :
      Math.pow(dose, n) / (Math.pow(ec50, n) + Math.pow(dose, n)));
    ach = Math.max(0.02, 1 - (cfg[emaxKey] || 0) * hill);
  }
  const onset = cfg.inhib_onset_ms || 0;
  const ramp = (cfg.inhib_ramp_ms === undefined ? 250
    : cfg.inhib_ramp_ms);
  let r;
  if (onset <= 0) r = 1;
  else if (tMs < onset) r = 0;
  else if (ramp <= 0 || tMs >= onset + ramp) r = 1;
  else { const x = (tMs - onset) / ramp; r = x * x * (3 - 2 * x); }
  return 1 - (1 - ach) * r;
}
function achImpactAt(cfg, tMs){
  // Applied-sedation time course: 1 = no sedation.
  return impactAt(cfg, tMs, "inhib_emax_ach");
}
function sigmaEffAt(cfg, tMs){
  // sigma_eff(t) = sigma * sqrt(sum_c frac_c*impact_c(t)^2)
  // [16], monoamine component spared. Client-computed.
  const fr = noiseClassFractions(cfg);
  const a = impactAt(cfg, tMs, "inhib_emax_ach");
  const g = impactAt(cfg, tMs, "inhib_emax_glu");
  const b = impactAt(cfg, tMs, "inhib_emax_gaba");
  return (cfg.noise_sigma || 0) * Math.sqrt(
    fr.acetylcholine * a * a + fr.glutamate * g * g +
    fr.gaba * b * b + fr.monoamine);
}
function togglePopChannel(el, name){
  if (el.checked) POP_CHANNEL_HIDDEN.delete(name);
  else POP_CHANNEL_HIDDEN.add(name);
  drawPopRate();
}
function drawPopRate(){
  const cv = $("poprate-chart"); if (!cv) return;
  const ctx = cv.getContext("2d");
  const W = cv.clientWidth || 800, H = 130;
  cv.width = W; cv.height = H;
  ctx.fillStyle = "#1E1E1E"; ctx.fillRect(0, 0, W, H);
  ctx.font = "11px sans-serif"; ctx.fillStyle = "#9A9A9A";
  const win = popWindowMs();
  const lbl = $("pop-window-label");
  if (lbl) lbl.textContent = win + " ms";
  if (!RUN || !RUN.spikes){
    ctx.fillText("population firing rate — no run yet", 44, 20);
    const legendEl = $("pop-channel-legend");
    if (legendEl){ legendEl.innerHTML = "";
      POP_CHANNEL_LEGEND_SIG = ""; }
    return;
  }
  const DUR = RUN.config.duration_ms || 3000;
  const selIdx = [...selected];
  const allIdx = RUN.spikes.map((_, i) => i);
  const selRate = popRunningRate(
    popBinCounts(RUN.spikes, selIdx, DUR), selIdx.length, win);
  const allRate = popRunningRate(
    popBinCounts(RUN.spikes, allIdx, DUR), allIdx.length, win);
  // per-enabled-channel overlay: mean Hz per neuron in channel,
  // same trailing window, from this run's config snapshot
  const nameIdx = {};
  META.names.forEach((nm, i) => { nameIdx[nm] = i; });
  const runChannels = ((RUN.config && RUN.config.channels) || [])
    .filter(c => c.enabled);
  const channelSeries = runChannels.map((c, ci) => {
    const idx = (c.neurons || []).map(nm => nameIdx[nm])
      .filter(i => i !== undefined);
    return {channel: c, colour: channelColour(ci), idx,
      rate: popRunningRate(popBinCounts(RUN.spikes, idx, DUR),
        idx.length, win),
      shown: !POP_CHANNEL_HIDDEN.has(c.name)};
  });
  const legendEl = $("pop-channel-legend");
  if (legendEl){
    const sig = channelSeries.map(cs => cs.channel.name + "|" +
      cs.idx.length + "|" + cs.channel.drive).join(";");
    if (sig !== POP_CHANNEL_LEGEND_SIG){
      POP_CHANNEL_LEGEND_SIG = sig;
      legendEl.innerHTML = channelSeries.length
        ? "<b>Input channels</b> (mean Hz/neuron in channel): " +
          channelSeries.map(cs =>
            "<label style='margin-right:10px'><input type='checkbox' " +
            (cs.shown ? "checked " : "") +
            "onchange='togglePopChannel(this, " +
            JSON.stringify(cs.channel.name) + ")'> " +
            "<span style='color:" + cs.colour + "'>■</span> " +
            escHtml(cs.channel.name) + " (" + cs.idx.length +
            " neurons, drive " + cs.channel.drive + ")</label>"
          ).join("")
        : "";
    }
  }
  let peak = 0, peakBin = 0;
  selRate.forEach((v, i) => { if (v > peak){ peak = v; peakBin = i; } });
  let ymax = Math.max(1, peak,
    ...Array.from(allRate).filter((v, i) => i % 10 === 0 && isFinite(v)));
  for (const cs of channelSeries)
    if (cs.shown)
      cs.rate.forEach(v => { if (isFinite(v) && v > ymax) ymax = v; });
  ymax = Math.ceil(ymax * 1.15 * 2) / 2;
  const sigMax = Math.max(1, RUN.config.noise_sigma || 0);
  const x0 = 44, x1 = W - 98, y0 = 18, y1 = H - 22;
  const X = t => x0 + (x1 - x0) * t / DUR;
  const Y = v => y1 - (y1 - y0) * v / ymax;
  const Y2 = v => y1 - (y1 - y0) * v / sigMax;  // sigma axis
  const Y3 = v => y1 - (y1 - y0) * v;           // impact 0 -> 1
  ctx.fillStyle = "rgba(197,134,192,0.13)";
  for (const st of (RUN.pert_pulse_starts || [2000]))
    ctx.fillRect(X(st), y0,
      Math.max(1, X(st + RUN.config.pert_dur) - X(st)), y1 - y0);
  ctx.strokeStyle = "#3A3A3A"; ctx.fillStyle = "#9A9A9A";
  const ystep = ymax <= 2 ? 0.5 : ymax <= 10 ? 2 : ymax <= 25 ? 5 : 10;
  for (let v = 0; v <= ymax + 1e-9; v += ystep){
    ctx.fillText(v.toFixed(ystep < 1 ? 1 : 0), 14, Y(v) + 4);
    ctx.beginPath(); ctx.moveTo(x0, Y(v)); ctx.lineTo(x1, Y(v));
    ctx.stroke();
  }
  const line = (series, colour, width) => {
    ctx.strokeStyle = colour; ctx.lineWidth = width;
    ctx.beginPath();
    let started = false;
    series.forEach((v, i) => {
      if (!isFinite(v)) return;
      const px = X((i + 1) * POP_BIN_MS), py = Y(v);
      if (!started){ ctx.moveTo(px, py); started = true; }
      else ctx.lineTo(px, py);
    });
    ctx.stroke(); ctx.lineWidth = 1;
  };
  line(allRate, "rgba(154,154,154,0.55)", 1);
  if ((RUN.config.noise_sigma || 0) > 0){
    // effective noise sigma(t): dashed magenta, right axis
    ctx.strokeStyle = "#FF5FA2"; ctx.lineWidth = 1.6;
    ctx.setLineDash([5, 4]); ctx.beginPath();
    const stepMs = Math.max(POP_BIN_MS, DUR / 600);
    for (let t = 0; t <= DUR; t += stepMs){
      const px = X(t), py = Y2(sigmaEffAt(RUN.config, t));
      if (t === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.lineTo(X(DUR), Y2(sigmaEffAt(RUN.config, DUR)));
    ctx.stroke(); ctx.setLineDash([]); ctx.lineWidth = 1;
    ctx.fillStyle = "#FF5FA2"; ctx.font = "10px sans-serif";
    for (const v of [0, sigMax / 2, sigMax])
      ctx.fillText(v.toFixed(sigMax <= 2 ? 2 : 1), x1 + 5, Y2(v) + 3);
    ctx.save();
    ctx.translate(x1 + 40, (y0 + y1) / 2); ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillText("effective noise sigma", 0, 0);
    ctx.restore(); ctx.textAlign = "left"; ctx.font = "11px sans-serif";
  }
  if (selIdx.length){
    // segment-wise stroke, colour = Hz on fixed 0 -> 25 scale
    ctx.lineWidth = 2.2; ctx.lineCap = "round";
    let prev = null;
    selRate.forEach((v, i) => {
      if (!isFinite(v)){ prev = null; return; }
      const px = X((i + 1) * POP_BIN_MS), py = Y(v);
      if (prev){
        ctx.strokeStyle = popColour((v + prev.v) / 2);
        ctx.beginPath(); ctx.moveTo(prev.x, prev.y);
        ctx.lineTo(px, py); ctx.stroke();
      }
      prev = {x: px, y: py, v: v};
    });
    ctx.lineWidth = 1;
  }
  { // ACh impact (sedation) overlay: dashed white, outer right
    // axis 0 -> 1; always drawn (flat at 1 = no sedation)
    ctx.strokeStyle = "rgba(255,255,255,0.9)"; ctx.lineWidth = 1.6;
    ctx.setLineDash([2, 3]); ctx.beginPath();
    const stepMs = Math.max(POP_BIN_MS, DUR / 600);
    for (let t = 0; t <= DUR; t += stepMs){
      const px = X(t), py = Y3(achImpactAt(RUN.config, t));
      if (t === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.lineTo(X(DUR), Y3(achImpactAt(RUN.config, DUR)));
    ctx.stroke(); ctx.setLineDash([]); ctx.lineWidth = 1;
    ctx.fillStyle = "rgba(255,255,255,0.9)";
    ctx.font = "10px sans-serif";
    for (const v of [0, 0.5, 1])
      ctx.fillText(v.toFixed(1), x1 + 50, Y3(v) + 3);
    ctx.save();
    ctx.translate(W - 7, (y0 + y1) / 2); ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillText("ACh impact (sedation)", 0, 0);
    ctx.restore(); ctx.textAlign = "left"; ctx.font = "11px sans-serif";
  }
  for (const cs of channelSeries)
    if (cs.shown) line(cs.rate, cs.colour, 2);
  // colour bar: fixed 0 -> 25 Hz, labelled every 5 Hz
  const cbx = x1 - 150, cby = 24, cbw = 140, cbh = 7;
  for (let i = 0; i < cbw; i++){
    ctx.fillStyle = popColour(POP_COLOUR_MAX * i / cbw);
    ctx.fillRect(cbx + i, cby, 1, cbh);
  }
  ctx.fillStyle = "#9A9A9A"; ctx.font = "9.5px sans-serif";
  for (let v = 0; v <= 25; v += 5)
    ctx.fillText(String(v), cbx + cbw * v / 25 - 3, cby + cbh + 10);
  ctx.fillText("Hz (fixed scale)", cbx, cby - 3);
  ctx.font = "11px sans-serif";
  const modeEl = $("display-set");
  const mode = modeEl ? modeEl.value : "above";
  ctx.fillStyle = "#4EC9B0";
  ctx.fillText("selected " + selIdx.length + " neurons (" +
    (mode === "above" ? "at/above " + fmtBar(displayBar()) + " Hz" :
     mode === "below" ? "below " + fmtBar(displayBar()) + " Hz" :
     "nil") + ", coloured by Hz) vs all " + allIdx.length +
    " neurons (faint); " + win + " ms trailing window", x0, 12);
  ctx.fillStyle = "#9A9A9A";
  const tickStep = DUR <= 3000 ? 500 : DUR <= 10000 ? 2000 :
    DUR <= 30000 ? 5000 : 10000;
  for (let t = 0; t <= DUR; t += tickStep)
    ctx.fillText(String(t), X(t) - 10, H - 6);
  ctx.fillText("ms", x1 - 18, H - 6);
  const info = $("poprate-info");
  if (info){
    const base = popWindowMean(RUN.spikes, selIdx, 500, 2000);
    const resp = popWindowMean(RUN.spikes, selIdx, 2000, 3000);
    info.textContent = selIdx.length
      ? "Selected-set rate: peak " + peak.toFixed(2) +
        " Hz/neuron at " + ((peakBin + 1) * POP_BIN_MS) +
        " ms (" + win + " ms window); mean baseline 500 -> 2000 ms " +
        base.toFixed(2) + " Hz/neuron, response 2000 -> 3000 ms " +
        resp.toFixed(2) + " Hz/neuron" +
        (RUN.config.recurring
          ? " (recurring perturbation: windows shown for reference)"
          : "") +
        ((RUN.config.noise_sigma || 0) > 0
          ? "; dashed magenta = effective noise σ(t), " +
            "class-component mixture [16], right axis " +
            "(full effect σ_eff = " +
            sigmaEffAt(RUN.config, DUR).toFixed(3) + ")"
          : "") +
        "; dashed white = ACh impact (sedation; 1 = no " +
        "sedation, full effect " +
        achImpactAt(RUN.config, DUR).toFixed(2) +
        ") [16], outer right axis."
      : "No neurons selected — faint line is all " +
        allIdx.length + " neurons; dashed white = ACh impact " +
        "(sedation; 1 = no sedation, full effect " +
        achImpactAt(RUN.config, DUR).toFixed(2) +
        ") [16], outer right axis.";
  }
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
  const DUR = RUN.config.duration_ms || 3000;
  const X = t => x0 + (x1 - x0) * t / DUR;
  ctx.fillStyle = "rgba(197,134,192,0.13)";
  for (const st of (RUN.pert_pulse_starts || [2000]))
    ctx.fillRect(X(st), 0,
      Math.max(1, X(st + RUN.config.pert_dur) - X(st)), H - 18);
  ctx.font = "10.5px sans-serif";
  rows.forEach((i, r) => {
    const y = 12 + r * 13;
    ctx.fillStyle = PALETTE[[...selected].indexOf(i) % PALETTE.length];
    ctx.fillText(META.names[i], 4, y + 3);
    for (const t of RUN.spikes[i])
      ctx.fillRect(X(t), y - 4, 1.6, 9);
  });
  ctx.fillStyle = "#9A9A9A";
  const tickStep = DUR <= 3000 ? 1000 : DUR <= 10000 ? 2000 :
    DUR <= 30000 ? 5000 : 10000;
  for (let t = 0; t <= DUR; t += tickStep)
    ctx.fillText(String(t), X(t) - 10, H - 4);
  $("raster-info").textContent = total + " of " + selected.size +
    " selected neurons spiked" + (total > 38 ?
    " (raster shows top 38 by spike count)" : "") +
    "; traces at " + RUN.trace_dt_ms + " ms resolution " +
    "(analysis at full 0.5 ms); purple bands = perturbation " +
    "pulses (" + (RUN.pert_pulse_starts || [2000]).length +
    " pulse(s), first at 2000 ms, width " + RUN.config.pert_dur +
    " ms" + (RUN.config.recurring ? ", off " +
    RUN.config.off_interval_ms + " ms (period " +
    RUN.config.interval_ms + " ms) until run end" : "") + ").";
}


// ---- 3D active neurons (hemibrain morphology, WebGL) ----
// Display only. Geometry is uploaded once; per run only the
// per-vertex colour buffer is rebuilt. Opaque lines + depth test
// + brightness falloff with depth, as in the approved sample:
// far lines go dark, they never show through near lines (no
// alpha fade). Hidden (silent, unchecked) vertices are discarded
// in the fragment shader so they cannot occlude what is behind.
const MORPH = {ready: false, gl: null, prog: null, colBuf: null,
  neuronIndex: null, nVerts: 0, ax: 0.6, ay: 0.8, zoom: 1.6,
  panX: 0, panY: 0, drag: null, typeColours: []};
const MORPH_HOME = {ax: 0.6, ay: 0.8, zoom: 1.6, panX: 0, panY: 0};
function morphTypeOf(name){
  // FB4Y(EB/NO1)_L_1 -> FB4Y; FB4F_a_L_1 -> FB4F_a;
  // PFR_a(PB11a)_L1_.. -> PFR_a; hDeltaH_07_C4_1 -> hDeltaH
  const parts = name.replace(/\([^)]*\)/g, "").split("_");
  if (parts.length > 1 && /^[a-z]$/.test(parts[1]))
    return parts[0] + "_" + parts[1];
  return parts[0];
}
function hslToRgb255(h, sat, light){
  const c = (1 - Math.abs(2 * light - 1)) * sat;
  const x = c * (1 - Math.abs((h / 60) % 2 - 1));
  const m = light - c / 2;
  let r = 0, g = 0, b = 0;
  if (h < 60){ r = c; g = x; } else if (h < 120){ r = x; g = c; }
  else if (h < 180){ g = c; b = x; } else if (h < 240){ g = x; b = c; }
  else if (h < 300){ r = x; b = c; } else { r = c; b = x; }
  return [Math.round((r + m) * 255), Math.round((g + m) * 255),
          Math.round((b + m) * 255)];
}
function buildMorphLegend(){
  if (!META) return;
  const counts = {};
  for (const nm of META.names){
    const t = morphTypeOf(nm);
    counts[t] = (counts[t] || 0) + 1;
  }
  const types = Object.keys(counts).sort();
  const hueOf = {};
  types.forEach((t, i) => {
    hueOf[t] = Math.floor((i * 137.508) % 360);  // as the sample
  });
  MORPH.typeColours = META.names.map(nm =>
    hslToRgb255(hueOf[morphTypeOf(nm)], 0.75, 0.65));
  $("morph-legend-count").textContent =
    " (" + types.length + " types, counts in brackets)";
  $("morph-legend").innerHTML = types.map(t =>
    "<span style='color:hsl(" + hueOf[t] + ",75%,65%)'>■ " + t +
    " (" + counts[t] + ")</span>").join("");
}
function viridisRGB255(hz){
  // same stops and fixed 0 -> 25 Hz scale as popColour()
  const t = Math.min(1, Math.max(0, hz / POP_COLOUR_MAX));
  const x = t * (VIRIDIS.length - 1), i = Math.min(
    VIRIDIS.length - 2, Math.floor(x)), f = x - i;
  return VIRIDIS[i].map((v, k) =>
    Math.round(v + (VIRIDIS[i + 1][k] - v) * f));
}
function morphNeuronColours(){
  // per-neuron [r, g, b, show] bytes, in META.names order
  const n = META.names.length;
  const mode = $("morph-mode").value;
  const out = new Array(n);
  if (mode === "type"){
    for (let i = 0; i < n; i++)
      out[i] = [...MORPH.typeColours[i], 255];
    return out;
  }
  const rates = RUN ? rateList() : null;
  const showSilent = $("morph-show-silent").checked;
  const mark = $("morph-mark").checked;
  const driven = new Set(), perturbed = new Set();
  if (RUN && mark){
    for (const nm of RUN.driven || []) driven.add(nm);
    for (const nm of RUN.perturbed || []) perturbed.add(nm);
  }
  for (let i = 0; i < n; i++){
    const nm = META.names[i];
    // magenta wins over white if a neuron is both; marked
    // neurons override rate colour and stay visible even when
    // silent neurons are hidden
    if (perturbed.has(nm)){ out[i] = [255, 0, 255, 255]; continue; }
    if (driven.has(nm)){ out[i] = [255, 255, 255, 255]; continue; }
    if (!rates){ out[i] = [74, 74, 74, 255]; continue; }
    const hz = rates[i] || 0;
    if (hz > 0) out[i] = [...viridisRGB255(hz), 255];
    else out[i] = [74, 74, 74, showSilent ? 255 : 0];
  }
  return out;
}
function updateMorphColours(){
  if (!MORPH.ready) return;
  const perNeuron = morphNeuronColours();
  const colours = new Uint8Array(MORPH.nVerts * 4);
  const idx = MORPH.neuronIndex;
  for (let v = 0; v < MORPH.nVerts; v++){
    const c = perNeuron[idx[v]], o = v * 4;
    colours[o] = c[0]; colours[o + 1] = c[1];
    colours[o + 2] = c[2]; colours[o + 3] = c[3];
  }
  const gl = MORPH.gl;
  gl.bindBuffer(gl.ARRAY_BUFFER, MORPH.colBuf);
  gl.bufferData(gl.ARRAY_BUFFER, colours, gl.DYNAMIC_DRAW);
  drawMorph();
}
function drawMorph(){
  if (!MORPH.ready) return;
  const cv = $("morph-canvas"), gl = MORPH.gl;
  const cssW = cv.clientWidth || 800, cssH = 520;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const W = Math.round(cssW * dpr), H = Math.round(cssH * dpr);
  if (cv.width !== W || cv.height !== H){ cv.width = W; cv.height = H; }
  gl.viewport(0, 0, W, H);
  const ca = Math.cos(MORPH.ax), sa = Math.sin(MORPH.ax);
  const cb = Math.cos(MORPH.ay), sb = Math.sin(MORPH.ay);
  const R = new Float32Array([cb, 0, -sb,
    sa * sb, ca, sa * cb, ca * sb, -sa, ca * cb]);
  gl.uniformMatrix3fv(gl.getUniformLocation(MORPH.prog, "R"),
    false, R);
  gl.uniform1f(gl.getUniformLocation(MORPH.prog, "zoom"),
    MORPH.zoom);
  gl.uniform2f(gl.getUniformLocation(MORPH.prog, "div"),
    cssW / 2, cssH / 2);
  gl.uniform2f(gl.getUniformLocation(MORPH.prog, "pan"),
    MORPH.panX, MORPH.panY);
  const amb = $("morph-ambient");
  gl.uniform1f(gl.getUniformLocation(MORPH.prog, "ambient"),
    amb ? amb.value / 100 : 0.35);
  gl.clearColor(0.118, 0.118, 0.118, 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.drawArrays(gl.LINES, 0, MORPH.nVerts);
}
function resetMorphView(){
  MORPH.ax = MORPH_HOME.ax; MORPH.ay = MORPH_HOME.ay;
  MORPH.zoom = MORPH_HOME.zoom;
  MORPH.panX = MORPH_HOME.panX; MORPH.panY = MORPH_HOME.panY;
  drawMorph();
}
function morphModeChanged(){
  const isType = $("morph-mode").value === "type";
  $("morph-show-silent").disabled = isType;
  $("morph-mark").disabled = isType;
  updateMorphColours();
}
function b64ToBuffer(b64){
  const bin = atob(b64);
  const buf = new ArrayBuffer(bin.length);
  const bytes = new Uint8Array(buf);
  for (let i = 0; i < bin.length; i++)
    bytes[i] = bin.charCodeAt(i);
  return buf;
}
const MORPH_PLAY = {playing: false, raf: null, startWall: 0,
  startSim: 0, simMs: 0};
// One standard spike curve for every neuron (Saul, 2026-12-19):
// alpha function g(u) = u * exp(1 - u), u = (t - spike) / tau,
// tau = 15 ms simulated time — smooth rise, peak 1 at t = spike
// + tau, exponential fade. Not the real voltage waveform: a
// display glow so spikes fade in/out instead of blinking at the
// 2 ms trace sampling. Precomputed per neuron at trace dt from
// RUN.spikes, cached per run.
const MORPH_GLOW_TAU_MS = 15;
let MORPH_GLOW_CACHE = {run: null, series: null};
function morphGlowSeries(){
  if (MORPH_GLOW_CACHE.run === RUN) return MORPH_GLOW_CACHE.series;
  const dt = RUN.trace_dt_ms;
  const nT = RUN.traces[0].length;
  const series = RUN.spikes.map(spikeTimes => {
    const g = new Float32Array(nT);
    for (const ts of spikeTimes){
      const k0 = Math.max(0, Math.floor(ts / dt));
      const k1 = Math.min(nT - 1,
        Math.ceil((ts + 6 * MORPH_GLOW_TAU_MS) / dt));
      for (let k = k0; k <= k1; k++){
        const u = (k * dt - ts) / MORPH_GLOW_TAU_MS;
        if (u >= 0) g[k] = Math.min(1, g[k] + u * Math.exp(1 - u));
      }
    }
    return g;
  });
  MORPH_GLOW_CACHE = {run: RUN, series};
  return series;
}
function morphVoltageColours(simMs){
  const rates = rateList();
  const glow = morphGlowSeries();
  const k = Math.min(RUN.traces[0].length - 1,
    Math.max(0, Math.floor(simMs / RUN.trace_dt_ms)));
  const out = new Array(META.names.length);
  // conserve the panel checkboxes during playback: Show silent
  // off hides inactive neurons entirely (they cannot cover the
  // active ones); Mark driven/perturbed overrides with white /
  // magenta exactly as in Activity mode
  const showSilent = $("morph-show-silent").checked;
  const mark = $("morph-mark").checked;
  const driven = new Set(), perturbed = new Set();
  if (mark){
    for (const nm of RUN.driven || []) driven.add(nm);
    for (const nm of RUN.perturbed || []) perturbed.add(nm);
  }
  for (let i = 0; i < META.names.length; i++){
    const nm = META.names[i];
    if (perturbed.has(nm)){ out[i] = [255, 0, 255, 255]; continue; }
    if (driven.has(nm)){ out[i] = [255, 255, 255, 255]; continue; }
    if ((rates[i] || 0) < 1){
      out[i] = [52, 52, 52, showSilent ? 255 : 0]; continue;
    }
    // resting active neuron: dim blue-violet; spike glow drives
    // it up the viridis scale to bright yellow at peak
    const t = 0.18 + 0.82 * glow[i][k];
    const x = t * (VIRIDIS.length - 1);
    const j = Math.min(VIRIDIS.length - 2, Math.floor(x));
    const f = x - j;
    out[i] = [...VIRIDIS[j].map((c, m) =>
      Math.round(c + (VIRIDIS[j + 1][m] - c) * f)), 255];
  }
  return out;
}
function morphPlayFrame(now){
  if (!MORPH_PLAY.playing) return;
  const speed = parseFloat($("morph-speed").value);
  const dur = RUN.config.duration_ms || 3000;
  MORPH_PLAY.simMs = MORPH_PLAY.startSim +
    (now - MORPH_PLAY.startWall) * speed;
  if (MORPH_PLAY.simMs >= dur){
    stopMorphPlay(true);
    return;
  }
  const perNeuron = morphVoltageColours(MORPH_PLAY.simMs);
  const colours = new Uint8Array(MORPH.nVerts * 4);
  const idx = MORPH.neuronIndex;
  for (let v = 0; v < MORPH.nVerts; v++){
    const c = perNeuron[idx[v]], o = v * 4;
    colours[o] = c[0]; colours[o + 1] = c[1];
    colours[o + 2] = c[2]; colours[o + 3] = c[3];
  }
  const gl = MORPH.gl;
  gl.bindBuffer(gl.ARRAY_BUFFER, MORPH.colBuf);
  gl.bufferData(gl.ARRAY_BUFFER, colours, gl.DYNAMIC_DRAW);
  $("morph-time").textContent =
    Math.round(MORPH_PLAY.simMs) + " / " + dur + " ms";
  drawMorph();
  MORPH_PLAY.raf = requestAnimationFrame(morphPlayFrame);
}
function stopMorphPlay(finished){
  MORPH_PLAY.playing = false;
  if (MORPH_PLAY.raf) cancelAnimationFrame(MORPH_PLAY.raf);
  MORPH_PLAY.raf = null;
  if (finished) MORPH_PLAY.simMs = 0;
  $("morph-play").textContent = "▶ Play voltage";
  if (finished) $("morph-time").textContent = "";
  updateMorphColours();
}
function toggleMorphPlay(){
  if (MORPH_PLAY.playing){ stopMorphPlay(false); return; }
  if (!MORPH.ready || !RUN || !RUN.traces){
    $("morph-time").textContent = "press RUN first";
    return;
  }
  MORPH_PLAY.playing = true;
  MORPH_PLAY.startWall = performance.now();
  MORPH_PLAY.startSim = MORPH_PLAY.simMs;
  $("morph-play").textContent = "⏸ Pause";
  MORPH_PLAY.raf = requestAnimationFrame(morphPlayFrame);
}

async function initMorph(){
  const det = $("morph-details");
  if (det){
    try {
      if (localStorage.getItem("morph-open") === "0")
        det.removeAttribute("open");
    } catch (e) {}
    det.addEventListener("toggle", () => {
      try { localStorage.setItem("morph-open",
        det.open ? "1" : "0"); } catch (e) {}
      if (det.open) drawMorph();
    });
  }
  buildMorphLegend();
  morphModeChanged();
  let data;
  try {
    const resp = await fetch("/api/morphology");
    data = await resp.json();
    if (!resp.ok) throw new Error(data.error || resp.status);
  } catch (e) {
    $("morph-info").textContent = "morphology unavailable";
    $("morph-status").innerHTML =
      "<span class='err'>Could not load morphology: " +
      e.message + "</span>";
    return;
  }
  if (!data.found){
    $("morph-info").textContent = "morphology file not loaded";
    $("morph-status").innerHTML =
      "<span class='err'>" + data.instruction + "</span>";
    return;
  }
  if (!data.names || data.names.length !== META.names.length ||
      data.names.some((nm, i) => nm !== META.names[i])){
    $("morph-info").textContent = "morphology order mismatch";
    $("morph-status").innerHTML = "<span class='err'>" +
      "Morphology neuron order does not match the loaded " +
      "dataset — 3D panel disabled rather than colouring the " +
      "wrong neurons.</span>";
    return;
  }
  const cv = $("morph-canvas");
  const gl = cv.getContext("webgl", {antialias: true});
  if (!gl){
    $("morph-info").textContent = "WebGL unavailable";
    $("morph-status").innerHTML = "<span class='err'>" +
      "This browser did not provide a WebGL context, so the " +
      "3D panel cannot draw. The rest of the dashboard is " +
      "unaffected.</span>";
    return;
  }
  const vs = "attribute vec3 p;attribute vec4 c;" +
    "uniform mat3 R;uniform float zoom;uniform vec2 div;uniform vec2 pan;" +
    "varying vec3 vc;varying float dep;varying float vshow;" +
    "void main(){vec3 q=R*p;dep=q.z;vc=c.rgb;vshow=c.a;" +
    "gl_Position=vec4((q.x*zoom+pan.x)/div.x,(-q.y*zoom+pan.y)/div.y," +
    "-q.z/400.0,1.0);}";
  const fs = "precision mediump float;varying vec3 vc;" +
    "varying float dep;varying float vshow;uniform float ambient;" +
    "void main(){if(vshow<0.5)discard;" +
    "float t=clamp((dep+140.0)/280.0,0.0,1.0);" +
    "float b=ambient+(1.0-ambient)*(0.08+1.05*t*t);" +
    "gl_FragColor=vec4(vc*b,1.0);}";
  function shader(type, src){
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src); gl.compileShader(sh);
    return sh;
  }
  const prog = gl.createProgram();
  gl.attachShader(prog, shader(gl.VERTEX_SHADER, vs));
  gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(prog); gl.useProgram(prog);
  const positions = new Float32Array(b64ToBuffer(data.positions_b64));
  MORPH.neuronIndex = new Uint16Array(
    b64ToBuffer(data.neuron_index_b64));
  MORPH.nVerts = MORPH.neuronIndex.length;
  const posBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
  gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);
  const lp = gl.getAttribLocation(prog, "p");
  gl.enableVertexAttribArray(lp);
  gl.vertexAttribPointer(lp, 3, gl.FLOAT, false, 0, 0);
  MORPH.colBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, MORPH.colBuf);
  const lc = gl.getAttribLocation(prog, "c");
  gl.enableVertexAttribArray(lc);
  gl.vertexAttribPointer(lc, 4, gl.UNSIGNED_BYTE, true, 0, 0);
  gl.disable(gl.BLEND);
  gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
  MORPH.gl = gl; MORPH.prog = prog; MORPH.ready = true;
  cv.addEventListener("pointerdown", e => {
    // left button rotates; middle/right button or Shift+left pans
    const pan = e.button === 1 || e.button === 2 || e.shiftKey;
    MORPH.drag = [e.clientX, e.clientY, pan];
    cv.setPointerCapture(e.pointerId);
    e.preventDefault();
  });
  cv.addEventListener("contextmenu", e => e.preventDefault());
  cv.addEventListener("pointermove", e => {
    if (!MORPH.drag) return;
    const dx = e.clientX - MORPH.drag[0];
    const dy = e.clientY - MORPH.drag[1];
    if (MORPH.drag[2]){
      MORPH.panX += dx; MORPH.panY -= dy;
    } else {
      MORPH.ay += dx * 0.01;
      MORPH.ax += dy * 0.01;
    }
    MORPH.drag = [e.clientX, e.clientY, MORPH.drag[2]];
    drawMorph();
  });
  const endDrag = () => { MORPH.drag = null; };
  cv.addEventListener("pointerup", endDrag);
  cv.addEventListener("pointercancel", endDrag);
  cv.addEventListener("wheel", e => {
    e.preventDefault();
    MORPH.zoom = Math.min(8, Math.max(0.3,
      MORPH.zoom * (e.deltaY < 0 ? 1.1 : 0.9)));
    drawMorph();
  }, {passive: false});
  $("morph-info").textContent = data.matched + "/" +
    data.n_neurons + " neurons · " +
    data.n_segments.toLocaleString() + " segments";
  let status = "Matched " + data.matched + "/" + data.n_neurons +
    " neurons (" + data.n_points.toLocaleString() +
    " skeleton points, median " + data.median_points +
    " per neuron) from " + data.path + ".";
  if (data.missing && data.missing.length)
    status += " Missing morphology (not drawn): " +
      data.missing.join(", ") + ".";
  if (data.extra && data.extra.length)
    status += " In the file but not in the dataset (ignored): " +
      data.extra.join(", ") + ".";
  $("morph-status").textContent = status;
  updateMorphColours();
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
  selected = add; selNote = ""; syncCheckboxes(); drawAll();
}
function selAll(){ selected = new Set(META.names.map((_, i) => i));
  selNote = ""; syncCheckboxes(); drawAll(); }
function selNone(){ selected = new Set(); selNote = "";
  syncCheckboxes(); drawAll(); }

async function init(){
  const resp = await fetch("/api/meta");
  const data = await resp.json();
  if (!resp.ok){
    $("meta-line").innerHTML = "<span class='err'>" + data.error + "</span>";
    $("run-btn").disabled = true; return;
  }
  META = data;
  document.querySelector("h1").textContent =
    "Phase 5 simulation setup — " + META.names.length + "-neuron network";
  $("meta-line").textContent = META.names.length + " neurons, " +
    META.n_edges + " directed edges, " + META.n_ach + " ACh readout; data: " +
    META.data_files.join(" + ") +
    (META.assumed.length ? "; assumed-glutamate: " +
      META.assumed.join(", ") : "");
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
      selNote = ""; drawAll();
    }));
  CHANNELS = META.channels || [];
  FAMILIES = META.families || [];
  renderChannels();
  renderBrowser();
  renderPertTypes("FB5U");
  compoundChanged();
  if (META.izh_defaults){
    writeIzh(META.izh_defaults.izhikevich, META.izh_defaults.tau_m_ms);
    $("izh-default-note").textContent =
      "Active defaults: your locked defaults from " +
      META.izh_defaults_path + " (loaded on page start).";
  } else {
    $("izh-default-note").textContent =
      "Active defaults: factory RS + tau_m 250 ms (no locked " +
      "defaults file at " + META.izh_defaults_path + ").";
  }
  durationChanged(); recurringChanged();
  drawStrip(); renderGrids();
  initMorph();  // async; never blocks the dashboard
  try {
    const hr = await fetch("/api/history");
    if (hr.ok){ history = await hr.json(); renderHistory(); }
  } catch (e) { /* history is a convenience, never block the dashboard */ }
}
window.addEventListener("resize", () => {
  drawAll(); drawStrip(); drawMorph(); });

// Draggable controls-column splitter: width is a UI preference only
// (localStorage), never part of a run config. Double-click resets.
const SIDE_W_KEY = "phase5-side-width", SIDE_W_DEFAULT = 362;
let sideResizeQueued = false;
function clampSideWidth(w){
  const cols = document.querySelector(".cols");
  let max = Math.floor(window.innerWidth * 0.6);
  if (cols) max = Math.min(max, cols.clientWidth - 320);
  return Math.round(Math.max(300, Math.min(Math.max(300, max), w)));
}
function setSideWidth(w, save){
  const clamped = clampSideWidth(w);
  document.documentElement.style.setProperty("--side-w", clamped + "px");
  if (save){
    try { localStorage.setItem(SIDE_W_KEY, String(clamped)); }
    catch (e) { /* preference only; dragging still works */ }
  }
  if (!sideResizeQueued){
    sideResizeQueued = true;
    requestAnimationFrame(() => {
      sideResizeQueued = false;
      window.dispatchEvent(new Event("resize"));
    });
  }
  return clamped;
}
(function initSplitter(){
  const splitter = $("splitter"), side = document.querySelector(".side");
  if (!splitter || !side) return;
  let saved = NaN;
  try { saved = parseFloat(localStorage.getItem(SIDE_W_KEY)); }
  catch (e) { /* preference only */ }
  if (isFinite(saved)) setSideWidth(saved, false);
  let drag = null;
  splitter.addEventListener("pointerdown", e => {
    drag = {x: e.clientX, w: side.getBoundingClientRect().width};
    splitter.setPointerCapture(e.pointerId);
    splitter.classList.add("dragging");
    document.body.classList.add("side-dragging");
    e.preventDefault();
  });
  splitter.addEventListener("pointermove", e => {
    if (drag) setSideWidth(drag.w + (e.clientX - drag.x), false);
  });
  const endDrag = e => {
    if (!drag) return;
    drag = null;
    splitter.classList.remove("dragging");
    document.body.classList.remove("side-dragging");
    setSideWidth(side.getBoundingClientRect().width, true);
  };
  splitter.addEventListener("pointerup", endDrag);
  splitter.addEventListener("pointercancel", endDrag);
  splitter.addEventListener("dblclick", () => {
    try { localStorage.removeItem(SIDE_W_KEY); } catch (e) {}
    setSideWidth(SIDE_W_DEFAULT, false);
  });
  splitter.addEventListener("keydown", e => {
    const step = e.shiftKey ? 50 : 10;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight"){
      setSideWidth(side.getBoundingClientRect().width +
        (e.key === "ArrowRight" ? step : -step), true);
      e.preventDefault();
    }
  });
})();
init();
</script></body></html>
"""


# ------------------------------------------------------------------ server
STATE = {"net": None, "error": None, "data_files": [],
         "channels": [], "channels_path": None}


def load_state():
    pg_path, pg_tried = find_data_file("parsed_graph.json",
                                       "PHASE5_PARSED_GRAPH")
    # Dataset-local transmitters.json wins (818 EPG-ExR, 2026-12-29);
    # transmitters_417.json is the legacy fallback for the 417 set.
    tx_path, tx_tried = find_data_file("transmitters.json",
                                       "PHASE5_TRANSMITTERS")
    if tx_path is None:
        tx_path, tx_tried2 = find_data_file("transmitters_417.json",
                                            "PHASE5_TRANSMITTERS")
        tx_tried += tx_tried2
    missing = []
    if pg_path is None:
        missing.append("Missing data file: parsed_graph.json\nLooked in:\n  "
                       + "\n  ".join(pg_tried))
    if tx_path is None:
        missing.append("Missing data file: transmitters.json (or transmitters_417.json)\nLooked in:\n  "
                       + "\n  ".join(tx_tried))
    if missing:
        STATE["error"] = ("\n\n".join(missing) +
                          "\n\nPoint --data-dir at the dataset folder, or put "
                          "both files beside phase5_setup_dashboard.py "
                          "(or in ./data/, or set the env vars) and restart.")
        return
    STATE["net"] = Network(pg_path, tx_path)
    STATE["channels_path"], STATE["channels"] = load_channels(
        STATE["net"])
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
                            if not isinstance(
                                    rec.get("config", {}).get(
                                        "channels"), list):
                                continue  # legacy format: ignored
                            rec["saved_to"] = fn
                            for big in ("pair_coherence", "pairs",
                                        "rates", "rates_whole",
                                        "tone"):
                                rec.pop(big, None)
                            recs.append(rec)
                        except Exception:
                            pass
            self._send(200, json.dumps(recs))
        elif self.path == "/api/morphology":
            if STATE["error"]:
                self._send(500, json.dumps({"error": STATE["error"]}))
                return
            # 200 with found=False + placement instruction when
            # the file is absent: the panel shows it verbatim,
            # never a silent blank
            self._send(200, json.dumps(
                morphology_payload(STATE["net"].names)))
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
                channels=STATE["channels"],
                channels_path=STATE["channels_path"],
                families=dataset_families(net.names),
                izh_defaults=load_izh_defaults()[0],
                izh_defaults_path=IZH_DEFAULTS_PATH,
                default_config=DEFAULT_CONFIG)))
        else:
            self._send(404, json.dumps({"error": "not found: " + self.path}))

    def do_POST(self):
        if self.path not in ("/api/run", "/api/combine", "/api/delete",
                             "/api/channels/add",
                             "/api/channels/delete",
                             "/api/dose_sweep", "/api/sweep",
                             "/api/izh_defaults"):
            self._send(404, json.dumps({"error": "not found: " + self.path}))
            return
        if STATE["error"]:
            self._send(500, json.dumps({"error": STATE["error"]}))
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = json.loads(self.rfile.read(length) or b"{}")
            if self.path in ("/api/channels/add",
                             "/api/channels/delete"):
                net = STATE["net"]
                name = raw.get("name") if isinstance(raw, dict) else None
                if not name or not isinstance(name, str):
                    self._send(400, json.dumps(
                        {"error": "channel name required"}))
                    return
                channels = [dict(ch) for ch in STATE["channels"]]
                if self.path == "/api/channels/delete":
                    if name not in [ch["name"] for ch in channels]:
                        self._send(404, json.dumps(
                            {"error": f"no such channel: {name}"}))
                        return
                    channels = [ch for ch in channels
                                if ch["name"] != name]
                else:
                    replace = bool(raw.get("replace"))
                    if name in [ch["name"] for ch in channels] \
                            and not replace:
                        self._send(409, json.dumps(
                            {"error": f"channel name already exists: "
                                      f"{name} — delete it first or "
                                      f"choose another name"}))
                        return
                    neurons = raw.get("neurons")
                    profile = raw.get("profile")
                    if not (isinstance(neurons, list) and neurons
                            and all(isinstance(x, str)
                                    for x in neurons)):
                        self._send(400, json.dumps(
                            {"error": "neurons must be a non-empty "
                                      "list of names"}))
                        return
                    if profile not in ("bump", "flat"):
                        self._send(400, json.dumps(
                            {"error": "profile must be bump or flat"}))
                        return
                    new_ch = dict(
                        name=name, neurons=neurons, profile=profile,
                        enabled=bool(raw.get("enabled", True)),
                        drive=float(raw.get("drive", 10.0)),
                        bump_centre=float(raw.get("bump_centre", 4.5)),
                        bump_sigma=float(raw.get("bump_sigma", 1.5)),
                        two_patch=raw.get("two_patch", "off"),
                        coordinate=valid_coordinate(
                            raw.get("coordinate"), neurons, profile)
                        or infer_coordinate(neurons, profile, name),
                        generated_by=raw.get("generated_by", "manual"),
                        added=time.strftime("%Y-%m-%d"),
                        note=raw.get("note", ""))
                    # no-overlap vs other enabled channels
                    if new_ch["enabled"]:
                        for other in channels:
                            if other["name"] == name:
                                continue
                            if not other.get("enabled"):
                                continue
                            clash = [nm for nm in neurons
                                     if nm in other.get("neurons", [])]
                            if clash:
                                self._send(409, json.dumps(
                                    {"error": f"neuron {clash[0]} is "
                                              f"already driven by "
                                              f"enabled channel "
                                              f"{other['name']!r} — a "
                                              f"neuron may belong to "
                                              f"only one enabled "
                                              f"channel"}))
                                return
                    channels = [ch for ch in channels
                                if ch["name"] != name] + [new_ch]
                clean = save_channels(STATE["channels_path"], channels)
                STATE["channels"] = annotate_channels(net, clean)
                self._send(200, json.dumps(
                    dict(channels=STATE["channels"],
                         channels_path=STATE["channels_path"])))
                return
            if self.path == "/api/izh_defaults":
                try:
                    table = validate_izhikevich(
                        raw.get("izhikevich") if isinstance(raw, dict)
                        else None)
                    tau = float(raw.get("tau_m_ms", TAU_M))
                    if not (50.0 <= tau <= 2000.0):
                        raise ValueError(
                            f"tau_m = {tau:g} ms out of range "
                            f"(50 -> 2000 ms)")
                except (ValueError, TypeError, AttributeError) as exc:
                    self._send(400, json.dumps({"error": str(exc)}))
                    return
                payload = dict(
                    izhikevich=table, tau_m_ms=tau,
                    saved=time.strftime("%Y-%m-%d %H:%M:%S"),
                    note="Saul's locked Izhikevich defaults; loaded "
                         "on dashboard page start. Delete this file "
                         "to return to factory RS defaults.")
                with open(IZH_DEFAULTS_PATH, "w") as f:
                    json.dump(payload, f, indent=1)
                self._send(200, json.dumps(
                    dict(saved=True, path=IZH_DEFAULTS_PATH,
                         izhikevich=table, tau_m_ms=tau)))
                return
            if self.path == "/api/delete":
                fn = raw.get("file") if isinstance(raw, dict) else None
                if not valid_run_filename(fn):
                    self._send(400, json.dumps(
                        {"error": "refused: not a run-*.json filename"}))
                    return
                path = os.path.join(OUTDIR, fn)
                if not os.path.isfile(path):
                    self._send(404, json.dumps(
                        {"error": "no such run file: " + fn}))
                    return
                os.remove(path)
                csv_sibling = path.replace(".json", "-traces.csv")
                if os.path.isfile(csv_sibling):
                    os.remove(csv_sibling)
                self._send(200, json.dumps({"deleted": fn}))
                return
            if self.path == "/api/combine":
                files = raw.get("files") if isinstance(raw, dict) else None
                if not files or not all(valid_run_filename(f)
                                        for f in files):
                    self._send(400, json.dumps(
                        {"error": "files must be run-*.json basenames"}))
                    return
                missing = [f for f in files
                           if not os.path.isfile(os.path.join(OUTDIR, f))]
                if not missing:
                    for f in files:
                        with open(os.path.join(OUTDIR, f)) as fh:
                            if json.load(fh).get("type") == "sweep":
                                self._send(400, json.dumps(
                                    {"error": f + " is a gain/drive "
                                     "sweep record, not a run — it "
                                     "cannot enter combined "
                                     "statistics"}))
                                return
                if missing:
                    self._send(404, json.dumps(
                        {"error": "no such run file(s): "
                                  + ", ".join(missing)}))
                    return
                self._send(200, json.dumps(
                    combine_runs(STATE["net"], files)))
                return
            if self.path == "/api/sweep":
                base = raw.get("config", {}) if isinstance(
                    raw, dict) else {}
                try:
                    result = execute_sweep(
                        STATE["net"], base,
                        raw.get("gains") if isinstance(raw, dict)
                        else None,
                        raw.get("drives") if isinstance(raw, dict)
                        else None,
                        save=bool(raw.get("save", True))
                        if isinstance(raw, dict) else True)
                except ValueError as exc:
                    self._send(400, json.dumps({"error": str(exc)}))
                    return
                self._send(200, json.dumps(result))
                return
            if self.path == "/api/dose_sweep":
                base = raw.get("config", raw) if isinstance(
                    raw, dict) else {}
                probe = sanitise_config(base)
                if probe.get("recurring"):
                    self._send(400, json.dumps(
                        {"error": "dose sweep plots PCI, which is "
                                  "not calculated for recurring "
                                  "perturbation (no single response "
                                  "window) — turn recurring off"}))
                    return
                if probe["inhib_compound"] == "none":
                    self._send(400, json.dumps(
                        {"error": "dose sweep needs a compound "
                                  "(not none)"}))
                    return
                points = []
                for i in range(11):
                    cfg = sanitise_config(
                        dict(base, inhib_dose=i / 10.0))
                    result = execute_run(STATE["net"], cfg, save=True)
                    points.append(dict(
                        dose=i / 10.0,
                        pci=result["headline"]["pci"],
                        p=result["headline"]["p"],
                        mean_rate=result["headline"]["mean_rate"],
                        impact=cfg["inhib_impact"],
                        saved_to=result["saved_to"]))
                self._send(200, json.dumps(dict(
                    compound=probe["inhib_compound"],
                    ec50=probe["inhib_ec50"], hill=probe["inhib_hill"],
                    onset_ms=probe["inhib_onset_ms"],
                    ramp_ms=probe["inhib_ramp_ms"],
                    emax=dict(ach=probe["inhib_emax_ach"],
                              glu=probe["inhib_emax_glu"],
                              gaba=probe["inhib_emax_gaba"]),
                    points=points)))
                return
            save = True
            if isinstance(raw, dict) and "config" in raw:
                save = bool(raw.get("save", True))
                raw = raw["config"]
            cfg = sanitise_config(raw)
            result = execute_run(STATE["net"], cfg, save=save)
            self._send(200, json.dumps(result))
        except ValueError as exc:
            self._send(400, json.dumps({"error": str(exc)}))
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
        print(f"input channels: {len(STATE['channels'])} from "
              f"{STATE['channels_path']}")
        for ch in STATE["channels"]:
            if ch["disabled"]:
                print(f"  DISABLED {ch['name']}: missing "
                      f"{', '.join(ch['missing']) or '(empty list)'}")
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
