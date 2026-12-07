#!/usr/bin/env python3
"""Combined graph exporter — fully CLI-driven.

Joins a Phase 01 parsed graph (neuron nodes + directed pairs with pre_z/post_z)
to ONE Phase 04 run (groups, motifs, families, pathway edges) and writes a
GraphML file in yEd's dialect:
  - neuron nodes nested inside group (tile) nodes,
  - group titles carry the associated families (distinct-neuron counts; the
    home family -- the family of the group's dominant mode -- in parentheses),
  - pathway edges group-to-group, thick, dashed, off-gradient (gold default).
The DEFAULT GraphML is the SLIM graph: group + neuron nodes, gold pathway
edges, and (with --resonators) the selected S edges only — no individual
pair edges. --full-graphml additionally writes the legacy full file, which
also carries every pair edge with pre_z / post_z / w as data, colored red
(pre-dominance) to blue (post-dominance). Self-loops are kept by default
in the full file; --no-self-loops suppresses them.

Reciprocal-pair scores (one internal table feeds every output, so the
GraphML, the data files and the images cannot drift apart):
  G        = sqrt(|w_ab| * |w_ba|) — Onnela intensity of the two-link dyad.
  E_post   = sqrt(post_z(a->b) * post_z(b->a));  S_post = G * E_post
  E_pre    = sqrt(pre_z(a->b)  * pre_z(b->a));   S_pre  = G * E_pre
  E_I      = geometric mean of the two input shares |w| / I_target, with
             I summed over the pairs present in this dataset (in-set,
             self-loops included) — the legacy score;  S_I = G * E_I.
--geometric-weights {post,pre} selects which E the drawn S edges and the
Pareto image use; without it the legacy I score is selected, so older
commands reproduce their previous output. Selection of drawn pairs:
legacy mode keeps the --resonator-min-score cut (default 0.05); post/pre
mode defaults to the top --resonator-top-n pairs (default 12), unless
--resonator-min-score is given explicitly.
Transmitter grading (brighter colour for ACh<->Glu pairs) resolves
in this order: an explicit option (at most one of
--transmitters-neuprint / --transmitters-json '{"NEURON": "x", ...}'
/ the legacy --transmitters CSV); else a transmitters.json file
beside this script (or in the working directory); else neuPrint,
when NEUPRINT_TOKEN is set — a failed automatic fetch only skips the
grading; else no grading. An EXPLICIT --transmitters-neuprint with a
missing or rejected token fails fast instead: exit 2, no output.

Outputs beyond the GraphML:
  - pair data: whenever the score table is built (--resonators, --pareto
    or --pair-data), a CSV and a JSON with one row per reciprocal pair
    (all score variants, ranks, Pareto membership) are written beside
    the GraphML: resonator-pairs.<hash>.<mode>.csv / .json. The same
    trigger also writes directed-pairs.<hash>.csv / .json: one row per
    DIRECTED pair (reciprocal legs, unidirectional pairs and self-loops),
    with each leg's share of its target's total incoming |w| and of its
    source's total outgoing |w| — a descriptive lookup table for the
    one-way structure the reciprocal scores cannot see; no score or
    threshold is applied. Override the paths with --directed-csv-out /
    --directed-json-out.
  - --graph: slim PNG of the GraphML content (no pair lines).
  - --pareto: Pareto-front PNG for the selected mode (G on the x-axis,
    E on the y-axis; front, top-N rings, Glu-ACh diamonds when graded).
  - --family-group: neurons x modes cross-matrix PNG for the selected
    run (families bracketed across the top, group bands at the right).
  - --preview: the legacy full PNG preview (all pair lines).

Run it from the repo root; every path resolves from the repo layout and can be
overridden individually:

    python combined_graph.py --dataset <dataset_name> --config-hash 87ef7c02 --preview
    python combined_graph.py --dataset <dataset_name> --runs-dir /tmp/sweep/rt050 --config-hash 87ef7c02
    python combined_graph.py --dataset <dataset_name> --motifs path/to/motifs.x.y.data.json --preview
    python combined_graph.py --dataset <dataset_name> --config-hash 87ef7c02 --geometric-weights post --resonators --graph --pareto --family-group

--dataset is REQUIRED: there is no built-in dataset name, so the tool works
for any user and any future dataset.
"""
import argparse, csv, glob, json, math, os, sys
from xml.sax.saxutils import escape

import numpy as np

TILE_BORDER = "#8A97A5"
NEURON_FILL = "#DFE7EF"


def fail(msg):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(2)


def resolve_inputs(a):
    """Return (parsed_path, z_matrix_path, motifs_path) honouring overrides."""
    proc_dir = a.processed_dir or os.path.join(a.root, "data", "processed", a.dataset)
    parsed = a.parsed or os.path.join(proc_dir, "parsed_graph.json")
    if a.z_matrix:
        zmat = a.z_matrix
    else:
        cands = sorted(glob.glob(os.path.join(proc_dir, "z_matrix.*.npz")))
        if len(cands) != 1:
            fail(f"expected exactly one z_matrix.*.npz in {proc_dir}, found {len(cands)}; use --z-matrix")
        zmat = cands[0]
    if a.motifs:
        motifs = a.motifs
    else:
        runs_dir = a.runs_dir or os.path.join(a.root, "outdir")
        cands = sorted(glob.glob(os.path.join(runs_dir, a.dataset, "motifs.*.data.json")))
        if a.config_hash:
            cands = [c for c in cands if a.config_hash in os.path.basename(c)]
        if len(cands) != 1:
            listing = "\n  ".join(cands) if cands else "(none)"
            fail(f"need exactly one motifs data.json in {os.path.join(runs_dir, a.dataset)}"
                 f"{' for hash ' + a.config_hash if a.config_hash else ''}, found {len(cands)}:\n  {listing}\n"
                 "use --config-hash or --motifs")
        motifs = cands[0]
    for label, path in (("parsed", parsed), ("z-matrix", zmat), ("motifs", motifs)):
        if not os.path.isfile(path):
            fail(f"{label} file not found: {path}")
    return parsed, zmat, motifs


def lerp(c1, c2, t):
    return tuple(round(x + (y - x) * t) for x, y in zip(c1, c2))


def w_color(w, wmin, wmax):
    red, mid, blue = (229, 72, 77), (150, 140, 170), (77, 163, 255)
    t = 0.0 if wmax == wmin else (w - wmin) / (wmax - wmin)
    rgb = lerp(red, mid, t * 2) if t < 0.5 else lerp(mid, blue, (t - 0.5) * 2)
    return "#%02X%02X%02X" % rgb


NT_ALIASES = {"acetylcholine": "ach", "ach": "ach", "glutamate": "glu", "glu": "glu",
              "dopamine": "da", "da": "da", "gaba": "gaba",
              "serotonin": "5-ht", "5-ht": "5-ht", "octopamine": "oa"}


def load_transmitters(path):
    """CSV with header neuron,transmitter -> {neuron: normalized NT code}."""
    table = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("neuron") or "").strip()
            raw = (row.get("transmitter") or "").strip().lower()
            if name and raw:
                table[name] = NT_ALIASES.get(raw, raw)
    return table


def _transmitters_from_obj(obj):
    """Parsed JSON (object or list of objects) -> {neuron: NT code}.
    Raises ValueError on a shape that is neither."""
    if isinstance(obj, dict):
        items = obj.items()
    elif isinstance(obj, list):
        items = ((r.get("neuron"), r.get("transmitter")) for r in obj
                 if isinstance(r, dict))
    else:
        raise ValueError('must be a JSON object {"NEURON": "transmitter"} '
                         'or a list of {"neuron": ..., "transmitter": ...} '
                         "objects")
    table = {}
    for name, raw in items:
        name = (name or "").strip()
        raw = (raw or "").strip().lower()
        if name and raw:
            table[name] = NT_ALIASES.get(raw, raw)
    return table


def load_transmitters_json(text):
    """JSON string -> {neuron: normalized NT code}. The table is small
    and stable, so it can live inline in the command line / a script
    rather than in a separate CSV file."""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        fail(f"--transmitters-json is not valid JSON: {e}")
    try:
        return _transmitters_from_obj(obj)
    except ValueError as e:
        fail(f"--transmitters-json {e}")


def load_transmitters_json_file(path):
    """JSON file (same shapes as --transmitters-json) -> NT table."""
    try:
        text = open(path, encoding="utf-8").read()
    except OSError as e:
        fail(f"cannot read transmitters file {path}: {e}")
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        fail(f"{path} is not valid JSON: {e}")
    try:
        return _transmitters_from_obj(obj)
    except ValueError as e:
        fail(f"{path} {e}")


NEUPRINT_URL = "https://neuprint.janelia.org"


def neuprint_query(cypher, token, dataset, limit=100000):
    """POST one custom Cypher query to neuPrint (stdlib only), mirroring
    the transport in ephaptic-coupling/scripts/neuprint_client.py.
    Returns a list of row dicts."""
    import urllib.request, urllib.error
    payload = {"cypher": cypher, "dataset": dataset, "version": "0.5.0",
               "args": [], "limit": int(limit)}
    req = urllib.request.Request(
        NEUPRINT_URL + "/api/custom/custom",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Accept": "application/json",
                 "Content-Type": "application/json",
                 "Authorization": f"Bearer {token}"},
        method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"neuPrint query failed: HTTP {e.code} — check "
                           "NEUPRINT_TOKEN and --neuprint-dataset")
    except urllib.error.URLError as e:
        raise RuntimeError(f"neuPrint query failed: {e.reason}")
    rows = body.get("data") if isinstance(body, dict) else body
    cols = body.get("columns") if isinstance(body, dict) else None
    if isinstance(rows, list) and rows and isinstance(rows[0], list) and cols:
        return [dict(zip(cols, r)) for r in rows]
    return rows or []


def neuron_type_candidates(name):
    """Instance name -> neuPrint type candidates, most specific first:
    'FB4B(NO2)' -> ['FB4B']; 'hDeltaH3' -> ['hDeltaH3', 'hDeltaH']."""
    base = name.split("(")[0].strip()
    cands = [base]
    stripped = base.rstrip("0123456789")
    if stripped and stripped != base:
        cands.append(stripped)
    return cands


def load_transmitters_neuprint(names, token, dataset):
    """Fetch predicted transmitters for the run's neurons from neuPrint.

    One Cypher query over every candidate type. Each type's call is
    neuPrint's own cell-type prediction (celltypePredictedNt) when the
    type carries one, else the majority predictedNt across its neurons.
    Returns {instance name: normalized NT code} and prints the resolved
    table as a JSON string, so the run log doubles as the copy-paste
    form for --transmitters-json."""
    from collections import Counter
    wanted = set()
    for n in names:
        wanted.update(neuron_type_candidates(n))
    type_list = ", ".join("'" + t.replace("'", "\\'") + "'" for t in sorted(wanted))
    cypher = ("MATCH (n:Neuron) WHERE n.type IN [" + type_list + "] "
              "RETURN n.type AS type, n.celltypePredictedNt AS cellNt, "
              "n.predictedNt AS nt")
    rows = neuprint_query(cypher, token, dataset)
    by_type = {}
    for r in rows:
        slot = by_type.setdefault(r.get("type"),
                                  {"cell": Counter(), "nt": Counter()})
        cell = (r.get("cellNt") or "").strip().lower()
        nt = (r.get("nt") or "").strip().lower()
        if cell:
            slot["cell"][cell] += 1
        if nt:
            slot["nt"][nt] += 1
    type_call = {}
    for t, slot in by_type.items():
        votes = slot["cell"] or slot["nt"]
        if votes:
            type_call[t] = votes.most_common(1)[0][0]
    table, raw, unresolved = {}, {}, []
    for n in names:
        hit = next((type_call[c] for c in neuron_type_candidates(n)
                    if c in type_call), None)
        if hit:
            raw[n] = hit
            table[n] = NT_ALIASES.get(hit, hit)
        else:
            unresolved.append(n)
    print(f"neuprint: resolved {len(raw)}/{len(names)} neurons from {dataset}; "
          f"unresolved: {', '.join(unresolved) if unresolved else 'none'}")
    print("transmitters-json: " + json.dumps(raw, sort_keys=True))
    return table


def resolve_transmitters(a, order):
    """The transmitter table used for grading, in priority order:

    1. an explicit option (--transmitters-neuprint / --transmitters-json
       / --transmitters) — at most one may be given;
    2. a transmitters.json file beside this script, else in the CWD;
    3. neuPrint, but only when NEUPRINT_TOKEN is set — and any failure
       there is a warning, never a failed run;
    4. no table: grading is skipped and every candidate stays the
       standard colour. (An EXPLICIT --transmitters-neuprint with a
       missing or rejected token fails fast instead: exit 2, no output.)
    """
    sources = [bool(a.transmitters_neuprint), bool(a.transmitters_json),
               bool(a.transmitters)]
    if sum(sources) > 1:
        fail("use only one transmitter source: --transmitters-neuprint, "
             "--transmitters-json or --transmitters")
    if a.transmitters_neuprint:
        token = os.environ.get("NEUPRINT_TOKEN", "").strip()
        if not token:
            fail("NEUPRINT_TOKEN environment variable is required for "
                 "neuPrint access")
        try:
            return load_transmitters_neuprint(order, token, a.neuprint_dataset)
        except RuntimeError as e:
            fail(str(e))
    if a.transmitters_json:
        return load_transmitters_json(a.transmitters_json)
    if a.transmitters:
        return load_transmitters(a.transmitters)
    for cand in (os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "transmitters.json"),
                 os.path.join(os.getcwd(), "transmitters.json")):
        if os.path.isfile(cand):
            print(f"transmitters: {cand}")
            return load_transmitters_json_file(cand)
    token = os.environ.get("NEUPRINT_TOKEN", "").strip()
    if token:
        try:
            print("transmitters: neuPrint (auto — NEUPRINT_TOKEN is set)")
            return load_transmitters_neuprint(order, token, a.neuprint_dataset)
        except RuntimeError as e:
            print(f"warning: neuPrint fetch failed ({e}); "
                  "ACh-Glu grading skipped")
            return {}
    print("transmitters: none found (no transmitters.json beside the "
          "script, no NEUPRINT_TOKEN); ACh-Glu grading skipped")
    return {}



SCORE_MODES = ("post", "pre", "I")
MODE_LABEL = {"post": "S_post", "pre": "S_pre", "I": "S_I"}


def _competition_ranks(rows, key):
    """Excel RANK-style ranks (ties share a rank, the next rank skips)."""
    vals = [r[key] for r in rows]
    for r in rows:
        r[key + "_rank"] = 1 + sum(1 for v in vals if v > r[key])


def build_pair_table(pairs, pair_ws, widx, neuron_group, nt):
    """One row per reciprocal pair, with every score variant.

    G is common to all variants. E_post / E_pre are the geometric means
    of the two post_z / pre_z legs (pair-local; no sums over other
    neurons). E_I is the legacy score: the geometric mean of the two
    input shares |w| / I_target, where I is summed over the directed
    pairs present in this dataset (in-set; self-loops included);
    n_incoming counts the pairs contributing to each I, and AS_I is
    Bascompte's pairwise asymmetry of the two shares. Pair orientation
    (a, b) is canonical: a precedes b in the z-matrix neuron order.
    """
    wmap, premap, postmap = {}, {}, {}
    for p, w in zip(pairs, pair_ws):
        key = (p["source"], p["target"])
        wmap[key] = float(w)
        premap[key] = float(p["pre_z"])
        postmap[key] = float(p["post_z"])
    in_abs, n_in = {}, {}
    for (s, t), w in wmap.items():
        in_abs[t] = in_abs.get(t, 0.0) + abs(w)
        n_in[t] = n_in.get(t, 0) + 1
    rows, seen = [], set()
    for (s, t) in wmap:
        if s == t or (t, s) in seen or (t, s) not in wmap:
            continue
        seen.add((s, t))
        a, b = (s, t) if widx[s] < widx[t] else (t, s)
        w_ab, w_ba = wmap[(a, b)], wmap[(b, a)]
        pre_ab, pre_ba = premap[(a, b)], premap[(b, a)]
        post_ab, post_ba = postmap[(a, b)], postmap[(b, a)]
        G = math.sqrt(abs(w_ab * w_ba))
        E_post = math.sqrt(post_ab * post_ba)
        E_pre = math.sqrt(pre_ab * pre_ba)
        share_b = abs(w_ab) / in_abs[b] if in_abs.get(b) else 0.0
        share_a = abs(w_ba) / in_abs[a] if in_abs.get(a) else 0.0
        E_I = math.sqrt(share_a * share_b)
        hi = max(share_a, share_b)
        AS_I = abs(share_a - share_b) / hi if hi > 0 else 0.0
        rows.append({
            "pair": f"{a} ↔ {b}", "a": a, "b": b,
            "group_a": neuron_group.get(a, ""), "group_b": neuron_group.get(b, ""),
            "same_group": neuron_group.get(a) == neuron_group.get(b),
            "w_ab": w_ab, "w_ba": w_ba,
            "abs_w_ab": abs(w_ab), "abs_w_ba": abs(w_ba),
            "pre_z_ab": pre_ab, "pre_z_ba": pre_ba,
            "post_z_ab": post_ab, "post_z_ba": post_ba,
            "I_a": in_abs.get(a, 0.0), "I_b": in_abs.get(b, 0.0),
            "n_incoming_a": n_in.get(a, 0), "n_incoming_b": n_in.get(b, 0),
            "share_a_from_b": share_a, "share_b_from_a": share_b,
            "G": G,
            "E_post": E_post, "S_post": G * E_post,
            "E_pre": E_pre, "S_pre": G * E_pre,
            "E_I": E_I, "S_I": G * E_I, "AS_I": AS_I,
            "nt_pattern": "ACh-Glu" if {nt.get(a), nt.get(b)} == {"ach", "glu"} else "",
            "selected": False,
        })
    for key in ("G", "E_post", "S_post", "E_pre", "S_pre", "E_I", "S_I"):
        _competition_ranks(rows, key)
    for mode in SCORE_MODES:
        ekey = "E_" + mode
        for r in rows:
            r["pareto_" + mode] = not any(
                o is not r and o["G"] >= r["G"] and o[ekey] >= r[ekey]
                and (o["G"] > r["G"] or o[ekey] > r[ekey]) for o in rows)
    return rows


def select_candidates(rows, mode, top_n, min_score):
    """Mark and return the rows drawn as S edges for the chosen mode,
    best first. A min_score cut wins over top_n when both are set."""
    skey = "S_" + mode
    ranked = sorted(rows, key=lambda r: (-r[skey], r["pair"]))
    if min_score is not None:
        chosen = [r for r in ranked if r[skey] >= min_score]
    elif top_n is not None:
        chosen = ranked[:top_n]
    else:
        chosen = ranked
    ids = {id(r) for r in chosen}
    for r in rows:
        r["selected"] = id(r) in ids
    return chosen


PAIR_CSV_FIELDS = [
    "pair", "a", "b", "group_a", "group_b", "same_group",
    "w_ab", "w_ba", "abs_w_ab", "abs_w_ba",
    "pre_z_ab", "pre_z_ba", "post_z_ab", "post_z_ba",
    "I_a", "I_b", "n_incoming_a", "n_incoming_b",
    "share_a_from_b", "share_b_from_a",
    "G", "G_rank",
    "E_post", "S_post", "E_post_rank", "S_post_rank",
    "E_pre", "S_pre", "E_pre_rank", "S_pre_rank",
    "E_I", "S_I", "E_I_rank", "S_I_rank", "AS_I",
    "nt_pattern", "pareto_post", "pareto_pre", "pareto_I", "selected",
]


def write_pair_data(rows, mode, csv_path, json_path, metadata):
    """Write the pair table as CSV (flat, spreadsheet-ready) and JSON
    (metadata + rows). Rows are sorted by the selected mode's S rank."""
    ordered = sorted(rows, key=lambda r: (r["S_" + mode + "_rank"], r["pair"]))
    with open(csv_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=PAIR_CSV_FIELDS)
        wr.writeheader()
        for r in ordered:
            wr.writerow({k: r.get(k) for k in PAIR_CSV_FIELDS})
    with open(json_path, "w") as fh:
        json.dump({"metadata": metadata, "pairs": ordered}, fh, indent=1)
    print(f"pair data: {len(ordered)} reciprocal pairs -> {csv_path}")
    print(f"pair data: {json_path}")


def build_directed_table(pairs, pair_ws, neuron_group, nt):
    """One row per DIRECTED pair — the lookup table behind the
    reciprocal scores. Every pair in the dataset appears exactly once,
    including unidirectional pairs and self-loops, which the score
    table filters out. share_of_target_input is the leg's |w| over its
    target's total incoming |w| (the one-directional Bascompte
    dependence — the same share whose geometric mean over a reciprocal
    pair is E_I); share_of_source_output is the leg's |w| over its
    source's total outgoing |w|. Both sums are in-set (over the pairs
    present in this dataset, self-loops included). No score and no
    threshold: the table is descriptive, sorted by |w| descending with
    (source, target) as the deterministic tiebreak."""
    wmap = {}
    for p, w in zip(pairs, pair_ws):
        wmap[(p["source"], p["target"])] = float(w)
    in_abs, out_abs = {}, {}
    for (s, t), w in wmap.items():
        in_abs[t] = in_abs.get(t, 0.0) + abs(w)
        out_abs[s] = out_abs.get(s, 0.0) + abs(w)
    rows = []
    for p, w in zip(pairs, pair_ws):
        s, t = p["source"], p["target"]
        w = float(w)
        if s == t:
            recip = "self"
        elif (t, s) in wmap:
            recip = "Y"
        else:
            recip = "N"
        rows.append({
            "source": s, "target": t,
            "group_source": neuron_group.get(s, ""),
            "group_target": neuron_group.get(t, ""),
            "same_group": neuron_group.get(s) == neuron_group.get(t),
            "pre_z": float(p["pre_z"]), "post_z": float(p["post_z"]),
            "w": w, "abs_w": abs(w),
            "share_of_target_input": abs(w) / in_abs[t] if in_abs.get(t) else 0.0,
            "share_of_source_output": abs(w) / out_abs[s] if out_abs.get(s) else 0.0,
            "reciprocal": recip,
            "nt_source": nt.get(s, ""), "nt_target": nt.get(t, ""),
        })
    rows.sort(key=lambda r: (-r["abs_w"], r["source"], r["target"]))
    return rows


DIRECTED_CSV_FIELDS = [
    "source", "target", "group_source", "group_target", "same_group",
    "pre_z", "post_z", "w", "abs_w",
    "share_of_target_input", "share_of_source_output",
    "reciprocal", "nt_source", "nt_target",
]


def write_directed_data(rows, csv_path, json_path, metadata):
    """Write the directed-pair table as CSV (flat, spreadsheet-ready)
    and JSON (metadata + rows), in build_directed_table's |w| order."""
    with open(csv_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=DIRECTED_CSV_FIELDS)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k) for k in DIRECTED_CSV_FIELDS})
    with open(json_path, "w") as fh:
        json.dump({"metadata": metadata, "pairs": rows}, fh, indent=1)
    print(f"directed data: {len(rows)} directed pairs -> {csv_path}")
    print(f"directed data: {json_path}")


def build_titles(data):
    """gid -> title. Distinct-neuron counts; home family in parentheses."""
    fam_of_mode, fam_label = {}, {}
    for fam in data["families"]:
        label = fam.get("label") or f"F{fam['family_id']:02d}"
        fam_label[fam["family_id"]] = label
        for m in fam["modes"]:
            fam_of_mode[int(m)] = label
    motif_members = {int(m["mode"]): {mem["neuron_id"] for mem in m["members"]}
                     for m in data["motifs"]}
    titles = {}
    for g in data["groups"]:
        gid = g["group_id"]
        if g.get("is_background"):
            titles[gid] = f"{gid} · background"
            continue
        members = set(g["members"])
        counts = {}
        for fam in data["families"]:
            label = fam_label[fam["family_id"]]
            fam_neurons = set()
            for m in fam["modes"]:
                fam_neurons |= motif_members.get(int(m), set())
            counts[label] = len(members & fam_neurons)
        home_mode = g.get("dominant_mode")
        home = fam_of_mode.get(int(home_mode)) if home_mode else None
        others = sorted(((l, c) for l, c in counts.items() if l != home and c > 0),
                        key=lambda kv: (-kv[1], kv[0]))
        title = f"{gid} · Mode {home_mode} · ({home})"
        if others:
            title += " · " + ", ".join(f"{l}×{c}" for l, c in others)
        titles[gid] = title
    return titles



def render_graph_image(path, data, groups, titles, boxes, npos, title, gold,
                       selected, mode, res_color="#2EE66B",
                       res_color_strong="#C6FF4D"):
    """Slim graph PNG: group tiles, neuron nodes, gold pathway edges and
    the selected S edges — the PNG twin of the slim GraphML."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    BG, INK, DIM = "#000000", "#e8ecf1", "#9aa7b4"
    YO = 100
    boxes = {k: (x, y + YO, w, h) for k, (x, y, w, h) in boxes.items()}
    npos = {k: (x, y + YO) for k, (x, y) in npos.items()}
    xs = [b[0] + b[2] for b in boxes.values()]
    ys = [b[1] + b[3] for b in boxes.values()]
    Wpx, Hpx = max(xs) + 40, max(ys) + 130
    fig, ax = plt.subplots(figsize=(Wpx / 95, Hpx / 95), dpi=110)
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    ax.set_position([0, 0, 1, 1]); ax.set_xlim(0, Wpx); ax.set_ylim(Hpx, 0); ax.axis("off")
    ax.text(Wpx / 2, 28, title, size=19, color="#4da3ff", weight="bold", ha="center")
    subtitle = "group pathway edges: thick dashed gold"
    if selected:
        subtitle += f" · selected pairs: dotted green ({MODE_LABEL[mode]} = G x E_{mode})"
    ax.text(Wpx / 2, 62, subtitle, size=12.5, color=DIM, ha="center")
    centers = {}
    for g in groups:
        gid = g["group_id"]
        x, y, bw, bh = boxes[gid]
        centers[gid] = (x + bw / 2, y + bh / 2)
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0,rounding_size=10",
                                    fc="#171b24", ec="#8a97a5", lw=1.3, zorder=3))
        tparts = titles[gid].split(" · ")
        if len(tparts) > 3:
            ax.text(x + bw / 2, y + 20, " · ".join(tparts[:3]), size=11.5, color=INK,
                    weight="bold", ha="center", zorder=6)
            ax.text(x + bw / 2, y + 38, " · ".join(tparts[3:]), size=10.5, color=INK,
                    weight="bold", ha="center", zorder=6)
        else:
            ax.text(x + bw / 2, y + 26, titles[gid], size=11.5, color=INK, weight="bold",
                    ha="center", zorder=6)
        for name in g["members"]:
            cx, cy = npos[name]
            ax.add_patch(FancyBboxPatch((cx - 59, cy - 15), 118, 30,
                                        boxstyle="round,pad=0,rounding_size=7",
                                        fc="#dfe7ef", ec="#5a6672", lw=0.8, zorder=4))
            nsize = 8.6 if len(name) <= 15 else (7.4 if len(name) <= 20 else 6.7)
            ax.text(cx, cy, name, size=nsize, color="#10131a", ha="center", va="center", zorder=6)
    for e in data["pathway"]["edges"]:
        (x1, y1), (x2, y2) = centers[e["source"]], centers[e["target"]]
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=19,
                                     color=gold, lw=3.2, linestyle=(0, (6, 3)), zorder=7,
                                     shrinkA=10, shrinkB=10, connectionstyle="arc3,rad=0.13"))
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my - 8, f'{float(e["weight"]):+.2f}', size=11, color=gold, weight="bold",
                ha="center", zorder=8)
    for r in selected:
        (x1, y1), (x2, y2) = npos[r["a"]], npos[r["b"]]
        strong = r["nt_pattern"] == "ACh-Glu"
        col = res_color_strong if strong else res_color
        ax.plot([x1, x2], [y1, y2], color=col, lw=2.4 if strong else 1.9,
                linestyle=(0, (1.6, 2.4)), zorder=8)
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 16, f'{MODE_LABEL[mode]} {r["S_" + mode]:.3f}',
                size=9, color=col, weight="bold", ha="center", zorder=9)
    ax.text(Wpx / 2, Hpx - 24, "Slim graph — same content as the default GraphML "
                               "(no individual pair edges; see the CSV/JSON pair data)",
            size=11.5, color=DIM, ha="center", style="italic")
    plt.savefig(path, facecolor=BG)
    print("graph image:", path)


def render_pareto(path, rows, mode, top_n):
    """Pareto-front PNG for one score mode: G on the x-axis, E_<mode> on
    the y-axis, all reciprocal pairs, the non-dominated front, the top-N
    by S_<mode> ringed, and Glu-ACh pairs as lime diamonds when graded.
    Fully data-driven: limits, counts and labels come from the rows."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ekey, skey = "E_" + mode, "S_" + mode
    ranked = sorted(rows, key=lambda r: (-r[skey], r["pair"]))
    top = ranked[:top_n]
    top_ids = {id(r) for r in top}
    front = sorted((r for r in rows if r["pareto_" + mode]), key=lambda r: r["G"])
    ei = [r for r in rows if r["nt_pattern"] == "ACh-Glu"]
    ei_top = [r for r in top if r["nt_pattern"] == "ACh-Glu"]

    BG = "#1E1E1E"; FG = "#D4D4D4"; BLUE = "#569CD6"; TEAL = "#4EC9B0"
    YELLOW = "#DCDCAA"; PURPLE = "#C586C0"; LIME = "#C6FF4D"; GREY = "#8A9199"
    plt.rcParams.update({"text.color": FG, "axes.edgecolor": "#555555",
                         "axes.labelcolor": FG, "xtick.color": FG,
                         "ytick.color": FG, "figure.facecolor": BG,
                         "axes.facecolor": BG, "font.size": 11})
    fig, ax = plt.subplots(figsize=(12.5, 8.2), dpi=200)
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)

    xmax = max(r["G"] for r in rows) * 1.12
    ymax = max(r[ekey] for r in rows) * 1.08
    cut = top[-1][skey] if top else 0.0
    gx = np.linspace(max(0.01, cut / ymax if ymax else 0.01), xmax, 300)
    for frac in (0.4, 0.8):
        ax.plot(gx, frac * cut / gx, color=PURPLE, lw=0.7, alpha=0.25)
    ax.plot(gx, cut / gx, color=PURPLE, lw=1.6, ls="--", alpha=0.95)
    ax.annotate(f"{skey} = {cut:.3f} — top-{top_n} boundary",
                xy=(xmax * 0.97, cut / (xmax * 0.97)), xytext=(xmax * 0.52, ymax * 0.28),
                color=PURPLE, fontsize=10.5, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=PURPLE, lw=0.9))

    ax.scatter([r["G"] for r in rows], [r[ekey] for r in rows], s=34,
               color=BLUE, alpha=0.45, edgecolors="none", zorder=2)
    if ei:
        ax.scatter([r["G"] for r in ei], [r[ekey] for r in ei], s=95, marker="D",
                   facecolors="none", edgecolors=LIME, linewidths=1.3, zorder=4)
    ax.plot([r["G"] for r in front], [r[ekey] for r in front], color=YELLOW,
            lw=2.0, alpha=0.9, zorder=3)
    ax.scatter([r["G"] for r in front], [r[ekey] for r in front], s=110,
               color=YELLOW, edgecolors="#1E1E1E", linewidths=0.8, zorder=5)
    ax.scatter([r["G"] for r in top], [r[ekey] for r in top], s=300,
               facecolors="none", edgecolors=PURPLE, linewidths=2.0, zorder=6)
    if ei_top:
        ax.scatter([r["G"] for r in ei_top], [r[ekey] for r in ei_top], s=760,
                   marker="D", facecolors="none", edgecolors=LIME,
                   linewidths=1.6, zorder=7)

    def short(name):
        return name[len("hDelta"):] if name.startswith("hDelta") else name

    labelled = {}
    for r in front + top:
        labelled[id(r)] = r
    offsets = [(8, 5), (8, -11), (-8, 6), (-8, -12), (10, 2), (-10, -3)]
    for i, r in enumerate(labelled.values()):
        dx, dy = offsets[i % len(offsets)]
        ax.annotate(f"{short(r['a'])}–{short(r['b'])}", xy=(r["G"], r[ekey]),
                    xytext=(dx, dy), textcoords="offset points",
                    fontsize=9.5, color=FG, zorder=8)

    edesc = {"post": "mutual receiver prominence:  sqrt( post_z(a→b) · post_z(b→a) )",
             "pre": "mutual sender prominence:  sqrt( pre_z(a→b) · pre_z(b→a) )",
             "I": "mutual input share:  sqrt( (|w_ab|/I_b) · (|w_ba|/I_a) )"}[mode]
    ax.set_xlabel("G — loop strength:  sqrt( |w_ab| · |w_ba| )   "
                  "(Onnela intensity of the dyad)", fontsize=11.5)
    ax.set_ylabel(f"E_{mode} — {edesc}", fontsize=11.5)
    ax.set_title(f"Pareto front ({MODE_LABEL[mode]}): loop strength vs mutual "
                 f"prominence — all {len(rows)} reciprocal pairs",
                 fontsize=14, fontweight="bold", color=FG, pad=12)
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax)
    ax.grid(True, color="#3A3A3A", lw=0.6, alpha=0.7)
    for spine in ax.spines.values():
        spine.set_color("#555555")
    n_on = sum(1 for r in top if r["pareto_" + mode])
    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE,
               markeredgecolor="none", markersize=7, alpha=0.6,
               label=f"all {len(rows)} reciprocal pairs"),
        Line2D([0], [0], color=YELLOW, marker="o", markerfacecolor=YELLOW,
               markersize=8, lw=2,
               label=f"Pareto front — {len(front)} non-dominated pairs"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="none",
               markeredgecolor=PURPLE, markersize=13, markeredgewidth=2,
               label=f"{skey} top {top_n}  ({n_on} of {top_n} on the front)"),
        Line2D([0], [0], color=PURPLE, lw=1.6, ls="--",
               label=f"iso-{skey} curves  (G · E_{mode} = const)"),
    ]
    if ei:
        legend.insert(3, Line2D([0], [0], marker="D", color="none",
                                markerfacecolor="none", markeredgecolor=LIME,
                                markersize=8, markeredgewidth=1.3,
                                label=f"Glu–ACh pair (E–I complement) — "
                                      f"{len(ei_top)} of top {top_n}"))
    ax.legend(handles=legend, loc="lower left", fontsize=10, frameon=True,
              facecolor="#252526", edgecolor="#555555", labelcolor=FG)
    fig.tight_layout()
    fig.savefig(path, facecolor=BG)
    print(f"pareto image: {path} (front {len(front)}, top {top_n}, "
          f"{n_on} of top on front)")


def render_family_group(path, data):
    """Neurons x modes cross-matrix for the selected run: lit cell +
    signed number = motif membership (signed participation), coral
    outline = home mode, columns ordered and bracketed by family,
    rows banded by group with labels at the right."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    CORAL, BLUE = "#FF7A59", "#4DA3FF"
    signed = {}
    for m in data["motifs"]:
        for mem in m["members"]:
            signed[(mem["neuron_id"], m["mode"])] = mem["signed_participation"]
    families = sorted(data["families"], key=lambda f: f["family_id"])
    col_modes, fam_spans = [], []
    for f in families:
        start = len(col_modes)
        col_modes.extend(f["modes"])
        label = f.get("label") or f"F{f['family_id']:02d}"
        fam_spans.append((label, start, len(col_modes) - 1, f["modes"]))
    col_of_mode = {mode: i for i, mode in enumerate(col_modes)}
    groups = sorted((g for g in data["groups"] if not g.get("is_background")),
                    key=lambda g: g["group_id"])
    row_names, row_home, group_bands = [], {}, []
    for g in groups:
        start = len(row_names)
        members = sorted(g["members"],
                         key=lambda n: -abs(signed.get((n, g.get("dominant_mode")), 0.0)))
        for n in members:
            row_names.append(n)
            row_home[n] = g.get("dominant_mode")
        group_bands.append((g["group_id"], g.get("dominant_mode"), start,
                            len(row_names) - 1, len(members)))
    n_rows, n_cols = len(row_names), len(col_modes)
    M = np.full((n_rows, n_cols), np.nan)
    for r, n in enumerate(row_names):
        for mode, c in col_of_mode.items():
            if (n, mode) in signed:
                M[r, c] = signed[(n, mode)]
    vmax = float(np.nanmax(np.abs(M))) if np.isfinite(M).any() else 1.0

    fig, ax = plt.subplots(figsize=(12.5, 14.5), facecolor="black")
    fig.subplots_adjust(left=0.175, right=0.715, top=0.90, bottom=0.055)
    ax.set_facecolor("black")
    ax.imshow(np.where(np.isnan(M), 0.0, np.abs(M)), cmap="viridis",
              vmin=0, vmax=vmax, aspect="auto")
    for r, n in enumerate(row_names):
        for c in range(n_cols):
            v = M[r, c]
            if not np.isnan(v):
                ax.text(c, r, f"{v:+.2f}", ha="center", va="center", fontsize=6.4,
                        color="black" if abs(v) > 0.38 * vmax else "white")
        hc = col_of_mode.get(row_home[n])
        if hc is not None:
            ax.add_patch(Rectangle((hc - 0.5, r - 0.5), 1, 1, fill=False,
                                   edgecolor=CORAL, lw=1.5))
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([f"Mode {m}" for m in col_modes], color="white", fontsize=11.5)
    ax.xaxis.set_ticks_position("top")
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_names, color="white", fontsize=7.6)
    ax.tick_params(colors="white", length=0)
    for spine in ax.spines.values():
        spine.set_color("#666666")
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -5.1)
    singles = 0
    for label, c0, c1, modes in fam_spans:
        if len(modes) > 1:
            tier = 0
        else:
            tier = singles % 2
            singles += 1
        y = -1.5 - tier * 1.55
        ax.plot([c0 - 0.5, c1 + 0.5], [y, y], color="white", lw=1.4, clip_on=False)
        for cx in (c0 - 0.5, c1 + 0.5):
            ax.plot([cx, cx], [y, y + 0.45], color="white", lw=1.4, clip_on=False)
        word = "modes" if len(modes) > 1 else "mode"
        ax.text((c0 + c1) / 2, y - 0.4,
                f"{label} · {word} {','.join(map(str, modes))}",
                color="white", fontsize=10.5, ha="center", va="bottom", clip_on=False)
        if c1 < n_cols - 1:
            ax.plot([c1 + 0.5, c1 + 0.5], [-0.9, n_rows - 0.5],
                    color="#888888", lw=1.0, clip_on=False)
    for gid, dom, r0, r1, size in group_bands:
        mid = (r0 + r1) / 2
        ax.text(n_cols + 0.15, mid, f"{gid} · mode {dom} · {size} neurons",
                color="white", fontsize=10.5, va="center", clip_on=False)
        ax.plot([n_cols - 0.35, n_cols + 0.05], [mid, mid], color="#888888",
                lw=0.9, clip_on=False)
        if r1 < n_rows - 1:
            ax.plot([-0.5, n_cols - 0.5], [r1 + 0.5, r1 + 0.5],
                    color="#888888", lw=1.0, clip_on=False)
    cax = fig.add_axes([0.94, 0.30, 0.016, 0.40])
    cb = fig.colorbar(ax.images[0], cax=cax)
    cb.set_label("|participation| of members", color="white", fontsize=10)
    cb.ax.tick_params(colors="white", labelsize=9)
    cb.outline.set_edgecolor("#666666")
    n_mem = int(np.sum(~np.isnan(M)))
    fig.suptitle("Neurons × modes — motif membership, families, and group assignment",
                 color=BLUE, fontsize=16.5, fontweight="bold", x=0.44, y=0.975)
    fig.text(0.44, 0.018,
             "Lit cell + number = neuron is in that mode's motif; number = signed "
             "participation.  Coral outline = home mode → its group (bands at right).\n"
             f"Columns ordered by family, not mode number.  {n_rows} neurons, "
             f"{n_cols} modes, {n_mem} memberships.",
             color="#DDDDDD", fontsize=10.5, ha="center")
    fig.savefig(path, dpi=200, facecolor="black")
    print(f"family-group image: {path} ({n_rows} neurons, {n_cols} modes, "
          f"{len(fam_spans)} families, {n_mem} memberships)")



def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Build the combined neuron+group graph (yEd GraphML) from a "
                    "Phase 01 parsed graph and one Phase 04 run.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    inp = ap.add_argument_group("inputs")
    inp.add_argument("--root", default=".", help="repo root (data/ and outdir/ live under it)")
    inp.add_argument("--dataset", required=True,
                     help="dataset name (its folder under data/processed/ and the runs dir); "
                          "required — no dataset name is built in")
    inp.add_argument("--processed-dir", default=None, help="dir holding parsed_graph.json (default: <root>/data/processed/<dataset>)")
    inp.add_argument("--parsed", default=None, help="explicit parsed_graph.json (overrides --processed-dir)")
    inp.add_argument("--z-matrix", default=None, help="explicit z_matrix.*.npz (default: the one in the processed dir)")
    inp.add_argument("--runs-dir", default=None, help="dir containing <dataset>/ run folders (default: <root>/outdir)")
    inp.add_argument("--motifs", default=None, help="explicit motifs.*.data.json (overrides --runs-dir/--config-hash)")
    inp.add_argument("--config-hash", default=None, help="select the run whose filename contains this config hash")
    out = ap.add_argument_group("outputs")
    out.add_argument("--out", default=None, help="slim GraphML path (default: beside the run, combined.<hash>.graphml)")
    out.add_argument("--full-graphml", action="store_true",
                     help="also write the legacy full GraphML (all pair edges with pre_z/post_z/w)")
    out.add_argument("--full-out", default=None, help="full GraphML path (default: --out with .full.graphml)")
    out.add_argument("--preview", action="store_true", help="also render the legacy full PNG preview (all pair lines)")
    out.add_argument("--png-out", default=None, help="preview PNG path (default: --out with .png)")
    out.add_argument("--graph", action="store_true", help="also render the slim graph PNG (no pair lines)")
    out.add_argument("--graph-out", default=None, help="slim graph PNG path (default: --out with .graph.png)")
    out.add_argument("--pareto", action="store_true",
                     help="also render the Pareto-front PNG for the selected score mode")
    out.add_argument("--pareto-out", default=None, help="Pareto PNG path (default: pareto.<hash>.<mode>.png beside --out)")
    out.add_argument("--family-group", action="store_true",
                     help="also render the neurons x modes cross-matrix PNG for the selected run")
    out.add_argument("--family-group-out", default=None, help="cross-matrix PNG path (default: family-group.<hash>.png beside --out)")
    out.add_argument("--pair-data", action="store_true",
                     help="build the reciprocal-pair score table and write CSV+JSON "
                          "(implied by --resonators and --pareto)")
    out.add_argument("--csv-out", default=None, help="pair-data CSV path (default: resonator-pairs.<hash>.<mode>.csv beside --out)")
    out.add_argument("--json-out", default=None, help="pair-data JSON path (default: resonator-pairs.<hash>.<mode>.json beside --out)")
    out.add_argument("--directed-csv-out", default=None, help="directed-pairs CSV path (default: directed-pairs.<hash>.csv beside --out; written whenever pair data is)")
    out.add_argument("--directed-json-out", default=None, help="directed-pairs JSON path (default: directed-pairs.<hash>.json beside --out)")
    out.add_argument("--title", default=None, help="image title (default: built from the run's config)")
    sty = ap.add_argument_group("style / content")
    sty.add_argument("--self-loops", action=argparse.BooleanOptionalAction, default=True,
                     help="keep self-loop pair edges in the full GraphML (--no-self-loops suppresses them)")
    sty.add_argument("--group-edge-color", default="#E8A33D")
    sty.add_argument("--group-edge-width", type=float, default=3.5)
    sty.add_argument("--tile-fill", default="#232936")
    sty.add_argument("--resonators", action="store_true",
                     help="draw the selected reciprocal pairs as dotted green S edges "
                          "(score mode: --geometric-weights, else the legacy I score)")
    sty.add_argument("--geometric-weights", choices=["post", "pre"], default=None,
                     help="base E on the geometric mean of the two post_z legs (post, "
                          "receiver-side) or the two pre_z legs (pre, sender-side); "
                          "omit for the legacy I-based E")
    sty.add_argument("--resonator-top-n", type=int, default=12,
                     help="post/pre mode: draw the top N pairs by S (ignored when "
                          "--resonator-min-score is given)")
    sty.add_argument("--resonator-min-score", type=float, default=None,
                     help="minimum S for a pair to be drawn; legacy mode defaults to 0.05")
    sty.add_argument("--resonator-color", default="#2EE66B")
    sty.add_argument("--resonator-color-strong", default="#C6FF4D",
                     help="colour for candidates matching the ACh<->Glu transmitter pattern "
                          "(requires transmitter data)")
    sty.add_argument("--transmitters-neuprint", action="store_true",
                     help="fetch transmitter predictions for the run's neurons live "
                          "from neuPrint (dataset --neuprint-dataset); the API token is "
                          "read from the NEUPRINT_TOKEN environment variable, as in "
                          "ephaptic-coupling's mito_downloader")
    sty.add_argument("--neuprint-dataset", default="hemibrain:v1.2.1",
                     help="neuPrint dataset for --transmitters-neuprint")
    sty.add_argument("--transmitters-json", default=None,
                     help="optional JSON string mapping neuron -> transmitter, e.g. "
                          '\'{"FB5R": "glutamate", "hDeltaH3": "acetylcholine"}\'; used only '
                          "to grade resonator candidates; pairs without data stay the "
                          "standard colour")
    sty.add_argument("--transmitters", default=None,
                     help="legacy: optional CSV file (neuron,transmitter) with the same "
                          "role as --transmitters-json; use one or the other, not both")
    a = ap.parse_args(argv)

    parsed_path, zmat_path, motifs_path = resolve_inputs(a)
    parsed = json.load(open(parsed_path))
    data = json.load(open(motifs_path))
    cfg = data.get("config", {})
    cfg_hash = cfg.get("config_hash") or os.path.basename(motifs_path).split(".")[2]
    grouping = cfg.get("grouping", "?")
    rel_t = cfg.get("relative_threshold", "?")
    print(f"parsed : {parsed_path}")
    print(f"motifs : {motifs_path}  (grouping={grouping}, relative-threshold={rel_t}, config={cfg_hash})")
    print(f"z-matrix: {zmat_path}")

    out_path = a.out or os.path.join(os.path.dirname(motifs_path), f"combined.{cfg_hash}.graphml")
    z = np.load(zmat_path)
    W = z["matrix"]
    order = [str(x) for x in z["neuron_order"]]
    widx = {n: i for i, n in enumerate(order)}
    pairs = parsed["pairs"]
    pair_ws = [float(W[widx[p["source"]], widx[p["target"]]]) for p in pairs]
    wmin, wmax = min(pair_ws), max(pair_ws)

    titles = build_titles(data)
    groups = data["groups"]
    neuron_group = {n: g["group_id"] for g in groups for n in g["members"]}

    # ---- reciprocal-pair scores: one table feeds every output ----
    mode = a.geometric_weights or "I"
    need_scores = bool(a.resonators or a.pareto or a.pair_data)
    rows, selected, nt, sel_desc = [], [], {}, ""
    if need_scores:
        nt = resolve_transmitters(a, order)
        rows = build_pair_table(pairs, pair_ws, widx, neuron_group, nt)
        if a.resonator_min_score is not None:
            selected = select_candidates(rows, mode, None, a.resonator_min_score)
            sel_desc = f"{MODE_LABEL[mode]} >= {a.resonator_min_score}"
        elif mode == "I":
            selected = select_candidates(rows, mode, None, 0.05)
            sel_desc = "S_I >= 0.05 (legacy default)"
        else:
            selected = select_candidates(rows, mode, a.resonator_top_n, None)
            sel_desc = f"top {a.resonator_top_n} by {MODE_LABEL[mode]}"
    drawn = selected if a.resonators else []

    # ---- layout (yEd pixels; a hierarchical pass in yEd reorganizes anyway) ----
    NW, NH, GAPX, GAPY, PAD, TITLEH = 118, 30, 14, 12, 16, 44
    boxes, npos = {}, {}
    gx, gy, rowh = 40, 40, 0
    for g in groups:
        n = max(1, len(g["members"]))
        cols = max(1, math.ceil(math.sqrt(n * 1.9)))
        rows_n = math.ceil(len(g["members"]) / cols) if g["members"] else 1
        bw = PAD * 2 + cols * NW + (cols - 1) * GAPX
        bh = TITLEH + PAD + rows_n * NH + (rows_n - 1) * GAPY + PAD // 2
        if gx + bw > 1900:
            gx, gy, rowh = 40, gy + rowh + 70, 0
        boxes[g["group_id"]] = (gx, gy, bw, bh)
        rowh = max(rowh, bh)
        for i, name in enumerate(g["members"]):
            r, c = divmod(i, cols)
            npos[name] = (gx + PAD + c * (NW + GAPX) + NW / 2,
                          gy + TITLEH + PAD + r * (NH + GAPY) + NH / 2)
        gx += bw + 60

    def neuron_node_xml(name):
        gx0, gy0, _, _ = boxes[neuron_group[name]]
        cx, cy = npos[name]
        x, y = cx - gx0 - NW / 2, cy - gy0 - NH / 2
        return (f'<node id="n{widx[name]}">'
                f'<data key="k_group">{escape(neuron_group[name])}</data>'
                f'<data key="d5"><y:ShapeNode><y:Geometry height="{NH}" width="{NW}" x="{x:.1f}" y="{y:.1f}"/>'
                f'<y:Fill color="{NEURON_FILL}" transparent="false"/><y:BorderStyle color="#5A6672" type="line" width="1.0"/>'
                f'<y:NodeLabel alignment="center" fontSize="11" textColor="#10131A">{escape(name)}</y:NodeLabel>'
                f'<y:Shape type="roundrectangle"/></y:ShapeNode></data></node>')

    def emit(path, include_pairs):
        L = []
        L.append('<?xml version="1.0" encoding="UTF-8"?>')
        L.append('<graphml xmlns="http://graphml.graphdrawing.org/xmlns" '
                 'xmlns:java="http://www.yworks.com/xml/yfiles-common/1.0/java" '
                 'xmlns:sys="http://www.yworks.com/xml/yfiles-common/markup/primitives/2.0" '
                 'xmlns:x="http://www.yworks.com/xml/yfiles-common/markup/2.0" '
                 'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
                 'xmlns:y="http://www.yworks.com/xml/graphml" '
                 'xmlns:yed="http://www.yworks.com/xml/yed/3" '
                 'xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns '
                 'http://www.yworks.com/xml/schema/graphml/1.1/ygraphml.xsd">')
        L.append('<key id="d5" for="node" yfiles.type="nodegraphics"/>')
        L.append('<key id="d9" for="edge" yfiles.type="edgegraphics"/>')
        L.append('<key id="k_group" for="node" attr.name="group" attr.type="string"/>')
        L.append('<key id="k_title" for="node" attr.name="title" attr.type="string"/>')
        L.append('<key id="k_kind" for="edge" attr.name="kind" attr.type="string"/>')
        L.append('<key id="k_pre" for="edge" attr.name="pre_z" attr.type="double"/>')
        L.append('<key id="k_post" for="edge" attr.name="post_z" attr.type="double"/>')
        L.append('<key id="k_w" for="edge" attr.name="w" attr.type="double"/>')
        L.append('<key id="k_weight" for="edge" attr.name="weight" attr.type="double"/>')
        L.append('<key id="k_rs" for="edge" attr.name="resonator_S" attr.type="double"/>')
        L.append('<key id="k_rg" for="edge" attr.name="resonator_G" attr.type="double"/>')
        L.append('<key id="k_re" for="edge" attr.name="resonator_E" attr.type="double"/>')
        L.append('<key id="k_rmode" for="edge" attr.name="resonator_E_mode" attr.type="string"/>')
        L.append('<key id="k_rnt" for="edge" attr.name="nt_pattern" attr.type="string"/>')
        L.append('<graph edgedefault="directed" id="G">')
        for g in groups:
            gid = g["group_id"]
            x, y, bw, bh = boxes[gid]
            L.append(f'<node id="{gid}"><data key="k_title">{escape(titles[gid])}</data>'
                     f'<data key="d5"><y:GroupNode><y:Geometry height="{bh}" width="{bw}" x="{x}" y="{y}"/>'
                     f'<y:Fill color="{a.tile_fill}" transparent="false"/>'
                     f'<y:BorderStyle color="{TILE_BORDER}" type="line" width="1.5"/>'
                     f'<y:NodeLabel alignment="center" fontSize="13" fontStyle="bold" textColor="#E8ECF1">{escape(titles[gid])}</y:NodeLabel>'
                     f'<y:Shape type="rectangle"/><y:State closed="false"/></y:GroupNode></data>'
                     f'<graph edgedefault="directed" id="{gid}:">')
            for name in g["members"]:
                L.append(neuron_node_xml(name))
            L.append('</graph></node>')
        nloops = 0
        if include_pairs:
            for i, p in enumerate(pairs):
                if p["source"] == p["target"]:
                    nloops += 1
                    if not a.self_loops:
                        continue
                w = pair_ws[i]
                L.append(f'<edge id="p{i}" source="n{widx[p["source"]]}" target="n{widx[p["target"]]}">'
                         f'<data key="k_kind">pair</data>'
                         f'<data key="k_pre">{p["pre_z"]}</data><data key="k_post">{p["post_z"]}</data>'
                         f'<data key="k_w">{w:.4f}</data>'
                         f'<data key="d9"><y:PolyLineEdge><y:Path sx="0.0" sy="0.0" tx="0.0" ty="0.0"/>'
                         f'<y:LineStyle color="{w_color(w, wmin, wmax)}" type="line" width="1.0"/>'
                         f'<y:Arrows source="none" target="standard"/><y:BendStyle smoothed="false"/>'
                         f'</y:PolyLineEdge></data></edge>')
        for j, e in enumerate(data["pathway"]["edges"]):
            wt = float(e["weight"])
            lab = f'{e["source"]}→{e["target"]} {wt:+.2f}'
            L.append(f'<edge id="g{j}" source="{e["source"]}" target="{e["target"]}">'
                     f'<data key="k_kind">group</data><data key="k_weight">{wt:.4f}</data>'
                     f'<data key="d9"><y:PolyLineEdge><y:Path sx="0.0" sy="0.0" tx="0.0" ty="0.0"/>'
                     f'<y:LineStyle color="{a.group_edge_color}" type="dashed" width="{a.group_edge_width}"/>'
                     f'<y:Arrows source="none" target="standard"/>'
                     f'<y:EdgeLabel fontSize="12" fontStyle="bold" textColor="{a.group_edge_color}">{escape(lab)}</y:EdgeLabel>'
                     f'<y:BendStyle smoothed="false"/></y:PolyLineEdge></data></edge>')
        for k, r in enumerate(drawn):
            S, E = r["S_" + mode], r["E_" + mode]
            strong = r["nt_pattern"] == "ACh-Glu"
            col = a.resonator_color_strong if strong else a.resonator_color
            wid = 2.8 if strong else 2.0
            lab = f'{MODE_LABEL[mode]} {S:.3f}' + (" · ACh-Glu" if strong else "")
            L.append(f'<edge id="r{k}" source="n{widx[r["a"]]}" target="n{widx[r["b"]]}">'
                     f'<data key="k_kind">resonator</data>'
                     f'<data key="k_rs">{S:.4f}</data><data key="k_rg">{r["G"]:.4f}</data>'
                     f'<data key="k_re">{E:.4f}</data><data key="k_rmode">{mode}</data>'
                     f'<data key="k_rnt">{escape(r["nt_pattern"])}</data>'
                     f'<data key="d9"><y:PolyLineEdge><y:Path sx="0.0" sy="0.0" tx="0.0" ty="0.0"/>'
                     f'<y:LineStyle color="{col}" type="dotted" width="{wid}"/>'
                     f'<y:Arrows source="standard" target="standard"/>'
                     f'<y:EdgeLabel fontSize="11" fontStyle="bold" textColor="{col}">{escape(lab)}</y:EdgeLabel>'
                     f'<y:BendStyle smoothed="false"/></y:PolyLineEdge></data></edge>')
        L.append('</graph></graphml>')
        with open(path, "w") as fh:
            fh.write("\n".join(L))
        if include_pairs:
            print(f"graphml (full): {len(groups)} group nodes, {len(pairs)} pairs "
                  f"({nloops} self-loops, {'kept' if a.self_loops else 'suppressed'}), "
                  f"{len(data['pathway']['edges'])} group edges, {len(drawn)} S edges -> {path}")
        else:
            print(f"graphml (slim): {len(groups)} group nodes, "
                  f"{sum(len(g['members']) for g in groups)} neuron nodes, "
                  f"{len(data['pathway']['edges'])} group edges, {len(drawn)} S edges, "
                  f"0 pair edges -> {path}")

    emit(out_path, include_pairs=False)
    if a.full_graphml:
        full_path = a.full_out or os.path.splitext(out_path)[0] + ".full.graphml"
        emit(full_path, include_pairs=True)
    for g in groups:
        print(f"  {titles[g['group_id']]}  ({len(g['members'])} neurons)")
    if need_scores:
        print(f"scores: selected mode {mode} ({sel_desc}); {len(rows)} reciprocal "
              f"pairs, {len(selected)} selected")
        for i, r in enumerate(selected, 1):
            print(f"  {i} {r['a']} <-> {r['b']}: {MODE_LABEL[mode]}={r['S_' + mode]:.4f} "
                  f"G={r['G']:.3f} E={r['E_' + mode]:.3f} "
                  f"groups {r['group_a']}/{r['group_b']}"
                  f"{'  [ACh-Glu]' if r['nt_pattern'] else ''}")
        out_dir = os.path.dirname(out_path) or "."
        csv_path = a.csv_out or os.path.join(out_dir, f"resonator-pairs.{cfg_hash}.{mode}.csv")
        json_path = a.json_out or os.path.join(out_dir, f"resonator-pairs.{cfg_hash}.{mode}.json")
        metadata = {
            "dataset": a.dataset, "config_hash": cfg_hash,
            "grouping": grouping, "relative_threshold": rel_t,
            "inputs": {"parsed": parsed_path, "z_matrix": zmat_path,
                       "motifs": motifs_path},
            "selected_mode": mode, "selection": sel_desc,
            "counts": {"directed_pairs": len(pairs),
                       "reciprocal_pairs": len(rows),
                       "selected_pairs": len(selected)},
            "definitions": {
                "G": "sqrt(|w_ab| * |w_ba|)",
                "E_post": "sqrt(post_z(a->b) * post_z(b->a))",
                "E_pre": "sqrt(pre_z(a->b) * pre_z(b->a))",
                "E_I": "sqrt( (|w_ab| / I_b) * (|w_ba| / I_a) )",
                "I": "sum of |w| over the directed pairs present in this "
                     "dataset with that target (in-set; self-loops included)",
                "AS_I": "|share_a_from_b - share_b_from_a| / "
                        "max(share_a_from_b, share_b_from_a)",
                "ranks": "competition ranks (Excel RANK style) over all "
                         "reciprocal pairs, at full precision",
            },
            "transmitters_known": len(nt),
        }
        write_pair_data(rows, mode, csv_path, json_path, metadata)
        d_rows = build_directed_table(pairs, pair_ws, neuron_group, nt)
        d_csv_path = a.directed_csv_out or os.path.join(
            out_dir, f"directed-pairs.{cfg_hash}.csv")
        d_json_path = a.directed_json_out or os.path.join(
            out_dir, f"directed-pairs.{cfg_hash}.json")
        d_metadata = {
            "dataset": a.dataset, "config_hash": cfg_hash,
            "grouping": grouping, "relative_threshold": rel_t,
            "inputs": {"parsed": parsed_path, "z_matrix": zmat_path,
                       "motifs": motifs_path},
            "counts": {
                "directed_pairs": len(d_rows),
                "reciprocal_legs": sum(1 for r in d_rows
                                       if r["reciprocal"] == "Y"),
                "unidirectional_pairs": sum(1 for r in d_rows
                                            if r["reciprocal"] == "N"),
                "self_loops": sum(1 for r in d_rows
                                  if r["reciprocal"] == "self"),
            },
            "definitions": {
                "share_of_target_input": "|w| / I_target — the leg's share "
                    "of its target's total incoming |w| (one-directional "
                    "Bascompte dependence)",
                "share_of_source_output": "|w| / O_source — the leg's "
                    "share of its source's total outgoing |w|",
                "I": "sum of |w| over the directed pairs present in this "
                     "dataset with that target (in-set; self-loops included)",
                "O": "sum of |w| over the directed pairs present in this "
                     "dataset with that source (in-set; self-loops included)",
                "reciprocal": "Y = the reverse pair is also present; "
                              "N = one-way pair; self = self-loop",
                "order": "rows sorted by |w| descending, (source, target) "
                         "tiebreak; no score or threshold is applied",
            },
            "transmitters_known": len(nt),
        }
        write_directed_data(d_rows, d_csv_path, d_json_path, d_metadata)

    base_title = a.title or (f"Combined graph — {grouping} grouping · "
                             f"relative-threshold {rel_t} · config {cfg_hash}")
    if a.preview or a.png_out:
        png_path = a.png_out or os.path.splitext(out_path)[0] + ".png"
        adapter = [{"a": r["a"], "b": r["b"], "S": r["S_" + mode],
                    "nt": r["nt_pattern"]} for r in drawn]
        render_preview(png_path, data, groups, titles, boxes, npos, pairs, pair_ws,
                       wmin, wmax, base_title, a.group_edge_color,
                       adapter, a.resonator_color, a.resonator_color_strong)
    if a.graph:
        graph_path = a.graph_out or os.path.splitext(out_path)[0] + ".graph.png"
        render_graph_image(graph_path, data, groups, titles, boxes, npos,
                           base_title, a.group_edge_color, drawn, mode,
                           a.resonator_color, a.resonator_color_strong)
    if a.pareto:
        pareto_path = a.pareto_out or os.path.join(
            os.path.dirname(out_path) or ".", f"pareto.{cfg_hash}.{mode}.png")
        render_pareto(pareto_path, rows, mode, a.resonator_top_n)
    if a.family_group:
        fg_path = a.family_group_out or os.path.join(
            os.path.dirname(out_path) or ".", f"family-group.{cfg_hash}.png")
        render_family_group(fg_path, data)
    return 0


def render_preview(path, data, groups, titles, boxes, npos, pairs, pair_ws,
                   wmin, wmax, title, gold, resonators=(), res_color="#2EE66B",
                   res_color_strong="#C6FF4D"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

    BG, INK, DIM = "#000000", "#e8ecf1", "#9aa7b4"
    YO = 100
    boxes = {k: (x, y + YO, w, h) for k, (x, y, w, h) in boxes.items()}
    npos = {k: (x, y + YO) for k, (x, y) in npos.items()}
    xs = [b[0] + b[2] for b in boxes.values()]
    ys = [b[1] + b[3] for b in boxes.values()]
    Wpx, Hpx = max(xs) + 40, max(ys) + 130
    fig, ax = plt.subplots(figsize=(Wpx / 95, Hpx / 95), dpi=110)
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    ax.set_position([0, 0, 1, 1]); ax.set_xlim(0, Wpx); ax.set_ylim(Hpx, 0); ax.axis("off")
    ax.text(Wpx / 2, 28, title, size=19, color="#4da3ff", weight="bold", ha="center")
    subtitle = ("neuron pairs: thin, red pre-dominance → blue post-dominance · "
                "group pathway edges: thick dashed gold · rings: self-loops")
    if resonators:
        subtitle += " · resonator candidates: dotted green (S = G x E)"
    ax.text(Wpx / 2, 62, subtitle, size=12.5, color=DIM, ha="center")
    for p, w in zip(pairs, pair_ws):
        if p["source"] == p["target"]:
            continue
        (x1, y1), (x2, y2) = npos[p["source"]], npos[p["target"]]
        ax.plot([x1, x2], [y1, y2], color=w_color(w, wmin, wmax), lw=0.55, alpha=0.34, zorder=1)
    for p, w in zip(pairs, pair_ws):
        if p["source"] == p["target"]:
            x, y = npos[p["source"]]
            ax.add_patch(Circle((x + 66, y - 12), 9, fill=False,
                                color=w_color(w, wmin, wmax), lw=1.4, zorder=6))
    centers = {}
    for g in groups:
        gid = g["group_id"]
        x, y, bw, bh = boxes[gid]
        centers[gid] = (x + bw / 2, y + bh / 2)
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0,rounding_size=10",
                                    fc="#171b24", ec="#8a97a5", lw=1.3, zorder=3))
        tparts = titles[gid].split(" · ")
        if len(tparts) > 3:
            ax.text(x + bw / 2, y + 20, " · ".join(tparts[:3]), size=11.5, color=INK,
                    weight="bold", ha="center", zorder=6)
            ax.text(x + bw / 2, y + 38, " · ".join(tparts[3:]), size=10.5, color=INK,
                    weight="bold", ha="center", zorder=6)
        else:
            ax.text(x + bw / 2, y + 26, titles[gid], size=11.5, color=INK, weight="bold",
                    ha="center", zorder=6)
        for name in g["members"]:
            cx, cy = npos[name]
            ax.add_patch(FancyBboxPatch((cx - 59, cy - 15), 118, 30,
                                        boxstyle="round,pad=0,rounding_size=7",
                                        fc="#dfe7ef", ec="#5a6672", lw=0.8, zorder=4))
            nsize = 8.6 if len(name) <= 15 else (7.4 if len(name) <= 20 else 6.7)
            ax.text(cx, cy, name, size=nsize, color="#10131a", ha="center", va="center", zorder=6)
    for e in data["pathway"]["edges"]:
        (x1, y1), (x2, y2) = centers[e["source"]], centers[e["target"]]
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=19,
                                     color=gold, lw=3.2, linestyle=(0, (6, 3)), zorder=7,
                                     shrinkA=10, shrinkB=10, connectionstyle="arc3,rad=0.13"))
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my - 8, f'{float(e["weight"]):+.2f}', size=11, color=gold, weight="bold",
                ha="center", zorder=8)
    for r in resonators:
        (x1, y1), (x2, y2) = npos[r["a"]], npos[r["b"]]
        col = res_color_strong if r["nt"] else res_color
        ax.plot([x1, x2], [y1, y2], color=col, lw=2.4 if r["nt"] else 1.9,
                linestyle=(0, (1.6, 2.4)), zorder=8)
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 16, f'S {r["S"]:.3f}', size=9,
                color=col, weight="bold", ha="center", zorder=9)
    ax.text(Wpx / 2, Hpx - 24, "Preview of the full graph content — final layout is yEd's "
                               "hierarchical pass; group edges are the filtered pathway "
                               "set (0.3 mode + 0.7 raw block sums)",
            size=11.5, color=DIM, ha="center", style="italic")
    plt.savefig(path, facecolor=BG)
    print("preview:", path)


if __name__ == "__main__":
    sys.exit(main())
