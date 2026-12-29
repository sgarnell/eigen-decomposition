# Functional Motifs Pipeline

The functional motifs pipeline turns a spectral decomposition into an interpretable
description of circuit structure. It is designed for directed functional-connectivity
data such as the Drosophila fan-shaped body, but the artifacts and algorithms are general
to any compatible spectral output.

## Overview

The workflow is four phases chained by one wrapper command, `run_pipeline.py`, driven by a
single JSON config (see [Pipeline overview](#pipeline-overview)); each phase also remains
runnable on its own. The motif command itself is a single command with several analysis layers:

1. **Motif extraction** computes each neuron's participation in every retained mode,
   applies per-mode thresholds, and records ordered signed members.
2. **Cross-mode tracking** compares motif membership between modes. It produces pairwise
   links and merges strongly related modes into motif families.
3. **Functional neuron grouping** assigns every neuron to a population group using motif
   dominance, loading-space clustering, or a hybrid strategy. Zero-participation neurons
   are retained in an explicit background group.
4. **Pathway construction** builds a directed graph whose nodes are the functional groups
   and whose edges are signed group-to-group mode contributions, exported as a NetworkX
   GraphML document for interactive exploration in yEd.

Every completed run writes structured JSON, an optional NumPy sidecar, an optional expanded
per-neuron report, and the GraphML pathway graph, plus terminal statistics. The JSON is the
source of truth; the sidecar is a verified cache for fast array access.

## Installation and environment

The supported environment is conda-forge with Python 3.11:

```bash
conda env create -f environment.yml
conda activate eigen-decomposition
```

To update an existing environment:

```bash
conda env update -f environment.yml --prune
```

The environment includes NumPy and SciPy for decomposition, scikit-learn for optional
loading-space grouping, NetworkX and Matplotlib for graph/visualization work, and the
project's parsing and test dependencies.

## Pipeline overview

The motif pipeline is the **last** of four stages. Each stage is a separate command, each
reads the previous stage's JSON artifact, and each writes into the same
`data/processed/<gv-stem>/` directory:

| # | Stage | Command | Consumes | Produces |
|---|---|---|---|---|
| 01 | Parse Graphviz | `python -m src.parsing.parse_graphviz` | `data/raw_dot/*.gv` | `parsed_graph.json` |
| 02 | Unified-weight matrix | `python -m src.matrices.build_square_matrix` | `parsed_graph.json` | `z_matrix.json` |
| 03 | Spectral decomposition | `python -m src.spectral.spectral_decomposition` | `z_matrix.json` | `eigen.json` |
| 04 | Functional motifs | `python -m src.clustering.functional_motifs` | `eigen.json` | `motifs.json`, `motifs.pathway.graphml` |

### Running the pipeline: `run_pipeline.py` + one JSON config

The normal route is the wrapper at the repo root, which chains Phases 01–04 end to end
from one JSON config so a full rerun is one command and every parameter lives in one place:

```bash
# Full chain, Phases 01 -> 04
python run_pipeline.py --config pipeline.instance.json

# Subset only (existing artifacts are discovered the same way, no path editing)
python run_pipeline.py --config pipeline.instance.json --phases 3,4

# Print the commands that would run, without running them
python run_pipeline.py --config pipeline.instance.json --dry-run
```

Phase 01 writes `data/processed/<gv-stem>/parsed_graph.json`; each later phase is handed
the artifact the previous phase produced in that dataset directory, discovered by glob
(newest config-hashed file wins). Every run appends to `<dataset dir>/pipeline.log` and
prints a summary with each phase's command, exit code, duration and artifacts.

**One config per dataset.** `pipeline.instance.json` is the 127-neuron instance example;
do not overwrite it for a new dataset — copy it to a new file (e.g.
`pipeline.epg-exr.json`), change `run.input` and `run.name`, and keep the phase parameters
unless you mean to change them. That keeps every dataset's run reproducible.

Config layout:

| Section | Contents |
|---|---|
| `run` | `name`, `input` (list of `.gv` files), `output_root`, `phase04_outdir` |
| `options` | `verbose`, `on_failure` (`"stop"` \| `"continue"`), `python` |
| `phase01` … `phase04` | Parameter objects for that phase's command |

A config key is the phase's CLI flag with underscores: `"relative_threshold": 0.5` becomes
`--relative-threshold 0.5`. `true` becomes the bare flag; `false`/`null` are omitted —
except Phase 03's BooleanOptional flags, where `false` becomes `--no-elbow` /
`--no-spectral-gap`. A list becomes the flag followed by each item.

Complete example (the EPG/ExR/hDelta dataset; copy, rename, and edit `run` for a new one):

```json
{
  "options": {"on_failure": "stop", "python": null, "verbose": true},
  "phase01": {"allow_self_loops": true, "strict": false},
  "phase02": {
    "allow_self_loops": true, "alpha": 1.0, "config_hash": true, "eps": 0.1,
    "no_popup": true, "normalize": "none", "plot": true, "save_data": true,
    "stats": true, "symmetrize": "mean", "zero_policy": "zero-in-zero-out"
  },
  "phase03": {
    "config_hash": true, "elbow": true, "k": "auto", "method": "svd",
    "no_popup": true, "plot": true, "rank_by": "magnitude", "save_data": true,
    "sign_convention": "max-abs-positive", "source": "effective",
    "spectral_gap": true, "stats": true, "variance_threshold": 0.9
  },
  "phase04": {
    "absolute_threshold": 0.05, "affinity": "cosine", "config_hash": true,
    "family_jaccard": 0.2, "family_polarity": 0.5, "graphml": true,
    "grouping": "family", "link_min_jaccard": 0.1, "linkage": "average",
    "max_group_size": 12, "max_members": 40, "merge_threshold": 0.9,
    "min_members": 3, "n_groups": "auto", "no_intra": true,
    "participation": "rms", "participation_threshold": 0.1,
    "pathway_edge_threshold": 0.1, "pathway_hybrid_alpha": 0.3,
    "pathway_polarity_rule": "sign", "pathway_source": "both",
    "pathway_top_edges": 5, "pathway_weight": "evr",
    "pathway_weight_rule": "hybrid", "polarity_min_members": 3,
    "polarity_split": true, "quantile": 0.8, "relative_threshold": 0.5,
    "save_data": true, "stats": true, "threshold_method": "relative"
  },
  "run": {
    "input": ["data/raw_dot/EPG_ExR_hDeltaA_hDeltaH_hDeltaI_merged_all.gv"],
    "name": "EPG-ExR-hDelta (SVD/effective Phase 03)",
    "output_root": "data/processed",
    "phase04_outdir": "outdir"
  }
}
```

### Simulator handoff (Phase 05)

Phase 01's `parsed_graph.json` in `data/processed/<gv-stem>/` is what the Phase 5 setup
dashboard reads:

```bash
python phase5/phase5_setup_dashboard.py --data-dir data/processed/<gv-stem>
# then open http://127.0.0.1:8765
```

A new dataset needs three things beyond the pipeline run before the dashboard is fully
usable: transmitter labels for any new neuron types (assumed labels stay flagged, never
presented as measured), morphology coordinates in `data/raw_coordinates/` for the 3D
active-neuron panel, and input channels re-seeded for the new neuron lists (channels from
a previous dataset show as DISABLED/missing by design rather than silently driving the
wrong neurons). The simulator itself is documented in
[Phase 05 — Simulator](#phase-05--simulator).

### Manual per-phase commands

Every stage is still a separate command and can be run by hand (see
[End-to-end (Phases 01 → 04)](#end-to-end-phases-01--04)); the wrapper above is the
normal route, manual commands are for debugging one phase. Two warnings still apply when
running phases manually. In particular *Phase 02 is
not wrapped by Phase 03*: `spectral_decomposition` only *loads* a `z_matrix.json` (via
`load_z_matrix`) and re-reads it for the `--source`/`--hybrid`/`--delta` options; it never
builds the matrix. Pointing Phase 03 at a Phase 01 artifact fails with
`could not load the Z matrix: 'weight'`, and pointing it at a raw `.gv` fails with
`no input files matched`.

Phase 02 is also needed *after* Phase 03: `functional_motifs` reads the sibling
`z_matrix[.<variant>].json` for `--pathway-source matrix|both`,
`--pathway-weight-rule matrix-only|hybrid` and `--pathway-polarity-rule delta`, and the
04B S-score scorer rebuilds `W_matrix` from it. So keep the Phase 02 artifact on disk.

The reference dataset used throughout this file is
`data/raw_dot/FB4Yaffect_FB45_999prePost_001_all.gv`; the stem
`FB4Yaffect_FB45_999prePost_001_all` comes from that file name.

## Phase 01 — Graphviz parsing

Phase 01 parses a Graphviz `.gv` file into a validated `parsed_graph.json` holding the
neuron list, the collapsed pairs with their `pre_z` / `post_z` scores, and the raw edges.

```bash
python -m src.parsing.parse_graphviz \
  -i data/raw_dot/FB4Yaffect_FB45_999prePost_001_all.gv \
  -o data/processed
```

On the reference file this reports `neurons=113 hubs=1355 raw_edges=2710 pairs=1355
density=0.107064 reciprocity=574` and writes
`data/processed/FB4Yaffect_FB45_999prePost_001_all/parsed_graph.json`.

### Options

| Option | Default | Description |
|---|---:|---|
| `-i, --input PATH ...` | required | One or more `.gv`/`.dot` files or directories. Directories are globbed (non-recursive). |
| `-o, --outdir PATH` | `data/processed` | Output root; the artifact lands in `<outdir>/<stem>/`. |
| `--glob PATTERN` | `*.gv` | Pattern for directory inputs. `.dot` files are included too when the default is used. |
| `--min-pre FLOAT` | none | Drop pairs whose `pre_z` is below this value. |
| `--min-post FLOAT` | none | Drop pairs whose `post_z` is below this value. |
| `--top-k INT` | none | Keep only the top-k pairs ranked by `pre_z + post_z`. |
| `--allow-self-loops` | off | Allow hubs of the form `"A--A"`; self-loops become warnings instead of errors and are kept in the collapsed pair list. |
| `--allow-stub-edges` | off | When enabled, a hub with __exactly one surviving leg__ is repaired by inserting a synthetic weak stub edge for the missing leg instead of raising a fatal `hub_degree` error:|
| `--strict` | off | Escalate validation warnings to errors (non-zero exit). |
| `--dry-run` | off | Validate and report without writing any artifact. |
| `--log-level LEVEL` | `INFO` | Logging verbosity. |

### Filtered inputs

Any of `--min-pre`, `--min-post` or `--top-k` makes the run *filtered*, and the artifact is
then named `parsed_graph.filtered.json` so it can never overwrite the canonical
`parsed_graph.json`. Phase 02 consumes a filtered artifact only with `--include-filtered`
(and names its own output `z_matrix.filtered.json`).

Artifacts: `parsed_graph.json` (blocks `provenance`, `source_file`, `file_sha256`,
`neurons`, `pairs`, `raw_edges`, `metadata`). No sidecar, no CSV.

### Self-loops

A hub named `"A--A"` encodes the pair `(A, A)`. Self-loops violate the hub semantics assumed
by the rest of the pipeline, so they are a validation **error** by default:

```text
A -> "A--A" [label="Zscore = 0.5"]
"A--A" -> A [label="Zscore = 0.5"]
```

Real neural datasets may encode auto-connections, so `--allow-self-loops` downgrades the
`self_loop` finding to a **warning** and keeps the pair in `pairs` (degrees, strengths,
density and `reciprocity` are then derived from it like any other pair):

```bash
python -m src.parsing.parse_graphviz \
  -i data/raw_dot/with_autapses.gv \
  -o data/processed --allow-self-loops
```

`metadata.allow_self_loops` records the flag (so the artifact stays self-describing), and
combining `--allow-self-loops` with `--strict` still fails the run, because `--strict`
escalates every warning back to an error. A kept self-loop counts once towards
`metadata.reciprocity` (it is its own reverse) and contributes its `pre_z` / `post_z` to that
neuron's out/in degree and pre/post strength. Phase 02 consumes such an artifact only when it
is also given `--allow-self-loops` (see [Phase 02 — Self-loops](#self-loops-1)).

## Phase 02 — unified-weight Z matrix

Phase 02 is the only owner of the pre/post → unified-weight computation and of the square
matrix assembly:

```text
s = (|pre_z| + |post_z|) / 2
g = tanh(alpha * log(post_z / (pre_z + eps)))
w = s * g
```

with the default `zero-in-zero-out` policy mapping any pair whose `pre_z` or `post_z` is
exactly `0` to a weight of `0` (a zero z-score means "no measurable relationship"). The
fixed pipeline order is `fuse → assemble Z → normalize → symmetrize`.

```bash
python -m src.matrices.build_square_matrix \
  -i data/processed/FB4Yaffect_FB45_999prePost_001_all/parsed_graph.json \
  -o data/processed --stats
```

On the reference data this yields a `113 x 113` matrix with 1350 stored non-zero entries
(sparsity `0.894275`), 302 positive / 1048 negative / 5 exact-zero weights,
`density = 0.1070638432364096`, `reciprocity = 574`, `frobenius_norm = 8.005821952321897`,
`largest_singular_value = 4.441772842851828` and `config_hash = c1623ccb`. Stored weights are
predominantly negative (1048 of 1350), which is why the Phase 04 reference pathway is
entirely negative.

### Unified-weight options

| Option | Default | Description |
|---|---:|---|
| `--eps FLOAT` | `0.1` | Ratio stabilizer in `log(post_z / (pre_z + eps))`. |
| `--alpha FLOAT` | `1.0` | Gain sensitivity of the `tanh` term. |
| `--zero-policy {zero-in-zero-out,formula}` | `zero-in-zero-out` | How a zero `pre_z`/`post_z` is treated. |

### Matrix structure options

| Option | Default | Description |
|---|---:|---|
| `--symmetric` | off | Make the effective matrix `Z_sym = (Z + Z.T) / 2` (real eigenvalues, orthogonal eigenvectors). |
| `--symmetrize {mean,sum,max-abs,min-abs}` | `mean` | Rule used by `--symmetric` and for the always-present `matrix_symmetric` key. |
| `--normalize {none,rows,cols,unit,spectral,zscore-nonzero}` | `none` | Row/col L1, max-abs, largest-singular-value, or in-place standardisation of stored weights. |
| `--allow-self-loops` | off | Allow pairs of the form `(A, A)`: self-loops become warnings instead of errors and their unified weight is written to the matrix diagonal. |

`--symmetric` is what makes Phase 03's **eigen** path valid, and `matrix_symmetric` is always
written (as `(Z + Z.T)/2` at the default `mean`), so Phase 03's `--source symmetric` always
has a symmetric matrix available.

### Self-loops

A Phase 01 artifact built from a graph with auto-connections (hub `"A--A"`, produced with
Phase 01's own `--allow-self-loops`) carries self-loop pairs `(A, A)`. Phase 02 forbids these
by default — the pair is reported as a `self_loop` **error** and the run aborts. To include
them, pass `--allow-self-loops`:

```bash
python -m src.matrices.build_square_matrix \
  -i data/processed/with_autapses/parsed_graph.json \
  -o data/processed --allow-self-loops
```

With the flag set, each self-loop becomes a `self_loop` **warning**, its unified weight is
computed by the usual rule and written to the diagonal `Z[i, i]` (the diagonal is no longer
forced to zero), and the pair appears in `pairs`. `metadata.n_self_loops` counts the populated
diagonal entries and `config.allow_self_loops` records the flag, so the artifact stays
self-describing; the flag is part of the configuration hash, so the run writes
`z_matrix.<config_hash8>.json` and never clobbers the canonical `z_matrix.json`. Symmetrization
preserves the diagonal for every `--symmetrize` rule (the diagonal is its own transpose), and
the diagonal entry participates in `matrix_stats`, the row/column norms and every `--normalize`
mode — so the spectral radius Phase 03 sees may change. Combining `--allow-self-loops` with
`--strict` still fails the run, because `--strict` escalates every warning back to an error
(nothing is written).

### Input and output options

| Option | Description |
|---|---|
| `-i, --input PATH ...` | One or more `parsed_graph.json` files or directories. Directories are searched recursively. |
| `-o, --outdir PATH` | Output root; default `data/processed`. |
| `--glob PATTERN` | Pattern for directory inputs; default `parsed_graph.json`. |
| `--include-filtered` | Also process Phase 01 `parsed_graph.filtered.json` artifacts. |
| `--plot` | Write `z_matrix.png` and show the heatmap popup. |
| `--interactive` | Open a window of the effective matrix with per-cell hover tooltips (source, target, weight, `(i, j)`); needs mplcursors and a GUI backend; writes no artifact. |
| `--no-popup` | With `--plot`: save the PNG without opening the GUI window. |
| `--cmap NAME` | Heatmap colormap; default `viridis`. |
| `--save-data` | Write `z_matrix.data.json` (per-pair weights, histogram, row/col norms, statistics). |
| `--stats` | Print the Z statistics to the terminal. |
| `--hist-bins INT` | Histogram bin count for `--save-data`; default `10`. |
| `--config-hash` | Always include the eight-character configuration hash in filenames. |
| `--no-sidecar` | Do not write `z_matrix.npz`; the JSON stays canonical and `load_z_matrix` still works. |
| `--strict` | Fail on any validation issue (JSON and NPZ writing). |
| `--dry-run` | Validate, print statistics and the summary box without writing anything. |
| `--log-level LEVEL` | Logging verbosity; default `INFO`. |

Exit status is `0` for success, `1` for a failed input or write, and `2` when no input
matches.

### Artifacts

| File | Contents |
|---|---|
| `z_matrix.json` | Canonical, self-sufficient: `provenance`, `config`, `neuron_order`, `pairs`, `matrix`, `matrix_symmetric`, `metadata`. |
| `z_matrix.npz` | Verified array cache: `matrix`, `matrix_symmetric`, `neuron_order`, `edge_rows`, `edge_cols`, `edge_weights`, `source_json_sha256`, `numpy_version`. |
| `z_matrix.png` | Heatmap (only with `--plot`). |
| `z_matrix.data.json` | Per-pair weights, histogram, norms and statistics (only with `--save-data`). |

A non-default matrix config inserts `.<config_hash8>` (`z_matrix.<config_hash8>.json`) and a
filtered input adds `.filtered`, so a variant run can never clobber the canonical artifact;
`--config-hash` forces the hash segment even for a default config.

## Phase 03 — spectral decomposition

Phase 03 extracts the latent functional modes of the Phase 02 `Z` matrix. It owns exactly two
decompositions and nothing else:

- **eigen** — a true eigen-decomposition of a *symmetric* matrix (`scipy.linalg.eigh`): real
  eigenvalues, orthonormal eigenvectors. Valid for `Z_sym = (Z + Z.T) / 2`, because a general
  directed `Z` has a complex spectrum.
- **svd** — a singular value decomposition of the *directed* matrix (`scipy.linalg.svd`,
  `gesdd`): non-negative singular values plus the two orthonormal loading bases `U` (source /
  sender side) and `V` (target / receiver side).

`--method auto` (the default) picks eigen when the selected source matrix is numerically
symmetric and SVD otherwise, so a default Phase 02 artifact decomposes with SVD and a
`--symmetric` one with eigen, with no extra flags. `--method eigen` on an asymmetric source is
a **hard error**.

```bash
python -m src.spectral.spectral_decomposition \
  -i data/processed/FB4Yaffect_FB45_999prePost_001_all/z_matrix.json \
  -o data/processed --stats --save-data
```

On the reference data this reports `SVD neurons=113 values=113 retained=21
sparsity-free top|v|=4.441773 cum@k=0.896063 config_hash=c5983254`, and logs that the directed
matrix has 4 numerical-null singular values (effective rank 109 of 113) plus one degenerate
spectral cluster of size 4.

Explained variance is defined **identically for both paths** as `value**2 / sum(value**2)` —
for SVD that is the classical `sigma**2 / sum(sigma**2)`, for a symmetric matrix
`lambda**2 / sum(lambda**2)`. That is what makes the two paths comparable and gives the exact
invariant `sum(sigma**2) == sum(lambda**2) == ||A||_F**2`.

### Input options

| Option | Default | Description |
|---|---:|---|
| `-i, --input PATH ...` | required | One or more `z_matrix.json` files or directories. Directories are searched recursively. |
| `-o, --outdir PATH` | `data/processed` | Output root; artifacts land in `<outdir>/<stem>/`. |
| `--glob PATTERN` | `z_matrix.json` | Glob used for directory inputs. |
| `--include-variants` | off | Also process `z_matrix.<config_hash8>.json` inputs. |

### Decomposition options

| Option | Default | Description |
|---|---:|---|
| `--method {auto,eigen,svd}` | `auto` | `auto` picks eigen for a symmetric source and SVD for a directed one. |
| `--source {effective,symmetric}` | `effective` | `effective` uses Phase 02's matrix (`Z_sym` in symmetric mode, else the directed `Z`); `symmetric` always uses `matrix_symmetric`. |
| `--k auto\|0\|N` | `auto` | Modes to retain: `auto` (heuristic median), `0`/`all` (every mode), or an integer. |
| `--rank-by {magnitude,value}` | `magnitude` | Rank modes by \|value\| or by the signed value. |
| `--sign-convention {max-abs-positive,none}` | `max-abs-positive` | Fixes the arbitrary eigenvector sign for byte-reproducible artifacts. |
| `--driver {evr,evd,ev,evx}` | `evr` | LAPACK driver for `scipy.linalg.eigh`. |
| `--residual-tol FLOAT` | `1e-09` | Relative reconstruction tolerance for a full (`k == N`) decomposition. |

Artifacts are byte-identical across runs: eigenvector signs are pinned by
`--sign-convention max-abs-positive`, the heuristics are a pure function of the spectrum, and
`created_utc` honours `SOURCE_DATE_EPOCH`.

### Dimensionality heuristics

All three estimators are advisory: they never drop a mode by themselves. Only `--k auto`
follows the recommendation, which is the **median of the enabled heuristic k values, clipped
to `[1, N]`** (the `heuristics.rule` string in the artifact says exactly that).

| Option | Default | Description |
|---|---:|---|
| `--variance-threshold FLOAT` | `0.9` | Cumulative explained-variance target. |
| `--elbow` / `--no-elbow` | on | Estimate k from the elbow of the variance curve. |
| `--elbow-curve {cumulative,scree}` | `cumulative` | Curve the elbow is detected on. |
| `--elbow-method {l-method,second-difference}` | `l-method` | Knee detector (self-contained, no `kneed` dependency). |
| `--spectral-gap` / `--no-spectral-gap` | on | Estimate k from the largest leading spectral gap. |
| `--gap-window INT` | `25` | Leading components searched for the gap. |
| `--gap-metric {ratio,gap}` | `ratio` | Spectral-gap criterion. |

On the reference spectrum the estimates are 22 (variance), 21 (elbow) and 1 (spectral gap), so
`recommended_k = 21`. The gap search is deliberately restricted to the leading `gap_window`
components: an unrestricted `argmax` lands on the numerical-null tail (it returns `k = 109`
for the reference spectrum, where four singular values are ~1e-17 apart), which is a
measurement artefact rather than a mode boundary.

### Output options

| Option | Description |
|---|---|
| `--config-hash` | Always include `<config_hash8>` in the artifact filenames. |
| `--no-sidecar` | Do not write `eigen.npz`; the JSON stays canonical and `load_spectrum` still works. |
| `--plot` | Write `eigen.png` (scree / cumulative variance / spectrum) and show its popup. |
| `--no-popup` | With `--plot`: save the PNG without opening the GUI window. |
| `--cmap NAME` | Plot colormap; default `viridis`. |
| `--plot-modes INT` | Single-mode heatmap panels in `eigen.modes.png`, `0` disables; default `4`. |
| `--save-data` | Write `eigen.data.json` (per-mode loading stats, residuals, energy shares). |
| `--stats` | Print the spectral statistics to the terminal. |

Global options: `--strict`, `--dry-run`, `--log-level LEVEL` (default `INFO`). Exit status is
`0` for success, `1` when any input failed validation/decomposition or an artifact could not be
written, and `2` when no input file matched.

### Artifacts

| File | Contents |
|---|---|
| `eigen.json` | Canonical: `provenance`, `config`, `neuron_order`, `values` (all N ranked entries), `modes` (retained loading vectors), `heuristics`, `metadata`. |
| `eigen.npz` | Verified array cache: `values`, `loadings_left`, `loadings_right`, `explained_variance_ratio`, `rank_indices`, `neuron_order`, `source_json_sha256`, `numpy_version`. |
| `eigen.png` | Scree + cumulative variance + spectrum figure (only with `--plot`). |
| `eigen.modes.png` | Loading-matrix and per-mode contribution heatmaps (only with `--plot --plot-modes > 0`). |
| `eigen.data.json` | Per-mode loading statistics, residuals and energy shares (only with `--save-data`). |

The artifact stem **inherits the Phase 02 variant suffix** (`z_matrix.json` → `eigen.json`;
`z_matrix.f8652585.json` → `eigen.f8652585.json`) and adds `.<config_hash8>` for any non-default
Phase 03 config, so a variant run can never clobber the canonical `eigen.json`. `values` always
carries **every** mode (all `N`), while `modes` carries the retained loading vectors (`k`), so
Phase 04 always has a ready `(N x k)` loading matrix.

### Reference numbers

With the defaults on the canonical reference dataset (SVD of the directed `Z`), the expected
output is:

| Quantity | Value |
|---|---:|
| Neurons / spectrum values / modes retained | `113 / 113 / 21` |
| Resolved method / source | `svd / effective` |
| Heuristic k: variance / elbow / spectral gap | `22 / 21 / 1` (`recommended_k = 21`) |
| Explained variance top-1 | `0.30782283556009055` |
| Cumulative variance at k | `0.8960630436858558` |
| Frobenius norm / `sum(value²)` | `8.005821952321897 / 64.09318513227922` |
| Participation ratio | `35.6323231094758` |
| Reconstruction error (relative, retained modes) | `0.3223925500289118` |
| Orthogonality error | `1.7763568394002505e-15` |
| Max mode residual | `1.887379141862766e-15` |
| Numerical rank (SVD only) / condition number | `109 / 409126.97892414214` |
| Degenerate clusters | `1` cluster of size `4` |
| `config_hash` | `c5983254` |

The `sum(value²) == frobenius_norm**2` identity holds exactly here
(`8.005821952321897² = 64.09318513227922`), and the orthogonality and per-mode residuals are at
machine precision — the checks Phase 03 reports as `orthogonality_error` and `max_mode_residual`.

## Input requirements

The motif command consumes an `eigen.json` file produced by the Phase 03 spectral
decomposition command (see [Phase 03 — spectral decomposition](#phase-03--spectral-decomposition)),
which in turn consumes the Phase 02 `z_matrix.json`. It must contain:

- `neuron_order`: the ordered neuron IDs used as matrix rows;
- `values`: the complete ranked spectrum;
- `modes`: retained mode records with `left` and `right` loading vectors;
- decomposition configuration and metadata.

The loading vectors must have one row per entry in `neuron_order`, and all numeric values
used by the analysis must be finite. A sibling `parsed_graph.json` is used automatically
when present to add `cent`, `out_degree`, and `in_degree`. An optional anatomy JSON file
can override the region inferred from neuron IDs. `eigen.data.json`, PNG files, and CSV
files are not valid motif inputs.

## Quick Start

For the canonical reference input:

```bash
python -m src.clustering.functional_motifs \
  -i eigen.json -o data/processed --stats --save-data
```

This assumes `eigen.json` already exists. To produce the full chain from the raw Graphviz
file, run the four commands in [End-to-end (Phases 01 → 04)](#end-to-end-phases-01--04).

The command writes `motifs.json`, `motifs.npz`, the optional `motifs.data.json` report and
the `motifs.pathway.graphml` pathway graph, and prints the layer statistics.

For an input at `data/processed/sample/eigen.json`, outputs are placed in
`data/processed/sample/`.

## Analysis layers

### Motif extraction

Participation is computed from left (`L`) and right (`R`) loadings:

| Mode | Participation |
|---|---|
| `left` | `abs(L)` |
| `right` | `abs(R)` |
| `max` | `max(abs(L), abs(R))` |
| `rms` (default) | `sqrt((L² + R²) / 2)` |

Membership is `P[i,m] >= t_m`. The default threshold is relative to each mode's maximum:
`t_m = 0.25 * max_i(P[i,m])`. Each member also records signed participation, polarity,
dominant axis, region, and rank. A completely zero participation row is isolated and is
never assigned to a motif.

### Cross-mode tracking

For every pair of motifs with shared members, the pipeline records shared member IDs and
count, Jaccard overlap, signed polarity agreement, and a `stable`, `flipped`, `composite`,
or `weak` classification. Only stable and flipped links merge modes into families.
Composite and weak links remain available for downstream analysis but do not collapse
unrelated modes.

### Functional neuron grouping

Grouping creates a total partition of the neurons, including `G00` for background rows.
The default `motif` mode assigns each nonzero row to its strongest motif. `loadings` uses
agglomerative clustering on concatenated left/right loadings, `hybrid` starts with motif
assignments and merges similar groups when needed, and `none` leaves the group block
neutral. Group records include members, size, dominant mode, region composition, centroid,
coherence, and background/singleton flags.

### Pathway graph

The pathway layer reduces the network to a directed graph whose nodes are the functional
groups and whose edges are signed group-to-group contributions aggregated from the
per-mode outer products:

```text
w          = mode weights (rule: evr | energy | uniform | value | abs_value, Σ|w| = 1)
OP_m[i,j]  = value_m · U[i,m] · V[j,m]
W[A,B]     = Σ_m w_m · Σ_{i∈A} Σ_{j∈B} OP_m[i,j]        # --pathway-source mode
           = Σ_{i∈A} Σ_{j∈B} Z[i,j]                      # --pathway-source matrix
           = mode + matrix                               # --pathway-source both
```

`--pathway-weight-rule` then transforms `W` into a filter weight (used for the threshold and the
top-N ranking) and a visualisation weight (the stored edge `weight`):

| Rule | Filter weight | Visualisation weight | Needs Phase 02 `Z`? |
|---|---|---|---|
| `signed` (default) | `W` | `W` | inherits `--pathway-source` |
| `abs` | `\|W\|` | `W` | inherits |
| `positive` | `max(W, 0)` | `W` | inherits |
| `negative` | `min(W, 0)` | `W` | yes (via the source) |
| `mode-only` | `W_mode` | `W_mode` | no |
| `matrix-only` | `W_matrix` | `W_matrix` | yes |
| `hybrid` | `α·W_mode + (1−α)·W_matrix` | same | yes |

Any rule other than `signed` **overrides** `--pathway-source` (an informational log line records
it), and the effective choice is written to `pathway.source` and to the GraphML graph element.
**`abs` is mathematically a no-op** on the kept edge set, because the threshold already uses
`|W|`; it is provided for explicitness and for the ranking magnitude. `positive`/`negative`
threshold against the strongest *surviving* contribution, so they are not subsets of `signed`.

`--pathway-polarity-rule` sets the edge `polarity` (and therefore the GraphML `edge_color`):

| Rule | Polarity |
|---|---|
| `sign` (default) | `sign(W_viz)` |
| `pre_z` | `sign(Σ_{i∈A} Σ_m P̃[i,m])` — the source group's signed participation |
| `post_z` | `sign(Σ_{j∈B} Σ_m P̃[j,m])` — the target group's signed participation |
| `delta` | `sign(W_mode − W_matrix)` (needs the Phase 02 matrix) |

`P̃` is the **signed** participation (the participation matrix carries no sign), so `pre_z`/`post_z`
are group-level rules: an edge inherits its source's (resp. target's) polarity, and a whole
row/column of the graph shares one colour.

Edges are kept when `|filter weight| >= --pathway-edge-threshold × abs_max` (the threshold is a
**fraction of the strongest contribution**, so the stored weights stay on the Phase 02
scale), then at most `--pathway-top-edges` are kept per source group. `--no-intra` drops
self-edges. Each edge records its weight, magnitude, polarity, intra flag, contributing
modes and the top five per-mode contributions; each node records its group metadata and its
strongest signed-participation modes.

The graph is exported with **NetworkX** to `motifs.pathway.graphml` for interactive
exploration in yEd (custom layouts, recoloring, metadata inspection, SVG/PDF export). Node
and edge attributes carry the full metadata; every edge also carries a human-readable
`label` (for example `G04 → G01: -2.3453`) and a yFiles `edgegraphics` style block that
maps `abs_weight` to line width and `polarity` to colour, and every node carries a yFiles
`nodegraphics` block whose multi-line label lists the group ID and its region
composition (each `cell_type (count)`), with a role-based fill, border and shape, so both
weights and node identities are visible on import.
The graph element records `n_nodes`, `n_edges`, `abs_max`, `weight_normalization`, `edge_style`,
`pathway_source`, `pathway_weight_rule` (the *mode* rule), `pathway_unified_weight_rule`,
`pathway_polarity_rule`, `pathway_hybrid_alpha` (hybrid only), `threshold` and `topN`. Use
`--no-graphml` to skip the artifact.

`--pathway-source matrix` and `both` enrich the contributions with the raw Phase 02
`z_matrix[.<variant>].json` sibling (`z_contribution` on every GraphML edge); a missing or
mismatched matrix artifact is an error, because the requested source cannot be honoured.

With the defaults on the reference dataset the pathway has 22 nodes and 39 edges,
`abs_max = 2.345300`, 0 positive / 39 negative edges, 7 intra / 32 cross edges and
`weight_concentration = 0.055842`. Every kept edge is negative at the defaults — a direct
consequence of Phase 02's documented negative-weight bias (77 % of unified weights are
negative).

### Pathway ranking (S-score)

Comparing many runs by eye does not scale, so `src/clustering/motif_analysis.py` reduces every
pathway artifact of a run directory to a single scalar S-score:

```text
S = w_B · B + w_H · H + w_D · D − w_C · C          # all weights default to 1
```

| Component | Definition | Meaning |
|---|---|---|
| `B` polarity balance | `1 − \|n_pos − n_neg\| / n_edges` | 0 = one sign only, 1 = perfectly balanced |
| `H` polarity entropy | `−Σ_s p_s · ln p_s`, `s ∈ {−1, 0, +1}` | 0 = one polarity class, max `ln 3 ≈ 1.0986` |
| `D` mode–matrix disagreement | `#(sign(W_mode) ≠ sign(W_matrix)) / n_edges` | 0 = mode and matrix agree everywhere |
| `C` concentration | Phase 04D's `pathway.weight_concentration` | lower = more distributed influence |

A component that is not defined for a run is reported as `null`, its term is **dropped** from
`S` (never replaced by zero), and the row records why in `d_unavailable_reason`:

| `pathway_weight_rule` | `pathway.source` | `D` |
|---|---|---|
| `signed`/`abs`/`positive`/`negative` | `mode` | `null` (`mode-only: no matrix contribution`) |
| `signed`/`abs`/`positive`/`negative` | `both` | `sign(W − W_matrix)` vs `sign(W_matrix)` |
| `mode-only` | `mode` | `null` |
| `matrix-only` | `matrix` | `null` (`matrix-only: no mode contribution stored`) |
| `hybrid`, `α > 0` | `hybrid` | `sign((W − (1−α)·W_matrix)/α)` vs `sign(W_matrix)` |
| `hybrid`, `α = 0` | `matrix` | `null` |

`W_matrix` is rebuilt exactly as 04D builds it (`Σ_{i∈A} Σ_{j∈B} Z[i,j]`) from the sibling
Phase 02 `z_matrix[.<variant>].json`; a missing sibling matrix is a **warning** that leaves `D`
undefined (so the other three components still score the row), while a matrix that exists but
does not match the artifact's neuron order is an **error**. An edge-free pathway (for example
`--grouping none`) receives no score at all.

`S` is not normalised: it is unbounded above and **negative on the canonical reference run**,
because that pathway is entirely negative (`B = H = 0`, so `S = −C = −0.055842`). That is the
expected consequence of the definition, not a defect — compare scores only at equal weights.

The scorer is read-only: it never rewrites `motifs.json`, `motifs.npz`, `motifs.data.json` or
`motifs.pathway.graphml`, it never touches a Phase 01–03 artifact, and it does not change the
Phase 04 `config_hash`. It writes `motif_analysis_summary.json` into the same run directory
(plus `motif_analysis_summary.csv` **only** with `--csv` — this is the single, opt-in exception
to the project's no-CSV rule).

```bash
# rank every motif artifact of one run directory
python -m src.clustering.motif_analysis -i data/processed/FB4Yaffect_FB45_999prePost_001_all --stats

# a processed tree (recursive) with an explicit weight profile, writing the CSV too
python -m src.clustering.motif_analysis -i data/processed --w-balance 2 --w-concentration 0.5 --csv

# also score the motifs.data.json duplicates (skipped by default) and write nothing
python -m src.clustering.motif_analysis -i outdir/<stem> --include-data --dry-run
```

Options: `-i/--input` (repeatable, a directory or a single artifact), `--include-data`,
`--w-balance`, `--w-entropy`, `--w-disagreement`, `--w-concentration`, `--csv`, `--stats`,
`--dry-run`, `--strict`, `--log-level`. Exit codes are `0` success, `1` a failed artifact
(including a strict-mode warning), `2` no motif artifact matched.

The terminal output is a ranking table (always) plus, with `--stats`, the S-score statistics
block:

```text
Phase 04B -- S-score statistics
  directory           : data/processed/FB4Yaffect_FB45_999prePost_001_all
  artifacts scored    : 1 of 1 (skipped 0)
  S max / min / mean  : -0.055842 / -0.055842 / -0.055842
  best                : motifs.json
  weights             : B 1 / H 1 / D 1 / -C 1  (score_hash 7835a30e)

Phase 04B -- pathway ranking (S descending)
rank  artifact                           edges         B         H         D         C          S
-------------------------------------------------------------------------------------------------
   1  motifs.json                           39  0.000000  0.000000       n/a  0.055842  -0.055842
```

The summary JSON contains `provenance` (phase, scorer version, source directory, artifact
counts, `created_utc`), `scorer_config` (the four weights, the definition, `score_hash`),
`summary` (counts, `s_max`/`s_min`/`s_mean`, best/worst artifact), `rankings` (one record per
artifact, sorted by `S` descending with ties broken on the artifact name) and `metadata`
(issues with severities). It honours `SOURCE_DATE_EPOCH`, so repeated runs are byte-identical.

## Full CLI reference

```text
python -m src.clustering.functional_motifs \
  -i PATH [PATH ...] -o OUTDIR [options]
```

### Motif extraction options

| Option | Default | Description |
|---|---:|---|
| `-i, --input PATH ...` | required | One or more `eigen.json` files or directories. Directories are searched recursively. |
| `--glob PATTERN` | `eigen.json` | Pattern used for directory inputs. |
| `--include-variants` | off | Also process `eigen.<config_hash8>.json` inputs. |
| `--anatomy PATH` | none | JSON region map or neuron-record file; overrides inferred regions. |
| `--participation {left,right,max,rms}` | `rms` | Combines the two loading axes. |
| `--threshold-method {relative,absolute,quantile,participation}` | `relative` | Selects the per-mode threshold rule. |
| `--relative-threshold FLOAT` | `0.25` | Fraction of each mode's maximum. |
| `--absolute-threshold FLOAT` | `0.05` | Constant threshold for `absolute`. |
| `--quantile FLOAT` | `0.8` | Per-mode quantile for `quantile`. |
| `--participation-threshold FLOAT` | `0.1` | Constant threshold for `participation`. |
| `--min-members INT` | `3` | Minimum motif size; tops up from highest participation. |
| `--max-members INT` | `0` | Maximum motif size; `0` means uncapped. |

### Tracking options

| Option | Default | Description |
|---|---:|---|
| `--family-jaccard FLOAT` | `0.2` | Minimum Jaccard for a family-eligible link. |
| `--family-polarity FLOAT` | `0.5` | Signed agreement required for stable/flipped classification. |
| `--link-min-jaccard FLOAT` | `0.1` | Links below this overlap are classified as weak. |

### Grouping options

| Option | Default | Description |
|---|---:|---|
| `--grouping {motif,loadings,hybrid,family, none}` | `motif` | Grouping algorithm. |
| `--polarity-split` | off | Split a group by seed-mode polarity when the minority is large enough. |
| `--polarity-min-members INT` | `3` | Minimum minority size for a polarity split. |
| `--max-group-size INT` | `12` | Size cap that can trigger deterministic merging. |
| `--n-groups N\|auto` | `auto` | Cluster count for loading grouping; `auto` resolves to retained mode count. |
| `--linkage {ward,complete,average,single}` | `average` | Agglomerative linkage. |
| `--affinity {euclidean,cosine,manhattan}` | `cosine` | Loading-space distance metric. |
| `--merge-threshold FLOAT` | `0.9` | Minimum centroid cosine for hybrid merging. |

### Pathway graph options

| Option | Default | Description |
|---|---:|---|
| `--pathway-source {mode,matrix,both}` | `mode` | Per-mode outer products, the raw Phase 02 matrix, or both. |
| `--pathway-weight {evr,energy,uniform,value,abs_value}` | `evr` | Mode weighting rule (`evr` and `energy` are equivalent). Alias: `--pathway-mode-weights`. |
| `--pathway-weight-rule {signed,abs,positive,negative,mode-only,matrix-only,hybrid}` | `signed` | Transform of the aggregated contribution. Any rule other than `signed` overrides `--pathway-source`. |
| `--pathway-polarity-rule {sign,post_z,pre_z,delta}` | `sign` | Edge polarity (and GraphML colour). `pre_z`/`post_z` are group-level; `delta` needs the Phase 02 matrix. |
| `--pathway-hybrid-alpha FLOAT` | `0.5` | Blend weight of `W_mode` for `--pathway-weight-rule hybrid`. |
| `--pathway-edge-threshold FLOAT` | `0.1` | Minimum edge weight as a fraction of `abs_max`. |
| `--pathway-top-edges INT` | `5` | Strongest edges kept per source group. |
| `--no-intra` | off | Exclude intra-group (self) edges. |
| `--graphml` / `--no-graphml` | on | Write `motifs.pathway.graphml` (NetworkX). |

### Global and output options

| Option | Description |
|---|---|
| `-o, --outdir PATH` | Output root; default `data/processed`. |
| `--config-hash` | Always include the eight-character configuration hash in filenames. |
| `--no-sidecar` | Do not write `motifs.npz`; JSON remains complete and canonical. |
| `--save-data` | Write the expanded per-neuron `motifs.data.json` report. |
| `--stats` | Print motif, tracking, and grouping statistics. |
| `--log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}` | Set logging verbosity; default `INFO`. |

### Batch options

Pass multiple paths after `-i`, or pass a directory:

```bash
python -m src.clustering.functional_motifs \
  -i data/processed --glob eigen.json --include-variants \
  -o data/processed --no-sidecar --strict
```

Each resolved input is processed independently and deterministically. Variant inputs are
excluded unless `--include-variants` is supplied; motif outputs inherit the input variant
suffix.

### Dry-run and validation options

| Option | Description |
|---|---|
| `--dry-run` | Resolve, analyze, validate, and report without writing artifacts. |
| `--strict` | Treat validation warnings as failures. |

Exit status is `0` for success, `1` for validation or write failure, and `2` when no input
matches.

## Full pipeline examples

### End-to-end (Phases 01 → 04)

The complete chain from the raw Graphviz file to the pathway graph. The normal route is
`python run_pipeline.py --config <config>.json` (see [Pipeline overview](#pipeline-overview));
the manual commands below are the same four stages run by hand, each reading the previous
stage's artifact from the same
`data/processed/FB4Yaffect_FB45_999prePost_001_all/` directory.

```bash
# Phase 01 -- parse the raw Graphviz file into parsed_graph.json
python -m src.parsing.parse_graphviz \
  -i data/raw_dot/FB4Yaffect_FB45_999prePost_001_all.gv \
  -o data/processed

# Phase 02 -- build the unified-weight square matrix Z (required: Phase 03 only loads it)
python -m src.matrices.build_square_matrix \
  -i data/processed/FB4Yaffect_FB45_999prePost_001_all/parsed_graph.json \
  -o data/processed --stats

# Phase 03 -- eigen/SVD decomposition of Z into per-mode loadings
python -m src.spectral.spectral_decomposition \
  -i data/processed/FB4Yaffect_FB45_999prePost_001_all/z_matrix.json \
  -o data/processed --stats

# Phase 04 -- motifs, families, groups and the GraphML pathway graph
python -m src.clustering.functional_motifs \
  -i data/processed/FB4Yaffect_FB45_999prePost_001_all/eigen.json \
  -o data/processed --stats --save-data
```

`--plot` and `--interactive` are the only flags that open a GUI window; on a headless machine
add `--no-popup` (Phase 02/03) or simply omit them. Phases 01–03 write no CSV.

The whole tree in one pass — Phase 01/02 glob directories (non-recursively and recursively
respectively) while Phase 03/04 search recursively for their own artifact names, so passing
the processed root never re-consumes a downstream output:

```bash
python -m src.parsing.parse_graphviz -i data/raw_dot -o data/processed
python -m src.matrices.build_square_matrix -i data/processed -o data/processed
python -m src.spectral.spectral_decomposition -i data/processed -o data/processed
python -m src.clustering.functional_motifs -i data/processed -o data/processed
```

### Default pipeline

```bash
python -m src.clustering.functional_motifs \
  -i data/processed/FB4Yaffect_FB45_999prePost_001_all/eigen.json \
  -o data/processed --stats --save-data
```

### Custom motif thresholds

```bash
python -m src.clustering.functional_motifs \
  -i eigen.json -o data/processed \
  --participation rms --threshold-method absolute \
  --absolute-threshold 0.10 --min-members 5 --max-members 40 \
  --config-hash --stats
```

### Custom tracking thresholds

```bash
python -m src.clustering.functional_motifs \
  -i eigen.json -o data/processed \
  --family-jaccard 0.35 --family-polarity 0.75 \
  --link-min-jaccard 0.15 --config-hash --stats
```

Use `--config-hash` whenever changing tracking or grouping settings to make the output
filename unambiguous and prevent accidental replacement of the canonical artifact.

### Loading clustering

```bash
python -m src.clustering.functional_motifs \
  -i eigen.json -o data/processed \
  --grouping loadings --n-groups 12 \
  --linkage average --affinity cosine --config-hash --save-data
```

The reference data has low within-group loading coherence, so loading clustering should
normally use an explicit `--n-groups` rather than relying on `auto`.

### Hybrid grouping and polarity splitting

```bash
python -m src.clustering.functional_motifs \
  -i eigen.json -o data/processed \
  --grouping hybrid --merge-threshold 0.85 --max-group-size 10 \
  --polarity-split --polarity-min-members 3 \
  --config-hash --stats
```

### Pathway graph

```bash
# default pathway: mode contributions, evr weights, threshold 0.1 x abs_max, top 5 per source
python -m src.clustering.functional_motifs \
  -i data/processed/FB4Yaffect_FB45_999prePost_001_all/eigen.json \
  -o data/processed --stats

# cross-group edges only, stricter threshold, JSON + GraphML
python -m src.clustering.functional_motifs \
  -i eigen.json -o data/processed \
  --no-intra --pathway-edge-threshold 0.25 --pathway-top-edges 3 --stats

# configurable unified weight: 60/40 mode-matrix blend with a delta polarity (needs z_matrix.json)
python -m src.clustering.functional_motifs \
  -i eigen.json -o data/processed \
  --pathway-weight-rule hybrid --pathway-hybrid-alpha 0.6 \
  --pathway-polarity-rule delta --stats

# only the negative contributions, coloured by the receiver group's polarity
python -m src.clustering.functional_motifs \
  -i eigen.json -o data/processed \
  --pathway-weight-rule negative --pathway-polarity-rule post_z --stats

# enrich the contributions with the raw Phase 02 matrix (needs z_matrix.json next to eigen.json)
python -m src.clustering.functional_motifs \
  -i data/processed/<stem>/eigen.json -o data/processed \
  --pathway-source both --config-hash --stats

# JSON and NPZ only (no GraphML)
python -m src.clustering.functional_motifs \
  -i eigen.json -o data/processed --no-graphml --no-sidecar
```

### Batch processing

```bash
python -m src.clustering.functional_motifs \
  -i data/processed -o data/processed \
  --glob eigen.json --include-variants --strict --save-data
```

### Dry-run validation

```bash
python -m src.clustering.functional_motifs \
  -i eigen.json -o data/processed --dry-run --stats --strict
```

### The Whole Enchilada!

```bash
python -m src.clustering.functional_motifs \
  -i data/processed/FB4Yaffect_FB45_999prePost_001_all/eigen.json  \
  -o outdir \
  \
  --participation rms \
  --threshold-method relative \
  --relative-threshold 0.25 \
  --absolute-threshold 0.05 \
  --quantile 0.8 \
  --participation-threshold 0.1 \
  --min-members 3 \
  --max-members 40 \
  \
  --family-jaccard 0.2 \
  --family-polarity 0.5 \
  --link-min-jaccard 0.1 \
  \
  --grouping motif \
  --polarity-split \
  --polarity-min-members 3 \
  --max-group-size 12 \
  --n-groups auto \
  --linkage average \
  --affinity cosine \
  --merge-threshold 0.9 \
  \
  --pathway-source mode \
  --pathway-weight evr \
  --pathway-weight-rule signed \
  --pathway-polarity-rule sign \
  --pathway-hybrid-alpha 0.5 \
  --pathway-edge-threshold 0.1 \
  --pathway-top-edges 5 \
  --no-intra \
  --graphml \
  \
  --save-data \
  --stats \
  --config-hash
```


## Artifact description

Artifacts are written under `<outdir>/<input-stem>/`. For a variant or hashed run, the
variant/hash segment is retained in the filename.

### `motifs.json`

The canonical, self-contained artifact contains provenance, the complete hashed config,
`neuron_order`, motif records, links, families, groups, pathway placeholders, and metadata.
Motif records include mode/value fields, threshold, membership, signed participation,
sender/receiver members, strength, variance share, polarity counts, and region composition.

Link records contain `source_mode`, `target_mode`, labels, shared members, `n_shared`,
`jaccard`, `polarity_agreement`, and `classification`. Family records contain family ID,
modes, merged members, polarity, and per-mode occurrences.

Group records contain:

```text
group_id, label, members, n_members, size, dominant_mode,
region_composition, cent_mean, coherence, is_background, is_singleton
```

The group list is a total partition when grouping is active. `G00` is the background group;
singleton groups are flagged explicitly. The `pathway` object holds the 04D group-to-group
graph: `nodes` (every group), `edges` (the filtered signed contributions), `n_nodes`,
`n_edges`, `weight`, `source`, `edge_threshold`, `top_edges`, `intra`, `abs_max`,
`n_positive`, `n_negative`, `n_intra`, `n_cross`, `weight_concentration` and `weights`.

### `motifs.npz`

Unless `--no-sidecar` is used, the verified sidecar contains **24 arrays** for an active
grouping run:

| Array | Shape | Meaning |
|---|---:|---|
| `stage` | `(1,)` | Writer stage marker. |
| `participation` | `(N,k)` | Non-negative participation matrix. |
| `membership` | `(N,k)` | Binary motif membership. |
| `loadings_left`, `loadings_right` | `(N,k)` | Original loading bases. |
| `values` | `(N,)` | Complete ranked spectrum. |
| `retained_values`, `abs_retained_values` | `(k,)` | Retained values and magnitudes. |
| `explained_variance_ratio` | `(N,)` | Ranked explained variance. |
| `thresholds` | `(k,)` | Effective motif thresholds. |
| `motif_strength_l1`, `motif_strength_energy` | `(k,)` | Motif strength summaries. |
| `family_of_mode` | `(k,)` | Family index for each mode. |
| `link_jaccard`, `link_polarity` | `(k,k)` | Symmetric link matrices with unit diagonal. |
| `neuron_order` | `(N,)` | Row order. |
| `source_json_sha256` | `(1,)` | Digest of the canonical JSON. |
| `numpy_version` | `(1,)` | NumPy writer version. |
| `group_labels` | `(N,)` | Group index for each neuron. |
| `group_centroids` | `(G,k)` | Mean unsigned participation per group. |
| `group_sizes` | `(G,)` | Group member counts. |
| `mode_outer_products` | `(k,N,N)` | Rank-1 `value_m · u_m v_mᵀ` per mode. |
| `pathway_adjacency`, `pathway_adjacency_abs` | `(G,G)` | Filtered signed pathway adjacency and its magnitude. |

The three 04D arrays: `mode_outer_products` is always written; the two adjacency arrays are
written only when the pathway layer runs (i.e. grouping is active). The sidecar is derived
from the JSON digest, read with `allow_pickle=False`, and ignored when stale or tampered;
the JSON remains authoritative.

### `motifs.data.json`

Written with `--save-data`, this expanded report contains the same motifs, links, families,
groups, pathway block, provenance, config, metadata, and a `neurons` table. Each neuron row
contains ID, index, region, centrality/degrees when available, recurrence, maximum and mean
participation, dominant mode, group ID, and the full participation row.

### `motifs.pathway.graphml`

The pathway graph is exported with NetworkX for interactive exploration in yEd. Node
attributes: `group_id`, `label`, `size`, `dominant_mode`, `region_composition` (JSON),
`centroid` (JSON), `coherence`, `is_background`, `is_singleton`, `is_parameters`. Edge attributes:
`source_group`, `target_group`, `label`, `weight`, `abs_weight`, `polarity`,
`contribution_by_mode` (JSON), `threshold_flag`, `topN_flag`, `intra_flag`, `weight_ratio`,
`edge_width`, `edge_color` and, with `--pathway-source matrix|both`, `z_contribution`.

Each edge also carries a yFiles `edgegraphics` visual-properties block:

- the `label` text (for example `G04 → G01: -2.3453`) is rendered as the edge label;
- the line width ranges from `1.0` to `5.0` as `1.0 + 4.0 × abs_weight / abs_max`;
- negative edges are red (`#C62828`), positive edges blue (`#1565C0`), zero-polarity edges
  gray (`#757575`), with matching arrows.

Each node also carries a yFiles `nodegraphics` block (`<y:ShapeNode>`). Its
`<y:NodeLabel>` is **multi-line**: the first line is the node's `label` (the group ID), and
each following line is one `cell_type (count)` entry of the node's `region_composition`,
ordered by descending count then cell type, for example:

```text
G14
hDeltaA (3)
FB4Z (1)
```

A group with an empty composition keeps a single-line label. The fill, border and shape are
chosen by role:

| Role | Fill | Border | Shape |
|---|---|---|---|
| parameters (`is_parameters`) | `#FFFDE7` | `#F9A825` | `roundrectangle` |
| background (`is_background`) | `#EEEEEE` | `#9E9E9E` | `rectangle` |
| singleton (`is_singleton`) | `#FFF3E0` | `#EF6C00` | `ellipse` |
| default | `#E8EEF7` | `#37474F` | `roundrectangle` |

The node realizer's `<y:Geometry>` is **auto-sized from the label text** and placed on a
deterministic grid (a placeholder that yEd's own layouts replace on import). The box is

```text
width  = max(80, longest_line_chars × 7  + 2 × 10)
height = max(30, line_count × 12 × 1.2   + 2 × 7)
```

so a single-line label keeps the legacy `80 × 30` box while multi-line or long labels grow
instead of overflowing. The grid step tracks the largest box in the diagram, so nodes cannot
overlap. The sizing is a pure function of the label text (no font metrics), keeping the export
byte-identical under a fixed `SOURCE_DATE_EPOCH`.

When the CLI is used (`python -m src.clustering.functional_motifs`), the document also
carries one extra **informational node** whose multi-line label records every CLI option and
the effective value used for the run. Its node id is `__parameters_used__`, its first line is
the title `parameters used`, and each following line is one `--flag: value` pair:

```text
parameters used
--input: data/processed/<stem>/eigen.json
--outdir: data/processed
--participation: rms
--grouping: hybrid
--intra: True
...
```

The node is never connected to another node (zero in/out edges) and is excluded from the
recorded `n_nodes` / `n_edges`, so it can be dragged into place with a layout editor without
affecting the pathway. Its `is_parameters` role gives it the distinct amber fill above.
Library callers opt in through the `cli_parameters` argument of `write_graphml_pathway`.

The graph element records `n_nodes`, `n_edges`, `abs_max`, `weight_normalization`,
`edge_style` (the width formula and colour palette), `pathway_source`, `pathway_weight_rule`
(the *mode* weighting rule), `pathway_unified_weight_rule`, `pathway_polarity_rule`,
`pathway_hybrid_alpha` (only for `hybrid`), `threshold` and `topN`. Attributes that do not apply
(a background group's dominant mode, a
singleton's coherence, `z_contribution` for mode-only contributions) are omitted rather than
emitted as null. These GraphML-only fields never enter the JSON payload, the NPZ arrays or
the configuration hash.

## Reference numbers

With default settings on the canonical reference dataset (`rms`, relative threshold
`0.25`, motif grouping), the expected output is:

| Quantity | Value |
|---|---:|
| Neurons / retained modes / motifs | `113 / 21 / 21` |
| Total motif memberships | `623` |
| Minimum / median / maximum / mean motif size | `11 / 23 / 60 / 29.666667` |
| Unique members / neurons in no motif | `107 / 6` |
| Membership density | `0.26253687315634217` |
| Recurrence ≥1 / ≥2 / ≥5 / maximum | `107 / 99 / 70 / 13` |
| Derived regions | `31` |
| Cross-mode links | `187` |
| Stable / flipped / composite / weak links | `1 / 2 / 133 / 51` |
| Families / multi-mode families | `18 / 3` |
| Functional groups | `22` |
| Background groups | `1` |
| Non-background singleton groups | `3` |
| Largest / smallest / mean group size | `10 / 1 / 5.136364` |
| Group coherence min / max / mean | `-0.155531 / 0.876450 / 0.147827` |
| Pathway nodes / edges | `22 / 39` |
| Pathway `abs_max` / smallest kept \|edge\| | `2.345300 / 0.235975` |
| Pathway positive / negative edges | `0 / 39` |
| Pathway intra / cross edges | `7 / 32` |
| Pathway `weight_concentration` | `0.055842` |
| Pathway edges at threshold only (0.05/0.1/0.2/0.25 × `abs_max`) | `91 / 46 / 17 / 14` |

The reference non-background group sizes are:

```text
10, 10, 9, 7, 7, 7, 7, 7, 6, 6, 5, 5, 5, 4, 4, 4, 4, 2, 1, 1, 1
```

The isolated background neuron is `DNa03_R_1`. Representative group compositions include
`G01 ≈ FB4K/hDeltaA`, `G02 ≈ FB4E/hDeltaI`, and `G03 ≈ FB5O/R/S/U/hDeltaH`.
Group coherence is the mean pairwise cosine of signed participation rows; singleton and
background coherence are null.

Set `SOURCE_DATE_EPOCH` to make timestamps deterministic. With the same input, options,
software versions, and epoch, the JSON, NPZ and GraphML outputs are byte-identical.

## Advanced usage

### Threshold tuning

Relative thresholds preserve a comparable fraction of each mode's strongest participants.
Absolute and participation thresholds are useful when amplitudes are on a calibrated scale;
quantiles control the fraction retained per mode. `--min-members` and `--max-members` apply
after thresholding and use deterministic participation ordering.

### Jaccard and polarity math

For motif member sets `A` and `B`:

```text
jaccard(A,B) = |A ∩ B| / |A ∪ B|
polarity_agreement = (same_polarity - opposite_polarity) / |A ∩ B|
```

The thresholds are inclusive for stable/flipped family links. A link below
`--link-min-jaccard` is weak; strong overlap with positive agreement is stable, strong
overlap with negative agreement is flipped, and all other reported links are composite.

### Group coherence

For signed participation rows `S_i = polarity_i * P_i`, coherence is the mean cosine over
the strict upper triangle of all member pairs. It is undefined for groups with fewer than
two members. This measures signed functional agreement, not anatomical similarity.

### Clustering modes and zero vectors

`motif` is deterministic and NumPy-only. `loadings` uses scikit-learn agglomerative
clustering on `[left | right]`; `hybrid` performs deterministic centroid-based merging;
`none` emits no group arrays. All-zero vectors are removed before scikit-learn runs and
reattached to `G00`, preventing undefined cosine distances and preserving the total
partition invariant.

### Determinism and config hashing

Member ties are broken by neuron index, family components by their lowest mode, and group
labels by size and raw cluster label. `--config-hash` adds the first eight characters of
the complete analysis configuration to filenames. Presentation choices such as statistics,
save-data, and sidecar suppression do not alter the analysis hash.

## Status

| Capability | Status | Main output |
|---|---|---|
| Graphviz parsing (Phase 01) | ✔ Implemented | `parsed_graph.json` |
| Unified-weight matrix (Phase 02) | ✔ Implemented | `z_matrix.json`, `z_matrix.npz` |
| Spectral decomposition (Phase 03) | ✔ Implemented | `eigen.json`, `eigen.npz` |
| Motif extraction | ✔ Implemented | `motifs.json`, `motifs.npz`, optional `motifs.data.json` |
| Cross-mode tracking | ✔ Implemented | links, families, link matrices |
| Functional neuron grouping | ✔ Implemented | groups, group arrays, coherence statistics |
| Pathway graph (GraphML) | ✔ Implemented | `motifs.pathway.graphml`, pathway block, adjacency arrays |
| Pathway ranking (S-score) | ✔ Implemented | `motif_analysis_summary.json` (+ `.csv` with `--csv`) |

The pipeline is four separate commands, run in order (each reads the previous stage's JSON
artifact and nothing is chained automatically):

| Stage | Module | Output |
|---|---|---|
| 01 | `src/parsing/parse_graphviz.py` (`python -m src.parsing.parse_graphviz`) | `parsed_graph.json` |
| 02 | `src/matrices/build_square_matrix.py` (`python -m src.matrices.build_square_matrix`) | `z_matrix.json` |
| 03 | `src/spectral/spectral_decomposition.py` (`python -m src.spectral.spectral_decomposition`) | `eigen.json` |
| 04 | `src/clustering/functional_motifs.py` (`python -m src.clustering.functional_motifs`) | `motifs.json`, `motifs.pathway.graphml` |

The read-only scorer is `src/clustering/motif_analysis.py`
(`python -m src.clustering.motif_analysis`).

**No CSV files are produced by the pipeline.** The only CSV in the project is the optional
`motif_analysis_summary.csv`, written exclusively when `--csv` is passed to the scorer.

## Combined graph exporter (`combined_graph.py`)

Joins a Phase 01 parsed graph (neuron nodes and directed pairs with `pre_z`/`post_z`)
to ONE Phase 04 run and writes a single GraphML file in yEd's dialect: neuron nodes
nested inside group (tile) nodes, group titles carrying the associated families
(distinct-neuron counts; the home family in parentheses), pair edges keeping
`pre_z`/`post_z`/`w` as data on a red (pre-dominance) to blue (post-dominance)
gradient, and the pathway edges as a second layer — thick, dashed, gold. An optional
resonator layer adds the reciprocal pairs scored S = G × E (G the geometric mean of
the two |w|, E the geometric mean of the two input shares) as dotted green edges
with arrows at both ends, labelled with S and carrying S/G/E as data. Self-loops are
kept unless `--no-self-loops` is passed. `--dataset` is required: no dataset name is
built into the tool.

Run it from the repo root; every path resolves from the repo layout and can be
overridden individually (`--parsed`, `--z-matrix`, `--motifs`, `--runs-dir`, ...).
The GraphML is written beside the run as `combined.<hash>.graphml`.

```bash
# Combined graph for one run, with a PNG preview
python combined_graph.py \
  --dataset hDelta_ABH_FB_15pre_001_merged_data_v1 \
  --config-hash 87ef7c02 --preview

# Add the resonator-candidate layer (S >= 0.05)
python combined_graph.py \
  --dataset hDelta_ABH_FB_15pre_001_merged_data_v1 \
  --config-hash 87ef7c02 --resonators --preview

# A stricter candidate cut, no self-loops, explicit output path
python combined_graph.py \
  --dataset hDelta_ABH_FB_15pre_001_merged_data_v1 \
  --config-hash 87ef7c02 --resonators --resonator-min-score 0.08 \
  --no-self-loops --out outdir/combined_strict.graphml
```

### Transmitter grading

With `--resonators`, pairs whose transmitters match the ACh↔Glu pattern are drawn
brighter (`--resonator-color-strong`). The transmitter table resolves in this order,
and the export succeeds in every case (no table → grading skipped, all candidates
in the standard colour):

1. An explicit option — at most one of `--transmitters-json '<json>'`,
   `--transmitters <csv>`, or `--transmitters-neuprint`.
2. A `transmitters.json` file beside the script (else in the working directory).
3. neuPrint, when the `NEUPRINT_TOKEN` environment variable is set; a failed fetch
   is a warning, never a failed run.

The drop-in file is a flat neuron → transmitter object:

```json
{"FB5H": "dopamine", "FB5R": "glutamate", "FB5S": "glutamate", "FB5U": "glutamate",
 "hDeltaH1": "acetylcholine", "hDeltaH2": "acetylcholine", "hDeltaH3": "acetylcholine",
 "hDeltaH4": "acetylcholine", "hDeltaH7": "acetylcholine", "hDeltaH8": "acetylcholine"}
```

```bash
# The same table inline, as a JSON string (object, or a list of
# {"neuron": ..., "transmitter": ...} objects)
python combined_graph.py \
  --dataset hDelta_ABH_FB_15pre_001_merged_data_v1 \
  --config-hash 87ef7c02 --resonators \
  --transmitters-json '{"FB5R": "glutamate", "hDeltaH3": "acetylcholine"}'

# Or fetched live from neuPrint for the run's own neurons (per-type call:
# celltypePredictedNt, else the majority predictedNt; needs a neuPrint API
# token in the environment)
export NEUPRINT_TOKEN="paste-your-neuprint-token"
python combined_graph.py \
  --dataset hDelta_ABH_FB_15pre_001_merged_data_v1 \
  --config-hash 87ef7c02 --resonators --transmitters-neuprint
```

## Flow animation (`animate_flow.py`)

Turns an SVG graph into a standalone HTML page that animates the edges: points of
light run along every edge from source to target, repeating, over the SVG inlined
untouched as the static layer. The layout is whatever the SVG already has — the
animator does no layout work, so it scales to any dataset the SVG renderer can
produce. The page has its own camera, independent of the browser zoom: drag to pan,
mouse-wheel / pinch / the + and − buttons to zoom, Fit to reset, and a Fullscreen
button. Zooming rewrites the SVG viewBox, so the picture stays sharp at any zoom.

Edges are classified from the SVG itself: group (pathway) edges by the gold stroke
or a stroke-width ≥ 3; resonator edges by a green stroke, drawn with dots flowing in
BOTH directions (they are reciprocal pairs); pair edges by a stroke-width < 2;
anything else (group outlines) stays static. Controls: play/pause, a speed slider
(9–270 SVG units/s, opening at 90), toggles for the pair, group and resonator layers
and for dot trails. Pause, then hover a dot: a popup names its edge — source →
target for a pair edge, the pathway weight for a group edge, the two neurons plus S
(and the ACh–Glu grade, when present) for a resonator. A Legend button lists every
gold and green edge as plain text with a Copy button, ready to paste into a paper
or a slide.

The SVG can come from a yEd export of the combined GraphML, or straight from the
GraphML with the companion renderer `graphml_to_svg.py`, which rebuilds the
exporter's own tile layout (boxes, chips, stored stroke colours and widths) from
the GraphML geometry — useful when a yEd export predates an edge layer or has
stripped the custom data. Note that a GraphML saved from yEd keeps layout and
styles but drops the `pre_z`/`post_z`/`w` edge data; run analysis on the exporter's
GraphML, and treat yEd files as view artifacts.

```bash
# Render an SVG from the exporter's GraphML (written beside it by default)
python graphml_to_svg.py \
  outdir/hDelta_ABH_FB_15pre_001_merged_data_v1/combined.87ef7c02.graphml
````
# Animate it (writes combined.87ef7c02.flow.html beside the SVG)
```bash
python animate_flow.py \
  outdir/hDelta_ABH_FB_15pre_001_merged_data_v1/combined.87ef7c02.svg
```
```bash
# Animate a yEd-exported SVG instead, with an explicit output name and title
python animate_flow.py combined_from_yed.svg \
  --out combined_yed.flow.html --title "combined graph (yEd layout) — flow"
```
# Slower dots, spaced further apart
```bash
python animate_flow.py \
  outdir/hDelta_ABH_FB_15pre_001_merged_data_v1/combined.87ef7c02.svg \
  --speed 45 --spacing 900
```

Open the `.flow.html` in any browser; no server or network is needed.

## Phase 05 — Simulator

Phase 05 is a deductive simulation test of the probing measures built in
Phases 02–04 (the reciprocal-pair score S and the pathway blend P). S and P
are **predictions, not ingredients**: they nominate candidate resonator
pairs and influential neurons from connectivity alone, and the simulator
asks whether those nominations show up in dynamics they played no part in
constructing. A high S nominates a pair for testing; it does not prove
resonance.

There are two Phase 5 instruments, and they are not interchangeable:

- `phase5/make_phase5_sim_v8.py` builds the **static v8 dashboard**, the
  declared-protocol record: one fixed protocol, one set of numbers,
  comparable across time.
- `phase5/phase5_setup_dashboard.py` is the **interactive setup
  dashboard**, the exploration instrument: every knob declared in the UI,
  variants run live. Numbers from exploration do not replace the declared
  record.

### Running the simulator

Single file, NumPy + Python standard library only, no pip installs:

```bash
conda activate eigen-decomposition
python phase5/phase5_setup_dashboard.py --data-dir data/processed/<gv-stem>
# then open http://127.0.0.1:8765
```

Ctrl+C in the terminal stops the server. The loaded files' full paths are
printed at startup and shown in the page header, so a wrong-folder mix-up
is visible, not silent. Required data files are `parsed_graph.json` (from
Phase 01, in the `--data-dir` folder) and a transmitters JSON giving a
transmitter label per neuron; optional morphology coordinates for the 3D
panel live in `data/raw_coordinates/` (see
[Simulator handoff](#simulator-handoff-phase-05)).

One run is 3000 ms by default (duration control 3000 -> 60000 ms),
dt 0.5 ms. Analysis windows are anchored whatever the duration: baseline
500 -> 2000 ms, perturbation starts at 2000 ms, response 2000 -> 3000 ms.

### Model

Each neuron is an Izhikevich unit whose parameters are set **per
transmitter class** (ACh / Glu / GABA / DA / SER): a, b, c, d per class,
with presets RS / IB / CH / FS / LTS / Custom. Factory default is RS for
every class (a = 0.02, b = 0.2, c = −65, d = 8), so classes differ only
where a user deliberately changes them. A "save as my defaults" lock
writes `izhikevich_defaults.json` beside the script; saved run configs
carry the full parameter table, and history flags deviations from factory
RS. The monoamine tone decay τ_m is adjustable (50 -> 2000 ms, default
250 ms).

Connectivity is the signed Phase 02 weight matrix W. Sign convention:
**negative w means pre-synaptic dominance in the z-scores, not
inhibition.** Fast synaptic current is scaled by the global gain γ.
Monoamine (DA/SER) input does not inject fast current; instead each
target accumulates a slow **monoamine tone m** (+0.2 per monoamine spike,
decaying with τ_m), which modulates the Izhikevich recovery parameter:

```
b_eff = b_class + Δb · m/(1+m)
```

Δb is a global control, 0 -> 0.12. Note the two different 0.2s: **+0.2
is the tone increment per monoamine spike; b₀ = 0.2 is the factory
baseline recovery parameter.** They are unrelated numbers that happen to
collide.

### Input channels

Tonic input is delivered through **input channels**: named, explicit
neuron lists, several of which can be enabled at once. Each channel row
in the sidebar has an enable checkbox, Edit and Delete; one **Create
channel** button opens an editor (dataset browser, explicit neuron list,
profile, drive). A channel's profile is **flat** (equal current to every
listed neuron) or **bump** (Gaussian weighting over a declared bump
coordinate, with centre, width and optional two-patch layout; bump
controls appear only for bump channels). **Drive is per channel** (peak
current into that channel's neurons); gain γ and Δb stay global, because
they belong to the network, not to an input.

A neuron may belong to **only one enabled channel** — overlaps are
refused in the editor and by the server, naming the neuron and the
holding channel, so double-driving is impossible by design rather than
warned about. Channel definitions persist in `input_channels.json`;
every run config snapshots the enabled channel objects in full, so saved
runs stay self-describing even if a definition is later edited or
deleted. A channel whose neurons are absent from the loaded dataset is
listed as DISABLED with the missing names. Legacy (pre-multi-channel)
saved configs are ignored, not migrated.

### Perturbation

One perturbation target per run: a cell type, either all instances or a
single named instance, with mechanism **monoamine** (drives tone m in
targets; episode-style, long duration) or **fast** (direct current
pulse), amplitude and duration controls. Perturbation can be **recurring**
(repeated pulses until run end, with explicit on/off intervals); a
recurring run has no single response window, so PCI is reported as n/a
in that mode, stated in the UI.

### Inhibition (anesthetic) channel

An optional compound (ethanol, isoflurane, gaboxadol, ketamine, or
custom) applies a **per-transmitter-class impact factor** to synaptic
effect: current scales as γ · w · impact(source class, t). **W itself is
never modified**, and monoamine tone/Δb are spared. Dose is normalised
0 -> 1 with EC50 in 0 -> 1 and a Hill dose-response, plus onset delay
and ramp. Preset per-class maximal effects are declared assumptions,
adjustable per class, not measurements. A dose sweep runs the current
config across dose 0 -> 1 and saves the resulting curve.

Noise interacts with inhibition deliberately: injected noise σ is scaled
by class components,

```
σ_eff = σ · sqrt(Σ_class fraction_class · impact_class²)
```

with the monoamine fraction spared, so silencing excitatory transmission
also reduces the noise that transmission would have carried.

### Noise

Per-neuron Gaussian noise with amplitude σ (current units) and a seed
control; same seed + same config reproduces a run exactly. Two caveats
are load-bearing:

- **PCI is only comparable at matched σ.** Raising σ moves PCI strongly
  on its own; a PCI difference between runs at different σ is a noise
  difference until proven otherwise.
- With noise on, PCI mostly measures spontaneous/noise complexity, not
  perturbation-added complexity. A sham (zero-amplitude perturbation,
  same seed) is the honest control.

### PCI readout

PCI (perturbational complexity index) is computed one way only, fixed so
every single-shot run is comparable: **ACh neurons only** as readout,
binarised at 4 ms bins against each neuron's baseline (500 -> 2000 ms)
mean + 2 SD, response window 2000 -> 3000 ms, flattened neuron by neuron
and compressed with LZ76; PCI is the phrase count normalised by its
maximum at the observed binary density p. **Density p is not Spearman
ρ** — p is the fraction of ones in the binarised matrix.

Reference points on the 417-neuron dataset: the anchor configuration
(gain 20, hDeltaH bump channel at drive 16, Δb 0, noise 0) gives
**PCI 0.3738**; drive 2 collapses to ≈ 0.02; high drive plateaus
≈ 0.35. There is deliberately **one PCI number** per run — a second,
differing complexity number would owe an explanation of its relation to
the first before either could be interpreted.

### Outputs and panels

- **Headline cards**: PCI, density p, phrase count, mean rates, active
  neurons, enabled channel count/names, regime, mean coherence,
  monoamine tone and b_eff readouts.
- **Population firing rate** chart: selected-set and whole-network lines,
  plus one coloured line per enabled input channel (mean Hz per neuron
  in that channel, same trailing window, per-channel show/hide toggles).
- **Raster and voltage traces** for the displayed neuron set (driven and
  perturbed neurons always shown; the rest follow measurable activity
  against a user-set minimum-rate bar).
- **Family rates** table, colour-coded by column.
- **Pair coherence**: per-reciprocal-pair coherence stored with each
  saved run; the combined panel aggregates selected history runs (exact
  selection always printed) into the pairs table with Spearman(S, mean
  coherence rank) and quartile AUC. No shuffled-wiring control exists
  for that aggregated statistic — it is description, not wiring evidence.
- **Gain/drive sweep**: grid over gain × drive from the current config
  (the drive axis sets every enabled channel's drive to the axis value,
  stated in the UI), each cell showing PCI, density, active count and a
  rate sparkline.
- **Run history**: with **Save Config** checked (default), each run is
  saved to `output/` beside the script with its full config; history
  entries can be viewed (deterministic re-run, no duplicate save),
  loaded back into the controls, combined, or deleted. Unchecked runs
  are session-only.

### 3D active-neuron panel

A collapsible panel under the headline renders hemibrain skeleton
morphology from `data/raw_coordinates/` (any `*.json.gz` or `*.json`
name accepted, used as-is, no unpacking; neuron order must match the
dataset exactly or the panel disables itself rather than colouring the
wrong neurons). Left-drag rotates, middle/right-drag (or Shift-drag)
pans, wheel zooms; a background-light slider trades depth cueing against
far-side visibility. Colour modes: **Activity** (whole-run Hz, fixed
0 -> 25 Hz scale, silent neurons dark grey, optionally hidden) or
**Cell type**. Driven neurons can be marked white and perturbed neurons
magenta. **Play voltage** animates the run as a standard alpha-function
spike glow (τ = 15 ms) driven by the actual spike times — it is
labelled in the UI as a display glow, not a real voltage waveform.

### Caveats

- **Parameters are guesses until recordings lock them.** Gain, drive,
  Δb, per-class Izhikevich parameters and impact factors can between
  them force almost any PCI; the simulator's job is to state which
  choices were made, not to hide them. Defaults stay identical and
  declared; deviations are flagged in saved configs.
- **Assumed transmitter labels are flagged as assumed** wherever they
  appear and must never be read as measured.
- S/P nominate; they do not prove. Silent pairs are untestable by
  coherence, and coherence is togetherness, not loop resonance.
- Fluorescence and LFP band power are not firing rates; comparing
  simulated spike rates to recorded signals requires a declared
  conversion, not an identity.

### References

Every equation and measure in the dashboard carries a numbered codex
entry ([1]–[17]) with its status — literature, declared convention, or
local construction — in the UI, and the consolidated reference list is
`phase5/codex-references.md`.

## License

MIT License.