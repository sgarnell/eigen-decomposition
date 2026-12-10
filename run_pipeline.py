#!/usr/bin/env python3
"""run_pipeline.py — run Phases 01-04 end to end from one JSON config.

The four phases stay exactly as they are; this wrapper only chains
them, so a full rerun is one command and every parameter lives in one
place:

    python run_pipeline.py --config pipeline.instance.json
    python run_pipeline.py --config pipeline.instance.json --phases 3,4
    python run_pipeline.py --config pipeline.instance.json --dry-run

Config layout (see pipeline.instance.json):

    run:      name, input (.gv file(s)), output_root, phase04_outdir
    options:  verbose, on_failure ("stop" | "continue"), python
    phase01:  parameters for src.parsing.parse_graphviz
    phase02:  parameters for src.matrices.build_square_matrix
    phase03:  parameters for src.spectral.spectral_decomposition
    phase04:  parameters for src.clustering.functional_motifs

Parameter conversion: a config key is the CLI flag with underscores
("relative_threshold": 0.5 -> --relative-threshold 0.5). true -> the
bare flag; false/null -> omitted (except the two BooleanOptional
flags of Phase 03, where false -> --no-elbow / --no-spectral-gap);
a list -> the flag followed by each item.

Chaining: Phase 01 writes <output_root>/<gv stem>/parsed_graph.json;
each later phase is handed the artifact the previous phase produced
in that dataset directory (discovered by glob, newest config-hashed
file wins). Running a subset (--phases 3,4) discovers the existing
artifacts the same way, so a partial rerun needs no path editing.

Every run appends to <dataset dir>/pipeline.log and prints a summary
with each phase's command, exit code, duration and artifacts.
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))

MODULES = {
    1: "src.parsing.parse_graphviz",
    2: "src.matrices.build_square_matrix",
    3: "src.spectral.spectral_decomposition",
    4: "src.clustering.functional_motifs",
}

# Flags that take --no-<name> when set to false (argparse.BooleanOptionalAction).
NEGATABLE = {(3, "elbow"), (3, "spectral_gap")}


def flag_name(key):
    return "--" + key.replace("_", "-")


def params_to_argv(phase, params):
    argv = []
    for key, value in params.items():
        flag = flag_name(key)
        if value is None:
            continue
        if isinstance(value, bool):
            if value:
                argv.append(flag)
            elif (phase, key) in NEGATABLE:
                argv.append("--no-" + key.replace("_", "-"))
            continue
        if isinstance(value, list):
            argv.append(flag)
            argv.extend(str(v) for v in value)
            continue
        argv.extend([flag, str(value)])
    return argv


def discover(dataset_dir, pattern, exclude_suffixes=(".data.json",)):
    """Newest matching artifact in the dataset dir (config-hashed wins)."""
    cands = [p for p in glob.glob(os.path.join(dataset_dir, pattern))
             if not any(p.endswith(s) for s in exclude_suffixes)]
    if not cands:
        return None
    cands.sort(key=lambda p: (len(os.path.basename(p)), os.path.getmtime(p)))
    return cands[-1]


class Runner:
    def __init__(self, cfg, dry_run=False):
        self.cfg = cfg
        self.run_cfg = cfg.get("run", {})
        self.opts = cfg.get("options", {})
        self.verbose = bool(self.opts.get("verbose", True))
        self.on_failure = self.opts.get("on_failure", "stop")
        self.python = self.opts.get("python") or sys.executable
        self.dry_run = dry_run
        inputs = self.run_cfg.get("input", [])
        if isinstance(inputs, str):
            inputs = [inputs]
        self.inputs = inputs
        self.output_root = self.run_cfg.get("output_root", "data/processed")
        stem = os.path.splitext(os.path.basename(self.inputs[0]))[0]
        self.dataset_dir = os.path.join(ROOT, self.output_root, stem)
        self.results = []          # (phase, ok, seconds, note)
        self.log_lines = []

    # ------------------------------------------------------------------
    def log(self, text):
        line = f"[{time.strftime('%H:%M:%S')}] {text}"
        print(line, flush=True)
        self.log_lines.append(line)

    def run_phase(self, phase, argv):
        cmd = [self.python, "-m", MODULES[phase]] + argv
        pretty = " ".join(cmd)
        self.log(f"--- Phase {phase}: {pretty}")
        if self.dry_run:
            self.results.append((phase, True, 0.0, "dry run"))
            return True
        t0 = time.time()
        if self.verbose:
            proc = subprocess.run(cmd, cwd=ROOT)
        else:
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True,
                                  text=True)
            if proc.returncode != 0:
                sys.stdout.write(proc.stdout or "")
                sys.stderr.write(proc.stderr or "")
        dt = time.time() - t0
        ok = proc.returncode == 0
        self.log(f"    -> exit {proc.returncode} in {dt:.1f} s")
        self.results.append((phase, ok, dt, pretty))
        return ok

    # ------------------------------------------------------------------
    def phase_argv(self, phase):
        params = dict(self.cfg.get(f"phase{phase:02d}", {}))
        out_root = os.path.join(ROOT, self.output_root)
        if phase == 1:
            inputs = [os.path.join(ROOT, p) if not os.path.isabs(p) else p
                      for p in self.inputs]
            return ["-i", *inputs, "-o", out_root] + \
                params_to_argv(1, params)
        if phase == 2:
            parsed = os.path.join(self.dataset_dir, "parsed_graph.json")
            return ["-i", parsed, "-o", out_root] + params_to_argv(2, params)
        if phase == 3:
            zm = discover(self.dataset_dir, "z_matrix*.json")
            if zm is None:
                if self.dry_run:
                    zm = os.path.join(self.dataset_dir, "z_matrix.json")
                else:
                    return None
            return ["-i", zm, "-o", out_root] + params_to_argv(3, params)
        if phase == 4:
            eg = discover(self.dataset_dir, "eigen*.json")
            if eg is None:
                if self.dry_run:
                    eg = os.path.join(self.dataset_dir, "eigen.json")
                else:
                    return None
            outdir = os.path.join(
                ROOT, self.run_cfg.get("phase04_outdir", "outdir"))
            return ["-i", eg, "-o", outdir] + params_to_argv(4, params)
        raise ValueError(phase)

    def run(self, phases):
        self.log(f"pipeline run: {self.run_cfg.get('name', '(unnamed)')}")
        self.log(f"dataset dir: {self.dataset_dir}")
        failed = False
        for phase in phases:
            argv = self.phase_argv(phase)
            if argv is None:
                self.log(f"--- Phase {phase}: SKIPPED (input artifact "
                         f"not found in {self.dataset_dir})")
                self.results.append((phase, False, 0.0, "input missing"))
                failed = True
                if self.on_failure == "stop":
                    break
                continue
            ok = self.run_phase(phase, argv)
            if not ok:
                failed = True
                if self.on_failure == "stop":
                    self.log("stopping (options.on_failure = 'stop')")
                    break
        self.summarize()
        return 1 if failed else 0

    def summarize(self):
        self.log("=== summary ===")
        for phase, ok, dt, note in self.results:
            self.log(f"  Phase {phase}: {'OK' if ok else 'FAILED'}"
                     f" ({dt:.1f} s)  {note}")
        for pattern, label in (("parsed_graph.json", "Phase 01"),
                               ("z_matrix*.json", "Phase 02"),
                               ("eigen*.json", "Phase 03")):
            found = discover(self.dataset_dir, pattern)
            if found:
                self.log(f"  {label} artifact: {found}")
        if not self.dry_run and os.path.isdir(self.dataset_dir):
            log_path = os.path.join(self.dataset_dir, "pipeline.log")
            with open(log_path, "a") as f:
                f.write("\n".join(self.log_lines) + "\n")
            print(f"run log appended to {log_path}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Run Phases 01-04 from one JSON config.")
    ap.add_argument("--config", required=True, help="path to the JSON config")
    ap.add_argument("--phases", default="1,2,3,4",
                    help="comma-separated subset (default: 1,2,3,4)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the phase commands without running them")
    args = ap.parse_args(argv)
    with open(args.config) as f:
        cfg = json.load(f)
    phases = [int(p) for p in args.phases.split(",") if p.strip()]
    return Runner(cfg, dry_run=args.dry_run).run(phases)


if __name__ == "__main__":
    sys.exit(main())
