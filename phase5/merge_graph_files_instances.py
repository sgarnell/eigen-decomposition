# Replacement for merge_graph_files() in pathfinder_Eigen_Decomposition_v1.3.ipynb
# Saul's rebuild decision, 2026-12-08: merge the _all.gv exports with
#   - NO name cleaning (every instance keeps its full raw name)
#   - NO winner-take-all (no edge is ever discarded for having a lower z)
# The output filename is derived from the folder's contents (Saul's scheme,
# 2026-12-09), NOT from noiFileName: the prefix of each input file (text
# before its first '_'), joined in order, + '_merged_' + the common suffix
# (text after the last '_'). Files with 'merged' or 'log' in their name are
# always excluded, so a merged output can never be merged again.

import os
import re
import warnings
from collections import defaultdict

EDGE_RE = re.compile(
    r'"?([^\s"]+)"?\s*->\s*"?([^\s"]+)"?.*?label="Zscore\s*=\s*([-+]?[0-9]*\.?[0-9]+)"'
)


def _auto_output_name(filenames):
    """e.g. ['FB4Y__R_hDelta_5post_001_all.gv', 'hDeltaA__FB[45]_10post_001_all.gv']
    -> 'FB4Y_hDeltaA_merged_all.gv'"""
    prefixes, suffixes = [], []
    for fn in filenames:
        stem = fn[:-3] if fn.endswith(".gv") else fn
        prefix = stem.split("_", 1)[0]        # text before the first '_'
        suffix = stem.rsplit("_", 1)[-1]      # text after the last '_'
        if prefix not in prefixes:
            prefixes.append(prefix)
        if suffix not in suffixes:
            suffixes.append(suffix)
    suffix_part = suffixes[0] if len(suffixes) == 1 else "-".join(suffixes)
    return "_".join(prefixes) + "_merged_" + suffix_part + ".gv"


def merge_graph_files_instances(directory="merge_graphs_all", output_file=None):
    """Merge the section exports in `directory` without cleaning names or
    filtering edges. If output_file is None, the name is generated from the
    input filenames (see _auto_output_name).

    The same half-edge can be captured in two section exports (once from
    each side). Verified on Saul's 30pre/30post _all files, 2026-12-08:
    240 half-edges appeared in both files and ALL 240 carried identical z
    values, and neither file repeated a half-edge internally. So these
    duplicates are pure double-captures of one synapse, and resolving them
    discards nothing:
      - identical z values  -> kept once (exact duplicate)
      - differing z values  -> averaged, and the conflict is printed so it
                               can be inspected (never silently resolved);
                               a tripwire that has never fired
    """
    if not os.path.exists(directory):
        os.makedirs(directory)
        warnings.warn("Directory not found. Created empty directory. Halting routine.")
        return

    # --- Select inputs: every .gv in the folder except merged outputs and
    # logs, so merging can never feed on its own results.
    taken = []
    for filename in sorted(os.listdir(directory)):
        if not filename.endswith(".gv"):
            continue
        low = filename.lower()
        if "merged" in low or "log" in low:
            print(f"Skipping (merged/log file): {filename}")
            continue
        taken.append(filename)
        if "_all" not in filename:
            print(f"  note: {filename} does not look like an _all file — including it anyway")

    if not taken:
        warnings.warn("No input .gv files found. Halting routine.")
        return

    if output_file is None:
        output_file = _auto_output_name(taken)
    print(f"Output file: {output_file}")

    graph_header = []
    total_edge_lines = 0
    node_set = set()
    edge_zs = defaultdict(list)   # (head, tail) -> every z seen for that half-edge
    edge_line = {}                # (head, tail) -> first full line seen

    for filename in taken:
        with open(os.path.join(directory, filename)) as f:
            lines = f.readlines()

        if not graph_header:
            graph_header = lines[:2]

        node_buffer = []
        n_edges = 0
        for line in lines[2:]:
            stripped = line.strip()
            if not stripped or stripped == "}":
                continue
            if stripped.startswith("#"):
                continue  # discarded-edge log lines from earlier runs
            if any(stripped.startswith(d) for d in ("size=", "rotation=", "splines=")):
                continue

            match = EDGE_RE.search(line)
            if match:
                head, tail, z = match.group(1), match.group(2), float(match.group(3))
                key = (head.strip('"'), tail.strip('"'))
                edge_zs[key].append(z)
                edge_line.setdefault(key, line.rstrip("\n"))
                n_edges += 1
            else:
                node_buffer.append(stripped)
                if stripped.endswith("]"):
                    node_set.add(" ".join(node_buffer))
                    node_buffer = []
        total_edge_lines += n_edges
        print(f"{filename}: {n_edges} edge lines merged.")

    out_lines = []
    conflicts = []
    for key, zs in sorted(edge_zs.items()):
        if len(set(zs)) == 1:
            out_lines.append(edge_line[key])          # exact duplicate(s): keep one
        else:
            z_mean = sum(zs) / len(zs)                # conflicting captures: average
            conflicts.append((key, zs, z_mean))
            fixed = re.sub(
                r'(label="Zscore\s*=\s*)[-+]?[0-9]*\.?[0-9]+',
                lambda m: m.group(1) + f"{z_mean:.4f}",
                edge_line[key],
            )
            out_lines.append(fixed)

    # --- Hub integrity (added 2026-12-10): FlyBrainLab exports can declare
    # hub nodes ("A--B") with no edge lines at all (first seen: 8 PFL3 hubs
    # in the prepost3 PFL[23] 3post exports). Carried into the merged file,
    # they fail Phase 01 hub_degree validation. Strip orphan hubs (0 pre /
    # 0 post half-edges) and partial hubs (only one half-edge; the lone
    # half-edge goes too, since it cannot form a connection), and REPORT
    # every one by name -- nothing is discarded silently. After this step
    # every hub in the output has exactly one pre and one post half-edge,
    # so the merged file is guaranteed Phase-01-valid on hub degree.
    pre_count = defaultdict(int)
    post_count = defaultdict(int)
    for head, tail in edge_zs:
        if "--" in tail:
            pre_count[tail] += 1
        if "--" in head:
            post_count[head] += 1
    node_name_re = re.compile(r'^"?([^\s"\[]+)"?\s*\[')
    orphan_hubs, partial_hubs, kept_nodes = [], [], []
    for node_line in node_set:
        m = node_name_re.match(node_line)
        name = m.group(1) if m else None
        if name and "--" in name:
            pre, post = pre_count[name], post_count[name]
            if pre == 0 and post == 0:
                orphan_hubs.append(name)
                continue
            if pre != 1 or post != 1:
                partial_hubs.append((name, pre, post))
                continue
        kept_nodes.append(node_line)
    # Partial hubs can also hide as edge endpoints with no node statement.
    declared = {node_name_re.match(nl).group(1) for nl in node_set
                if node_name_re.match(nl)}
    for name in set(pre_count) | set(post_count):
        if name in declared:
            continue
        pre, post = pre_count[name], post_count[name]
        if pre != 1 or post != 1:
            partial_hubs.append((name, pre, post))
    partial_names = {name for name, _, _ in partial_hubs}
    if partial_names:
        out_lines = [line for key, line in
                     zip(sorted(edge_zs), out_lines)
                     if key[0] not in partial_names
                     and key[1] not in partial_names]

    output_path = os.path.join(directory, output_file)
    with open(output_path, "w") as out:
        out.writelines(graph_header)
        for node_line in sorted(kept_nodes):
            out.write(node_line + "\n")
        for line in out_lines:
            out.write(line + "\n")
        out.write('\tsize="50,50"\n')
        out.write("}\n")

    print(f"\nMerged graph written to {output_path}")
    print(f"  {total_edge_lines} input edge lines -> "
          f"{len(out_lines)} unique half-edges "
          f"({total_edge_lines - len(edge_zs)} duplicate captures collapsed).")
    print(f"  {len(kept_nodes)} node declarations written.")
    if orphan_hubs:
        print(f"  {len(orphan_hubs)} ORPHAN hub declarations stripped "
              f"(declared in exports with no edges):")
        for name in sorted(orphan_hubs):
            print(f"    {name}")
    if partial_hubs:
        print(f"  {len(partial_hubs)} PARTIAL hubs stripped "
              f"(only one half-edge present):")
        for name, pre, post in sorted(partial_hubs):
            print(f"    {name}: {pre} pre, {post} post")
    if conflicts:
        print(f"  {len(conflicts)} half-edges were captured with CONFLICTING z values "
              f"(averaged, listed below):")
        for (head, tail), zs, z_mean in conflicts:
            print(f"    {head} -> {tail}: z values {zs} -> mean {z_mean:.4f}")
    else:
        print("  No conflicting duplicate half-edges found.")
    return output_path
