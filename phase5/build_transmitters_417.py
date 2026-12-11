#!/usr/bin/env python3
"""Instance-level transmitter table for the 417-neuron prepost3 dataset.

One entry per instance, with provenance, following the standing rule
that an assumed label must never look like a measured one. Sources,
in priority order:

  1. table   -- the instance's cell type is in the existing 78-entry
                Codex table (transmitters.json); value and provenance
                carry over (includes FB4L identity, FB5H literature).
  2. codex   -- direct Codex aggregation for the type: majority
                nt_type over the type's predicted bodies in
                neurons.csv.gz joined via
                consolidated_cell_types.csv.gz. Tallies recorded;
                weak evidence (<3 predicted bodies or <60% majority)
                flagged in provenance.
  3. family  -- type not in Codex, resolved via parent type after
                stripping parenthetical / subtype suffix
                (e.g. PFNp_d -> PFNp, PFR_b -> PFR). Flagged.
  4. assumed -- Saul's declared default: an unlabelled FB neuron is
                assumed glutamate (flagged). DAN-named carved out.

Type of an instance: strip trailing instance tokens (_L, _R1, _C3,
_irreg, _1, ...) from the raw hemibrain name; hDelta instances map
to their family (hDeltaA ...), the level at which Codex types
resolve for hDelta.

Inputs (env or defaults): PARSED_GRAPH, CODEX_DIR, TABLE78_DIR.
Outputs beside this script: transmitters_417.json,
transmitters_417.provenance.json.
"""
import csv, gzip, json, os, pathlib, re
from collections import Counter, defaultdict

HERE = pathlib.Path(__file__).resolve().parent
PARSED = pathlib.Path(os.environ.get(
    'PARSED_GRAPH',
    pathlib.Path.home() / 'workspace' / 'user' / 'files'
    / 'parsed_graph-859e00f8.json'))
FILES = pathlib.Path(os.environ.get(
    'CODEX_DIR', pathlib.Path.home() / 'workspace' / 'user' / 'files'))
TABLE78_DIR = pathlib.Path(os.environ.get(
    'TABLE78_DIR', pathlib.Path.home() / 'workspace' / 'phase5-v7'))
VOCAB = {'ACH': 'acetylcholine', 'GLUT': 'glutamate', 'GABA': 'gaba',
         'DA': 'dopamine', 'SER': 'serotonin', 'OCT': 'octopamine'}

pg = json.load(open(PARSED))
names = [n.get('neuron_id') or n.get('name') for n in pg['neurons']]
table78 = json.load(open(TABLE78_DIR / 'transmitters.json'))
prov78 = json.loads((TABLE78_DIR / 'transmitters.provenance.json')
                    .read_text())

nt = {}
with gzip.open(FILES / 'neurons.csv.gz', 'rt') as f:
    for row in csv.DictReader(f):
        nt[row['root_id']] = row['nt_type']
types, counts = defaultdict(Counter), defaultdict(int)
with gzip.open(FILES / 'consolidated_cell_types.csv.gz', 'rt') as f:
    for row in csv.DictReader(f):
        for t in [row['primary_type']] + \
                [x.strip() for x in row['additional_type(s)'].split(',')
                 if x.strip()]:
            if t:
                counts[t] += 1
                if nt.get(row['root_id']):
                    types[t][nt[row['root_id']]] += 1

def codex_call(name):
    if name not in counts:
        return None
    c = types[name]
    tot = sum(c.values())
    if tot == 0:
        return (None, 0, 0, counts[name], dict(c))
    top, cnt = c.most_common(1)[0]
    return (VOCAB[top], cnt, tot, counts[name], dict(c))

INSTANCE_TOKEN = re.compile(r'^(L|R|L\d+|R\d+|C\d+|irreg|\d+)$')

def type_candidates(name):
    """Ordered candidate type names, most specific first."""
    m = re.match(r'(hDelta[A-Z])', name)
    if m:
        return [m.group(1)]
    parts = name.split('_')
    while len(parts) > 1 and INSTANCE_TOKEN.match(parts[-1]):
        parts.pop()
    base = '_'.join(parts)
    cands = [base]
    no_paren = re.sub(r'\([^)]*\)', '', base)
    if no_paren != base:
        cands.append(no_paren)
    no_sub = re.sub(r'_[a-z]$', '', no_paren)
    if no_sub != no_paren:
        cands.append(no_sub)
    return cands

def candidate_kind(cands, i):
    """Parenthetical stripping is still the exact type; only dropping
    a subtype suffix (_a/_b/_d) is a family-level fallback."""
    if i == 0:
        return 'codex'
    if re.sub(r'\([^)]*\)', '', cands[0]) == cands[i]:
        return 'codex'
    return 'family-match'

table, prov = {}, {}
for n in names:
    cands = type_candidates(n)
    done = False
    # 1. existing 78-entry table (any candidate level)
    for cand in cands:
        if cand in table78:
            table[n] = table78[cand]
            p = dict(prov78.get(cand, {}))
            p['via'] = f'table78[{cand}]'
            prov[n] = p
            done = True
            break
    if done:
        continue
    # 2/3. Codex aggregation, exact type first, then family fallback
    for i, cand in enumerate(cands):
        call = codex_call(cand)
        if call and call[0]:
            nt_name, cnt, tot, bodies, tally = call
            table[n] = nt_name
            prov[n] = {
                'nt': nt_name,
                'source': candidate_kind(cands, i),
                'evidence': f'{cand}: {cnt}/{tot} predicted bodies '
                            f'({bodies} bodies total), tally {tally}',
                'weak': tot < 3 or cnt / tot < 0.6,
            }
            done = True
            break
    if done:
        continue
    # 4. assumed-glutamate default (FB neurons; DAN carve-out)
    if 'DAN' in n:
        raise SystemExit(f'unlabelled DAN-named neuron, needs a call: {n}')
    table[n] = 'glutamate'
    prov[n] = {
        'nt': 'glutamate',
        'source': 'assumed',
        'evidence': f'no Codex prediction for {cands}; '
                    f'declared FB default',
        'weak': True,
    }

assert len(table) == len(names), (len(table), len(names))
(HERE / 'transmitters_417.json').write_text(
    json.dumps(table, indent=1, sort_keys=True))
(HERE / 'transmitters_417.provenance.json').write_text(
    json.dumps(prov, indent=1, sort_keys=True))

src = Counter(p.get('source', 'table') for p in prov.values())
dist = Counter(table.values())
weak = [n for n, p in prov.items() if p.get('weak')]
mono = [n for n, v in table.items()
        if v in ('dopamine', 'serotonin', 'octopamine')]
print(f'{len(table)} instances labelled')
print('by source:', dict(src))
print('by transmitter:', dict(dist))
print(f'weak-evidence labels: {len(weak)}')
print(f'monoamine instances: {len(mono)}')
for n in sorted(mono):
    print(f'  {table[n]:10s} {n}')
