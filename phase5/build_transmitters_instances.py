#!/usr/bin/env python3
"""Instance-level transmitter table for the 127-neuron dataset.

One entry per instance, with provenance, following the standing rule
that an assumed label must never look like a measured one. Sources,
in priority order:

  1. table   -- the instance's cell type is in the existing 78-entry
                Codex table (src/clustering/transmitters.json); the
                value and that entry's provenance carry over.
  2. codex   -- direct Codex aggregation for the type (FB) or family
                (hDelta), using the same method as
                build_transmitters_from_codex.py: majority nt_type over
                the type's predicted bodies in neurons.csv.gz joined
                via consolidated_cell_types.csv.gz. Tallies recorded.
  3. assumed -- Saul's declared default: an unlabelled FB neuron is
                assumed glutamate (flagged). DAN-named are carved out.

Type of an instance: strip the trailing _[LR]_<n> (FB names keep
subtypes and parentheticals, e.g. FB4Y(EB/NO1), FB4P_a); hDelta
instances map to their family (hDeltaA ... hDeltaM), the level at
which Codex types resolve for hDelta.
"""
import csv, gzip, json, os, pathlib, re
from collections import Counter, defaultdict

HERE = pathlib.Path(__file__).resolve().parent
FILES = pathlib.Path(os.environ.get(
    'CODEX_DIR',
    pathlib.Path.home() / 'workspace' / 'user' / 'files'))
VOCAB = {'ACH': 'acetylcholine', 'GLUT': 'glutamate', 'GABA': 'gaba',
         'DA': 'dopamine', 'SER': 'serotonin', 'OCT': 'octopamine'}

pg = json.load(open(HERE / 'run_data' / 'parsed_graph.json'))
names = [n['neuron_id'] for n in pg['neurons']]
def _find78(name):
    for cand in (HERE / name,
                 HERE.parent / 'src' / 'clustering' / name):
        if cand.exists():
            return cand
    return HERE / name
table78 = json.load(open(_find78('transmitters.json')))
prov78 = json.loads(_find78('transmitters.provenance.json').read_text())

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

def type_of(name):
    m = re.match(r'(hDelta[A-Z])', name)
    if m:
        return m.group(1), 'family'
    return re.sub(r'_[LR]_\d+$', '', name), 'type'

table, prov = {}, {}
for n in names:
    t, level = type_of(n)
    if t in table78:
        table[n] = table78[t]
        p = dict(prov78.get(t, {}))
        p.update({'instance': n, 'via': f'{level} {t}',
                  'source': 'table (78-entry Codex table)'})
        prov[n] = p
        continue
    r = codex_call(t)
    if r and r[0]:
        val, cnt, tot, bodies, tally = r
        table[n] = val
        ev = (f'{level} {t}: {cnt}/{tot} predicted bodies {val} '
              f'(of {bodies} bodies); tally {tally}')
        note = ''
        if tot <= 1:
            note = 'Single predicted body - weakest grade of Codex evidence.'
        elif cnt < tot:
            note = 'Majority call; dissenting predictions in the tally.'
        prov[n] = {'nt': val, 'source': 'codex', 'evidence': ev,
                   'note': note, 'instance': n, 'via': f'{level} {t}'}
        continue
    if n.startswith('FB') and 'DAN' not in n:
        table[n] = 'glutamate'
        prov[n] = {'nt': 'glutamate', 'source': 'assumed',
                   'evidence': 'No table entry and no Codex call.',
                   'note': "Saul's declared default: unlabelled non-DAN "
                           'FB neuron assumed glutamate.',
                   'instance': n, 'via': f'{level} {t}'}
        continue
    prov[n] = {'nt': None, 'source': 'unlabelled',
               'evidence': 'No table entry, no Codex call, no default.',
               'instance': n, 'via': f'{level} {t}'}

(HERE / 'transmitters_instances.json').write_text(
    json.dumps(table, indent=2, sort_keys=True) + '\n')
(HERE / 'transmitters_instances.provenance.json').write_text(
    json.dumps(prov, indent=2, sort_keys=True) + '\n')
src = Counter(v['source'] for v in prov.values())
print(f'{len(table)}/{len(names)} instances labelled; sources: {dict(src)}')
print('by transmitter:', dict(Counter(table.values())))
unlab = [n for n in names if n not in table]
if unlab:
    print('UNLABELLED (excluded from sim):', unlab)
assumed = [n for n, v in prov.items() if v['source'] == 'assumed']
if assumed:
    print('assumed:', assumed)
mono = [n for n, v in table.items()
        if v in ('dopamine', 'serotonin', 'octopamine')]
print('monoamine instances (perturb set):', mono)
