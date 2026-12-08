"""Rebuild transmitters.json + transmitters.provenance.json from the FlyWire
Codex downloads (neurons.csv.gz, consolidated_cell_types.csv.gz).

transmitters.json stays a flat name -> transmitter dict (the format the
pipeline and simulator already read). Every entry's basis is recorded in
the companion provenance file: source (codex / literature / identity /
family-match / retained), the evidence tally, and a note where the call
needs one. Judgement calls live in OVERRIDES below, never in silence.
"""
import gzip, csv, re, json, pathlib
from collections import defaultdict, Counter

SRC = pathlib.Path.home() / 'workspace/user/files'
VOCAB = {'ACH': 'acetylcholine', 'GLUT': 'glutamate', 'GABA': 'gaba',
         'DA': 'dopamine', 'SER': 'serotonin', 'OCT': 'octopamine'}

# name -> (value, source, evidence, note). These win over the Codex join.
OVERRIDES = {
    'FB4L(PPM3-FB3/4-DAN)': ('dopamine', 'identity',
        'PPM3 DAN cell type (name and cluster identity)',
        'Codex split: 1 SER / 1 GLUT of 2 predicted bodies, 2 unpredicted. DAN identity is the stronger evidence.'),
    'FB5H': ('dopamine', 'literature',
        'Hulse et al. 2021, eLife 66039 (doi:10.7554/eLife.66039): FB5H is a PPL1-cluster DAN, TH+',
        'Codex lists the type (2 bodies) but predicts neither; the 2024 Eckstein hemibrain join also said dopamine.'),
    'FB4Q_a': ('glutamate', 'family-match',
        'No FB4Q_a type in Codex; family FB4Q 7/7 GLUT, FB4Q_b 4/4 GLUT',
        'Family-level inference, not a direct type call.'),
}

nt = {}
with gzip.open(SRC/'neurons.csv.gz', 'rt') as f:
    for row in csv.DictReader(f):
        nt[row['root_id']] = row['nt_type']
types, counts = defaultdict(Counter), defaultdict(int)
with gzip.open(SRC/'consolidated_cell_types.csv.gz', 'rt') as f:
    for row in csv.DictReader(f):
        for t in [row['primary_type']] + ([x.strip() for x in row['additional_type(s)'].split(',') if x.strip()]):
            if t:
                counts[t] += 1
                if nt.get(row['root_id']):
                    types[t][nt[row['root_id']]] += 1

def cands(name):
    b = re.sub(r'\(.*?\)', '', name)
    yield b
    yield re.sub(r'_[a-z]$', '', b)
    yield re.sub(r'\d+$', '', b)
    m = re.match(r'(hDelta[A-Z])', b)
    if m: yield m.group(1)

def codex(name):
    hit = next((c for c in cands(name) if c in counts), None)
    if hit is None: return None
    c = types[hit]; tot = sum(c.values())
    if tot == 0: return (hit, None, 0, counts[hit])
    top, cnt = c.most_common(1)[0]
    return (hit, VOCAB[top], cnt, tot, counts[hit])

# Values carried over from the previous (Eckstein hemibrain join) table
# for types the Codex files cannot call at all.
RETAINED = {'PEN_b(PB06b)3': 'glutamate', 'PEN_b(PB06b)8': 'glutamate'}
BASE_KEYS = ['EPG(PB08)1','EPG(PB08)3','EPG(PB08)7','EPG(PB08)8','ER3a_b(ring)','ER6(ring)',
             'ExR1(ring)','ExR4(ring)','ExR5(ring)','ExR6(ring)','ExR7(ring)','FB1C(NO1/NO3)',
             'LAL002','LAL013','LAL051','LAL052','PEN_b(PB06b)3','PEN_b(PB06b)8']
run = pathlib.Path.home() / 'workspace/repo-compare/shaul-eigen-decomp/data/processed/hDelta_ABH_FB_15pre_001_merged_data_v1'
NEURONS62 = [n['neuron_id'] for n in json.loads((run/'parsed_graph.json').read_text())['neurons']]

table, prov = {}, {}
for name in dict.fromkeys(BASE_KEYS + NEURONS62):
    if name in OVERRIDES:
        val, source, ev, note = OVERRIDES[name]
        table[name] = val
        prov[name] = {'nt': val, 'source': source, 'evidence': ev, 'note': note}
        continue
    r = codex(name)
    if r and r[1]:
        hit, val = r[0], r[1]
        cnt, tot, bodies = (r[2], r[3], r[4]) if len(r) == 5 else (0, 0, 0)
        table[name] = val
        e = {'nt': val, 'source': 'codex',
             'evidence': f'type {hit}: {cnt}/{tot} predicted bodies {val}' + (f' (of {bodies} bodies)' if bodies != tot else '')}
        if tot <= 1: e['note'] = 'Single predicted body — weakest grade of Codex evidence.'
        if name.startswith('hDelta') and hit != name: e['note'] = 'Codex types are family-level for hDelta; instance inherits the unanimous family call.'
        prov[name] = e
    elif name in RETAINED:
        table[name] = RETAINED[name]
        prov[name] = {'nt': RETAINED[name], 'source': 'retained',
                      'evidence': 'No usable Codex call (type absent or no predicted bodies)',
                      'note': 'Value carried over from the previous (Eckstein hemibrain join) table.'}

out_dir = pathlib.Path(__file__).resolve().parent
(out_dir/'transmitters.json').write_text(json.dumps(table, indent=2, sort_keys=True) + '\n')
(out_dir/'transmitters.provenance.json').write_text(json.dumps(prov, indent=2, sort_keys=True) + '\n')
print(f'{len(table)} entries; sources:', Counter(v['source'] for v in prov.values()))
