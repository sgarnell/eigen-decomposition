#!/usr/bin/env python3
"""Instance-level resonator-pairs table for the 127-neuron dataset.

Replicates combined_graph.py's pair table (schema + definitions verified
against resonator-pairs.87ef7c02.post.json: S_post == G * E_post etc. hold
exactly on all 127 legacy pairs) from the Phase 02 z_matrix artifact.

Definitions (from the legacy file's own metadata):
  G      = sqrt(|w_ab| * |w_ba|)
  E_post = sqrt(post_z(a->b) * post_z(b->a))
  E_pre  = sqrt(pre_z(a->b) * pre_z(b->a))
  E_I    = sqrt( (|w_ab| / I_b) * (|w_ba| / I_a) )
  I_x    = sum of |w| over directed pairs present in the dataset with
           target x (in-set; self-loops included -- there are none)
  S_*    = G * E_*
  ranks  = competition ranks (Excel RANK style), descending, full precision
"""
import json, math, pathlib

HERE = pathlib.Path(__file__).resolve().parent
ZM = json.load(open(HERE / 'run_data' / 'z_matrix.json'))

pairs_in = ZM['pairs']  # source -> target with pre_z, post_z, weight
W = {}
pre = {}
post = {}
I = {}
for p in pairs_in:
    a, b = p['source'], p['target']  # a -> b
    W[(a, b)] = p['weight']
    pre[(a, b)] = p['pre_z']
    post[(a, b)] = p['post_z']
    I[b] = I.get(b, 0.0) + abs(p['weight'])

recip = sorted({(a, b) for (a, b) in W if (b, a) in W and a < b})
rows = []
for a, b in recip:
    w_ab, w_ba = W[(a, b)], W[(b, a)]
    I_a, I_b = I.get(a, 0.0), I.get(b, 0.0)
    G = math.sqrt(abs(w_ab) * abs(w_ba))
    E_post = math.sqrt(post[(a, b)] * post[(b, a)])
    E_pre = math.sqrt(pre[(a, b)] * pre[(b, a)])
    E_I = math.sqrt((abs(w_ab) / I_b) * (abs(w_ba) / I_a)) if I_a and I_b else 0.0
    rows.append({
        'pair': f'{a} \u2194 {b}', 'a': a, 'b': b,
        'w_ab': w_ab, 'w_ba': w_ba,
        'abs_w_ab': abs(w_ab), 'abs_w_ba': abs(w_ba),
        'pre_z_ab': pre[(a, b)], 'pre_z_ba': pre[(b, a)],
        'post_z_ab': post[(a, b)], 'post_z_ba': post[(b, a)],
        'I_a': I_a, 'I_b': I_b,
        'share_a_from_b': abs(w_ba) / I_a if I_a else 0.0,
        'share_b_from_a': abs(w_ab) / I_b if I_b else 0.0,
        'G': G, 'E_post': E_post, 'S_post': G * E_post,
        'E_pre': E_pre, 'S_pre': G * E_pre,
        'E_I': E_I, 'S_I': G * E_I,
    })

def comp_rank(rows, key):
    vals = sorted((r[key] for r in rows), reverse=True)
    for r in rows:
        r[key + '_rank'] = 1 + sum(1 for v in vals if v > r[key])

for k in ('G', 'E_post', 'S_post', 'E_pre', 'S_pre', 'E_I', 'S_I'):
    comp_rank(rows, k)
for r in rows:
    r['AS_I'] = (abs(r['share_a_from_b'] - r['share_b_from_a']) /
                 max(r['share_a_from_b'], r['share_b_from_a'])
                 if max(r['share_a_from_b'], r['share_b_from_a']) else 0.0)

out = {
    'metadata': {
        'dataset': 'FB4Y_hDeltaA_hDeltaH_hDeltaI_hDeltaM_merged_all (instance level)',
        'generator': 'build_resonator_pairs_instance.py (definitions replicated '
                     'from combined_graph.py; verified against the legacy table)',
        'selected_mode': 'post',
        'counts': {'directed_pairs': len(pairs_in),
                   'reciprocal_pairs': len(rows)},
        'definitions': {
            'G': 'sqrt(|w_ab| * |w_ba|)',
            'E_post': 'sqrt(post_z(a->b) * post_z(b->a))',
            'E_pre': 'sqrt(pre_z(a->b) * pre_z(b->a))',
            'E_I': 'sqrt( (|w_ab| / I_b) * (|w_ba| / I_a) )',
            'I': 'sum of |w| over the directed pairs present in this dataset '
                 'with that target (in-set; self-loops included)',
        },
    },
    'pairs': rows,
}
(HERE / 'run_data' / 'resonator_pairs.json').write_text(
    json.dumps(out, indent=1) + '\n')
print(f'{len(rows)} reciprocal pairs; top S_post:')
for r in sorted(rows, key=lambda r: -r['S_post'])[:5]:
    print(f"  {r['pair']}: S_post {r['S_post']:.3f} (G {r['G']:.3f}, "
          f"E_post {r['E_post']:.3f})")
