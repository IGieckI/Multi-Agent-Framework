# S5 screen (docs/STEERING_2026-12-04.md): steer_noise_screen, 12 silenced agents, first round only, each agent with
# its own fixed random steering direction at mid depth, alpha 0.1 / 0.2 / 0.4 / 0.8, against diversity_screen's t1.0
# (same targets, no steering), t1.6, shuffle and personas (F68). Per cell: share of first actions right (depth 1 makes
# the target, depth 2 the intermediate; no answer counts as wrong), modal share, distinct pairs, share answering, the
# predicted gain of 6 independent agents over one (F55); then noise - t1.0 paired by target [95%, by target].
# Pick steer_noise's alpha: the strongest whose `answered` stays near t1.0's and whose right does not fall.
import sys, json, glob
from collections import Counter, defaultdict
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else 'docs/analysis')
from lib import boot, mean

NOISE, SCR = 'run_steer_noise_screen/steer_noise_screen', 'run_diversity_screen/diversity_screen'
M = ['qwen3-4b', 'gemma3-4b', 'llama3.2-3b']
SETTINGS = ['depth1__distractors3', 'depth2__distractors0']
NOISE_V = ['noise0.1', 'noise0.2', 'noise0.4', 'noise0.8']
REF_V = ['t1.0', 't1.6', 'shuffle', 'personas']
# Gemma3-4B again with small alphas (F75: scaled on its massive-activation token, 0.1-0.8 break it)
NOISE_G = 'run_steer_noise_screen_gemma/steer_noise_screen_gemma'
NOISE_G_V = ['noise0.002', 'noise0.004', 'noise0.008', 'noise0.016', 'noise0.032']


def first_round(run):
    """k16's measures of one run's first round, and the steering scales logged"""
    meta = json.load(open(run + '/meta.json'))
    target, inter = meta['task']['target'], (meta['task'].get('intermediate') or [None])[0]
    agents, first, scales = sorted(meta['agents']), {}, []
    for line in open(run + '/events.jsonl'):
        e = json.loads(line)
        d = e['data']
        if e['kind'] == 'env_step' and e['t'] == 0:
            first[d['agent']] = (tuple(sorted(d['combo'])), target in d['results'] or (inter is not None and inter in d['results']))
        elif e['kind'] == 'llm_call' and (st := (d['completion'].get('meta') or {}).get('steering')):
            scales.append(st['scale'])
    c = Counter(p for p, _ in first.values())
    return {'p': sum(r for _, r in first.values()) / len(agents),
            'modal': c.most_common(1)[0][1] / len(first) if first else None,
            'distinct': len(c), 'answered': len(first) / len(agents), 'scale': mean(scales) if scales else None}


def cell(root, m, s, v):
    out = {}
    for run in sorted(glob.glob(f'{root}/{m}__fully_connected12__{s}__{v}/all_independent/seed0_rep*')):
        out[int(run.rsplit('rep', 1)[1])] = first_round(run)
    return out


def paired(a, b, key):
    ks = sorted(k for k in set(a) & set(b) if a[k][key] is not None and b[k][key] is not None)
    if not ks:
        return '  n/a'
    m, lo, hi = boot([a[k][key] - b[k][key] for k in ks], cluster=ks, n=2000)
    return f"{100 * m:+5.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


print('# right = first actions right; modal = share on the modal pair; answered = share with a parsed first answer;')
print('# gain6 = predicted 6 independent agents - 1 agent; scale = mean steering norm logged; then - t1.0 by target')
for s in SETTINGS:
    print('==', s)
    for m in M:
        ref = cell(SCR, m, s, 't1.0')
        for root, vs in ((SCR, REF_V), (NOISE, NOISE_V), (NOISE_G, NOISE_G_V)):
            for v in vs:
                c = ref if v == 't1.0' else cell(root, m, s, v)
                rows = list(c.values())
                if not rows:
                    if root != NOISE_G:
                        print(f"  {m:11s} {v:10s} (no runs)")
                    continue
                g = mean([1 - (1 - r['p']) ** 6 - r['p'] for r in rows])
                sc = mean([r['scale'] for r in rows if r['scale'] is not None])
                line = (f"  {m:11s} {v:10s} right {mean([r['p'] for r in rows]):.2f}  modal {mean([r['modal'] for r in rows if r['modal'] is not None]) or 0:.2f}"
                        f"  distinct {mean([r['distinct'] for r in rows]):4.1f}  answered {mean([r['answered'] for r in rows]):.2f}"
                        f"  gain6 {100 * g:+5.1f}" + (f"  scale {sc:.1f}" if sc else ''))
                if v != 't1.0':
                    line += f"  | right {paired(c, ref, 'p')}  modal {paired(c, ref, 'modal')}"
                print(line)
