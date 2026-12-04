# renamed_made_shuffle (2026-12-01): renamed_made_share's cells with the inventory in a new order every round. Does a
# single Qwen agent escape the remake loop when its prompt changes (F66)? Pairs by target with renamed_made (one_agent)
# and renamed_made_share (base, one_vs_multi_token): same targets, notes and made-up names.
# 1. success shuffled vs not, per version; remake share (k12.py's measure)
# 2. the single agents' play: steps, distinct pairs, distinct pairs in unsolved runs, when they solved
import sys, json, glob, runpy, contextlib, io
sys.path.insert(0, sys.argv[1])
from lib import boot, sign_test, mean
with contextlib.redirect_stdout(io.StringIO()):
    k12 = runpy.run_path(sys.argv[1] + '/k12.py')
summary, S = k12['summary'], k12['S']

SH = 'run_renamed_made_shuffle/renamed_made_shuffle'
RM, RMS = 'run_renamed_made/renamed_made', 'run_renamed_made_share/renamed_made_share'
M = ['qwen3-4b', 'qwen3-8b']
cell = lambda m: f'{m}__fully_connected__hintssplit__decoysTrue'
# version -> the unshuffled grid it pairs with
REF = {'base': RMS, 'one_agent': RM, 'one_vs_multi_token': RMS}
RESULTS = {}


def pair(a, b):
    ks = sorted(set(a) & set(b)); x, y = [a[k] for k in ks], [b[k] for k in ks]
    if not ks:
        return None
    m, lo, hi = boot([u - v for u, v in zip(x, y)], cluster=ks)
    w, l, p = sign_test(x, y)
    return {'d': round(100 * m, 1), 'lo': round(100 * lo, 1), 'hi': round(100 * hi, 1), 'w': w, 'l': l, 'p': round(p, 4), 'n': len(ks)}


def show(label, c):
    print(f"  {label:44s} {c['d']:+6.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]  sign {c['w']}/{c['l']} p={c['p']:.3g}")


def play(folder):
    """per run: steps played, distinct pairs, step of the first solve (None if unsolved)"""
    out = {}
    for run in sorted(glob.glob(folder + '/seed0_rep*')):
        target = json.load(open(run + '/meta.json'))['task']['target']
        combos, first = [], None
        for l in open(run + '/events.jsonl'):
            e = json.loads(l)
            if e['kind'] == 'env_step':
                combos.append(tuple(sorted(e['data']['combo'])))
                if first is None and target in e['data']['new_items']:
                    first = len(combos)
        out[int(run.rsplit('rep', 1)[1])] = {'steps': len(combos), 'distinct': len(set(combos)), 'first': first}
    return out


def describe(p):
    un = [x for x in p.values() if x['first'] is None]
    firsts = sorted(x['first'] for x in p.values() if x['first'] is not None)
    return {'steps': round(mean([x['steps'] for x in p.values()]), 1),
            'distinct': round(mean([x['distinct'] for x in p.values()]), 1),
            'distinct_unsolved': round(mean([x['distinct'] for x in un]), 2) if un else None, 'n_unsolved': len(un),
            'first_median': firsts[len(firsts) // 2] if firsts else None, 'first_le4': sum(f <= 4 for f in firsts)}


print('# 1. shuffled inventory: success not shuffled -> shuffled, shuffled - not [95%], remake share')
for m in M:
    RESULTS[m] = {}
    for v, ref in REF.items():
        a, b = S(SH, cell(m), v), S(ref, cell(m), v)
        ra, rb = summary(f'{SH}/{cell(m)}/{v}'), summary(f'{ref}/{cell(m)}/{v}')
        e = {'without': round(100 * mean(list(b.values())), 1), 'with': round(100 * mean(list(a.values())), 1),
             'diff': pair(a, b),
             'remake_without': None if rb['remake'] is None else round(100 * rb['remake'], 1),
             'remake_with': None if ra['remake'] is None else round(100 * ra['remake'], 1)}
        print(f"  {m:9s} {v:18s} {e['without']:5.1f} -> {e['with']:5.1f}   remake {e['remake_without']} -> {e['remake_with']}")
        show('    shuffled - not', e['diff'])
        RESULTS[m][v] = e
    sh = S(SH, cell(m), 'base')
    for v in ['one_agent', 'one_vs_multi_token']:
        show(f'    shuffled: share team - {v}', pair(sh, S(SH, cell(m), v)))

print('\n# 2. single agents: steps, distinct pairs (all runs / unsolved runs), solved at step (median, by step 4)')
for m in M:
    for v, ref in [('one_agent', RM), ('one_vs_multi_token', RMS)]:
        for lab, root in [('not shuffled', ref), ('shuffled', SH)]:
            d = describe(play(f'{root}/{cell(m)}/{v}'))
            print(f"  {m:9s} {v:18s} {lab:12s} steps {d['steps']:5.1f}, distinct {d['distinct']:4.1f}, unsolved runs "
                  f"{d['n_unsolved']:2d} with distinct {d['distinct_unsolved']}, solved at step median {d['first_median']} "
                  f"({d['first_le4']} by step 4)")
            RESULTS[m].setdefault('play', {}).setdefault(v, {})[lab] = d
