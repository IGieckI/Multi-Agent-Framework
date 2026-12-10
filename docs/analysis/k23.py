# steer_repel, steer_repel_llama (S4a of docs/STEERING_2026-12-04.md, F74): six isolated agents on main's 40 targets,
# each steered from round 1 with the pairs its teammates played in the round before: away (repel; repel_failed: only
# the failed ones), toward (attract), a random direction of the same norm (random), or the same pairs as a text line
# (repel_text). all_independent = the silenced team (no steering, shared by every variant); main's fully_connected
# base = the talking team (text channel) on the same targets.
#   python3 docs/analysis/k23.py docs/analysis
# 0. checks: the silenced runs replay main's (F23), round 0 of every steered arm equals the silenced round 0 (the
#    vector starts at round 1), steered calls and scales
# 1. success (solved_any) per arm, then arm - silenced, repel - repel_text, repel - random, attract - random,
#    repel - talk; paired by target (depth, replicate), bootstrap by target, exact sign test
# 2. what agents play from round 1 on (all rounds >= 1, every agent action): share on a pair a teammate played the
#    round before (the steered content; in every arm, also silenced), on a teammate's failed pair, repeats of the
#    agent's own earlier pair, pairs new to the team; distinct pairs per run; paired arm - silenced by target
# Read too once downloaded (prepared 2026-12-09): steer_repel_gemma (gemma3-4b, gemma3-12b: repel, random, repel_text)
# and steer_avoid_talk (main's talking Qwen teams plus the text line: arm avoid_talk)
import sys, json, os
from collections import defaultdict
sys.path.insert(0, sys.argv[1])
from lib import load, f, mean, boot, sign_test

GRIDS = {'qwen3-4b': 'run_steer_repel/steer_repel', 'qwen3-8b': 'run_steer_repel/steer_repel',
         'llama3.2-3b': 'run_steer_repel_llama/steer_repel_llama',
         # Gemma (prepared 2026-12-09: repel, random, repel_text at layer 0.5, alpha 0.032), read once downloaded
         'gemma3-4b': 'run_steer_repel_gemma/steer_repel_gemma', 'gemma3-12b': 'run_steer_repel_gemma/steer_repel_gemma'}
GRIDS = {m: g for m, g in GRIDS.items() if os.path.exists(g + '/runs.csv')}
MAIN = 'run_main/main'
SETTINGS = ['depth1__distractors3', 'depth2__distractors0']
ARMS = ['repel', 'repel_failed', 'attract', 'random', 'repel_text']


def local(run_dir, folder):
    return folder + '/' + run_dir.split('/runs/', 1)[1].split('/', 1)[1]


def pair(c):
    return tuple(sorted(c))


def play(run):
    """from the log: round-0 completions, and per action from round 1: on a mate's previous pair, on a mate's failed
    previous pair, a repeat of the agent's own pair, new to the team; distinct pairs; steered calls and scales"""
    steps, first, scales, steered, calls = [], [], [], 0, 0
    for line in open(run + '/events.jsonl'):
        e = json.loads(line)
        d = e['data']
        if e['kind'] == 'env_step':
            steps.append((e['t'], d['agent'], pair(d['combo']), bool(d['results'])))
        elif e['kind'] == 'llm_call':
            if e['t'] == 0:
                first.append((d.get('agent'), d['completion'].get('text')))
            if e['t'] >= 1:
                calls += 1
                st = d.get('steering')
                if st:
                    steered += 1
                    sc = (d['completion'].get('meta') or {}).get('steering')
                    if sc:
                        scales.append(sc['scale'])
    by_t = defaultdict(list)
    for t, a, p, ok in steps:
        by_t[t].append((a, p, ok))
    seen, own = set(), defaultdict(set)
    out = {'mate': [], 'mate_failed': [], 'own_repeat': [], 'new': []}
    for t in sorted(by_t):
        prev = by_t.get(t - 1, [])
        for a, p, ok in by_t[t]:
            if t >= 1:
                mates = {q for b, q, _ in prev if b != a}
                failed = {q for b, q, okq in prev if b != a and not okq}
                out['mate'].append(p in mates)
                out['mate_failed'].append(p in failed)
                out['own_repeat'].append(p in own[a])
                out['new'].append(p not in seen)
        for a, p, ok in by_t[t]:
            seen.add(p)
            own[a].add(p)
    r = {k: mean(v) if v else None for k, v in out.items()}
    r['n1'] = len(out['mate'])
    r['distinct'] = len(seen)
    r['first'] = sorted(first)
    r['steered'] = steered / calls if calls else None
    r['scale'] = mean(scales) if scales else None
    return r


# arms[model][arm][(setting, rep)] = (solved_any, local run folder)
arms = defaultdict(lambda: defaultdict(dict))
for m, folder in GRIDS.items():
    for r in load(folder + '/runs.csv'):
        if r['model'] != m:
            continue
        s = next(x for x in SETTINGS if x in r['cell'])
        arm = 'silenced' if r['version'] == 'all_independent' else r['variant']
        arms[m][arm][(s, int(r['replicate']))] = (f(r['solved_any']), local(r['run_dir'], folder))
for r in load(MAIN + '/runs.csv'):
    s = r['cell'].split('__', 2)[2]
    if r['model'] in GRIDS and r['protocol'] == 'fully_connected' and s in SETTINGS:
        arm = {'base': 'talk', 'all_independent': 'main_silenced'}.get(r['version'])
        if arm:
            arms[r['model']][arm][(s, int(r['replicate']))] = (f(r['solved_any']), local(r['run_dir'], MAIN))

# steer_avoid_talk (prepared 2026-12-09): main's talking teams plus the text line, read once downloaded
AVOID = 'run_steer_avoid_talk/steer_avoid_talk'
if os.path.exists(AVOID + '/runs.csv'):
    for r in load(AVOID + '/runs.csv'):
        if r['model'] in GRIDS:
            s = next(x for x in SETTINGS if x in r['cell'])
            arms[r['model']]['avoid_talk'][(s, int(r['replicate']))] = (f(r['solved_any']), local(r['run_dir'], AVOID))
    ARMS.append('avoid_talk')
logs = {}


def L(m, arm, k):
    key = (m, arm, k)
    if key not in logs:
        logs[key] = play(arms[m][arm][k][1])
    return logs[key]


def contrast(m, a, b, sub=None):
    ks = sorted(k for k in set(arms[m][a]) & set(arms[m][b]) if sub is None or k[0] == sub)
    if not ks:
        return None
    x, y = [arms[m][a][k][0] for k in ks], [arms[m][b][k][0] for k in ks]
    mm, lo, hi = boot([u - v for u, v in zip(x, y)], cluster=ks, n=4000)
    w, l, p = sign_test(x, y)
    return f'{100 * mm:+6.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]  {w}/{l} p={p:.3g}'


print('== 0. checks ==')
for m in GRIDS:
    ks = sorted(set(arms[m]['silenced']) & set(arms[m]['main_silenced']))  # gemma3-12b: not in main
    same = sum(L(m, 'silenced', k)['first'] == L(m, 'main_silenced', k)['first'] for k in ks)
    eq = sum(arms[m]['silenced'][k][0] == arms[m]['main_silenced'][k][0] for k in ks)
    print(f'{m}: silenced vs main silenced: round-0 completions identical {same}/{len(ks)}, solved_any equal {eq}/{len(ks)}'
          f'  ({contrast(m, "silenced", "main_silenced")})')
    for arm in [a for a in ARMS if arms[m][a]]:
        ks = sorted(arms[m][arm])
        same = sum(L(m, arm, k)['first'] == L(m, 'silenced', k)['first'] for k in ks)
        st = mean([L(m, arm, k)['steered'] for k in ks if L(m, arm, k)['steered'] is not None])
        sc = mean([L(m, arm, k)['scale'] for k in ks if L(m, arm, k)['scale'] is not None])
        print(f'   {arm:12s} round 0 = silenced {same}/{len(ks)}; calls from round 1 with a steering request '
              f'{100 * (st or 0):.0f}%' + (f', mean scale {sc:.1f}' if sc else ''))

print('\n== 1. success (solved_any, %) ==')
for m in GRIDS:
    print(m)
    for s in SETTINGS + [None]:
        rates = '  '.join(f"{a} {100 * mean([v[0] for k, v in arms[m][a].items() if s is None or k[0] == s]):.1f}"
                          for a in ['silenced', 'talk'] + ARMS if arms[m][a])
        print(f"   {s or 'both depths':22s} {rates}")
    for a, b in [(a, 'silenced') for a in ARMS + ['talk']] + [('repel', 'repel_text'), ('repel', 'random'),
                                                              ('attract', 'random'), ('repel_failed', 'random'),
                                                              ('repel', 'talk'), ('repel_text', 'talk'),
                                                              ('avoid_talk', 'talk'), ('avoid_talk', 'repel_text')]:
        if arms[m][a] and arms[m][b]:
            print(f'   {a:>12} - {b:<10} both {contrast(m, a, b)}   | depth 2 {contrast(m, a, b, SETTINGS[1])}')

print('\n== 2. play from round 1 (share of actions, %; distinct pairs per run) ==')
MEAS = ['mate', 'mate_failed', 'own_repeat', 'new']
for m in GRIDS:
    print(m)
    for a in [a for a in ['silenced', 'talk'] + ARMS if arms[m][a]]:
        ks = sorted(arms[m][a])
        rows = [L(m, a, k) for k in ks]
        n1 = sum(r['n1'] for r in rows)
        vals = '  '.join(f"{x} {100 * mean([r[x] for r in rows if r[x] is not None]):5.1f}" for x in MEAS)
        print(f'   {a:12s} actions {n1:4d}  {vals}  distinct {mean([r["distinct"] for r in rows]):.1f}')
    for a in [a for a in ARMS + ['talk'] if arms[m][a]]:
        out = []
        for x in MEAS:
            ks = sorted(k for k in set(arms[m][a]) & set(arms[m]['silenced'])
                        if L(m, a, k)[x] is not None and L(m, 'silenced', k)[x] is not None)
            if ks:
                mm, lo, hi = boot([L(m, a, k)[x] - L(m, 'silenced', k)[x] for k in ks], cluster=ks, n=2000)
                out.append(f'{x} {100 * mm:+5.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]')
        print(f'   {a:>12} - silenced (runs with round 1): ' + '  '.join(out))
    for a, b in [('repel', 'repel_text'), ('repel', 'random')]:
        if not (arms[m][a] and arms[m][b]):
            continue
        out = []
        for x in ('mate', 'own_repeat', 'new'):
            ks = sorted(k for k in set(arms[m][a]) & set(arms[m][b]) if L(m, a, k)[x] is not None and L(m, b, k)[x] is not None)
            mm, lo, hi = boot([L(m, a, k)[x] - L(m, b, k)[x] for k in ks], cluster=ks, n=2000)
            out.append(f'{x} {100 * mm:+5.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]')
        print(f'   {a:>12} - {b}: ' + '  '.join(out))
