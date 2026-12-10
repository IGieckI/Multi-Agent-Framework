# steer_noise (S5, second step; F75): diversity's design (6 agents, 4 rounds, main's 40 targets) with a fixed random
# steering direction per agent (layer 0.5, alpha 0.8) instead of temperature, shuffle or personas; qwen3-4b and
# llama3.2-3b. Pairs by target with diversity's plain, t1.5, shuffle and personas cells (F68, F69).
#   python3 docs/analysis/k25.py docs/analysis
# H1: silenced team, agent solve rate, team - agent gap (seen and F55's prediction), first-round right and modal
#     share; noise - plain and noise - shuffle paired by target
# H2: talk - silenced; modal share of the six agents' actions by round (does talk pull the steered agents together?)
# Also: no-op turns (the vector breaking the answer) per arm
import sys, os, glob, json, runpy, contextlib, io
from collections import Counter, defaultdict
sys.path.insert(0, sys.argv[1])
from lib import load, mean
with contextlib.redirect_stdout(io.StringIO()):
    k16 = runpy.run_path(sys.argv[1] + '/k16.py')
moves, first_round, pair, show = k16['moves'], k16['first_round'], k16['pair'], k16['show']

NOISE, DIV = 'run_steer_noise/steer_noise', 'run_diversity/diversity'
M = ['qwen3-4b', 'llama3.2-3b']
SETTINGS = ['depth1__distractors3', 'depth2__distractors0']
VARIANTS = [(DIV, 'plain'), (DIV, 't1.5'), (DIV, 'shuffle'), (DIV, 'personas'), (NOISE, 'noise0.8')]
# Gemma3-4B at alpha 0.032 (steer_noise_gemma, prepared 2026-12-09; F79), read once downloaded: its noise cell is
# reported under the name noise0.8 so that the contrasts below stay the same
NOISE_G = 'run_steer_noise_gemma/steer_noise_gemma'
if os.path.exists(NOISE_G + '/runs.csv'):
    M.append('gemma3-4b')


def where(m, root, v):
    """the folder and cell variant of (model, variant): Gemma's noise is noise0.032 in its own grid"""
    if m == 'gemma3-4b' and v == 'noise0.8':
        return NOISE_G, 'noise0.032'
    return root, v


def runs(root, cell, version):
    for run in sorted(glob.glob(f'{root}/{cell}/{version}/seed0_rep*')):
        yield int(run.rsplit('rep', 1)[1]), run


def noops(run):
    return sum(json.loads(l)['kind'] == 'no_op' for l in open(run + '/events.jsonl'))


team, gap, agent, talk, modal_r, noop = {}, {}, {}, {}, {}, {}
for m in M:
    for s in SETTINGS:
        for root0, v in VARIANTS:
            root, v1 = where(m, root0, v)
            c = f'{m}__fully_connected__{s}__{v1}'
            T, G, A, P, fr, no = {}, {}, {}, [], [], []
            for rep, run in runs(root, c, 'all_independent'):
                agents, acts, solved = moves(run)
                q = len(solved) / len(agents)
                k = f'{s}|{rep}'   # a string: k16's pair() clusters tuple keys by their first element
                T[k], A[k], G[k] = float(bool(solved)), q, float(bool(solved)) - q
                P.append(1 - (1 - q) ** len(agents) - q)
                fr.append(first_round(agents, acts))
                no.append(noops(run))
            team[(m, s, v)], gap[(m, s, v)], agent[(m, s, v)] = T, G, A
            talk[(m, s, v)] = {f"{s}|{r['replicate']}": float(r['solved_any']) for r in load(f'{root}/runs.csv')
                               if r['cell'] == c and r['version'] == 'base'}
            byround = {}
            for ver in ['all_independent', 'base']:
                per_t = defaultdict(list)
                for _, run in runs(root, c, ver):
                    agents, acts, _ = moves(run)
                    for t in range(4):
                        pairs = [x[1] for a in agents for x in acts[a] if x[0] == t]
                        if len(pairs) >= 2:
                            per_t[t].append(Counter(pairs).most_common(1)[0][1] / len(pairs))
                    if ver == 'base':
                        no.append(noops(run))
                byround[ver] = [mean(per_t[t]) for t in range(4)]
            modal_r[(m, s, v)] = byround
            noop[(m, s, v)] = mean(no)
            e = (mean(list(T.values())), mean(list(A.values())), mean(list(G.values())), mean(P),
                 mean([r['p'] for r in fr]), mean([r['modal'] for r in fr if r['modal'] is not None]))
            print(f'{m:11s} {s:21s} {v:9s} silenced team {100 * e[0]:5.1f}  agent {100 * e[1]:5.1f}  gap {100 * e[2]:+5.1f}'
                  f' (pred {100 * e[3]:+5.1f})  first right {e[4]:.2f} modal {e[5]:.2f}  talk {100 * mean(list(talk[(m, s, v)].values())):5.1f}'
                  f'  no-ops/run {noop[(m, s, v)]:.1f}')


def pooled(d, m, v):
    return {k: x for s in SETTINGS for k, x in d[(m, s, v)].items()}


print('\n== H1: noise against the other variants, silenced, both depths pooled (by target) ==')
for m in M:
    for ref in ['plain', 't1.5', 'shuffle', 'personas']:
        print(f'{m:11s} noise0.8 - {ref:9s} team {show(pair(pooled(team, m, "noise0.8"), pooled(team, m, ref)))}'
              f'; gap {show(pair(pooled(gap, m, "noise0.8"), pooled(gap, m, ref)))}'
              f'; agent {show(pair(pooled(agent, m, "noise0.8"), pooled(agent, m, ref)))}')
    for s in SETTINGS:
        print(f'   {s}: noise - plain team {show(pair(team[(m, s, "noise0.8")], team[(m, s, "plain")]))}')

print('\n== H2: talk - silenced (by target), modal share by round (silenced / talk) ==')
for m in M:
    for _, v in VARIANTS:
        d = pair(pooled(talk, m, v), pooled(team, m, v))
        r = lambda xs: '/'.join('-' if x is None else f'{x:.2f}' for x in xs)
        rounds = '  '.join(f"{s.split('__')[0]} {r(modal_r[(m, s, v)]['all_independent'])} | {r(modal_r[(m, s, v)]['base'])}"
                           for s in SETTINGS)
        print(f'{m:11s} {v:9s} talk - silenced {show(d)}   {rounds}')
    print(f'{m:11s} talk: noise0.8 - plain {show(pair(pooled(talk, m, "noise0.8"), pooled(talk, m, "plain")))}'
          f'; noise0.8 - shuffle {show(pair(pooled(talk, m, "noise0.8"), pooled(talk, m, "shuffle")))}')
