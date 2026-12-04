# Induced diversity (2026-12-01, the tutor's control): diversity_screen and diversity, main's 40 targets (H1, H2 of
# docs/HYPOTHESES_2026-12-01.md)
# 1. diversity_screen (12 silenced agents, first round only): per variant, share of first actions right (depth 1 makes
#    the target, depth 2 the intermediate), share of agents on the modal pair, distinct pairs, no answer; the gain of 6
#    independent agents over one that the per-target rates predict (F55's model)
# 2. diversity, silenced teams (all_independent): team success, agent solve rate, team - agent gap and its prediction,
#    each variant against plain, paired by target
# 3. diversity, talk - silenced per variant, and whether talk erases the first round's diversity (modal share by round)
# 4. check: plain replays followup's (qwen3-4b, llama3.2-3b) and main's (gemma3-4b) runs (F23)
import sys, json, glob
from collections import Counter, defaultdict
sys.path.insert(0, sys.argv[1])
from lib import load, boot, fmt, sign_test, mean

SCR, DIV = 'run_diversity_screen/diversity_screen', 'run_diversity/diversity'
M = ['qwen3-4b', 'gemma3-4b', 'llama3.2-3b']
SETTINGS = ['depth1__distractors3', 'depth2__distractors0']
SCR_VARIANTS = ['t0.7', 't1.0', 't1.3', 't1.6', 't2.0', 'shuffle', 'personas', 'personas_shuffle']
DIV_VARIANTS = ['plain', 't1.5', 'shuffle', 'personas']
RESULTS = {}


def moves(run):
    """agents, then per agent its actions by round [(t, pair, right)], and the agents that made the target; right =
    makes the target, or (depth 2) the intermediate"""
    meta = json.load(open(run + '/meta.json'))
    target, inter = meta['task']['target'], (meta['task'].get('intermediate') or [None])[0]
    acts, solved = defaultdict(list), set()
    for line in open(run + '/events.jsonl'):
        e = json.loads(line)
        if e['kind'] == 'env_step':
            a, res = e['data']['agent'], e['data']['results']
            acts[a].append((e['t'], tuple(sorted(e['data']['combo'])), target in res or (inter is not None and inter in res)))
            if target in e['data']['new_items']:
                solved.add(a)
    return sorted(meta['agents']), acts, solved


def first_round(agents, acts):
    """share right (no answer counts as wrong), modal share and distinct pairs among the answers, share answering"""
    first = {a: acts[a][0] for a in agents if acts[a] and acts[a][0][0] == 0}
    c = Counter(x[1] for x in first.values())
    return {'p': sum(x[2] for x in first.values()) / len(agents),
            'modal': c.most_common(1)[0][1] / len(first) if first else None,
            'distinct': len(c), 'answered': len(first) / len(agents)}


def runs(root, cell, version):
    for run in sorted(glob.glob(f'{root}/{cell}/{version}/seed0_rep*')):
        yield int(run.rsplit('rep', 1)[1]), run


def pair(a, b):
    ks = sorted(set(a) & set(b)); x, y = [a[k] for k in ks], [b[k] for k in ks]
    if not ks:
        return None
    m, lo, hi = boot([u - v for u, v in zip(x, y)], cluster=[k[0] if isinstance(k, tuple) else k for k in ks])
    out = {'d': round(100 * m, 1), 'lo': round(100 * lo, 1), 'hi': round(100 * hi, 1), 'n': len(ks)}
    if all(v in (0.0, 1.0) for v in x + y):
        out['w'], out['l'], out['p'] = sign_test(x, y)
    return out


def n2(x, spec='.2f'):
    return '  -  ' if x is None else format(x, spec)


def show(c):
    s = f"{c['d']:+6.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]"
    return s + (f" sign {c['w']}/{c['l']} p={c['p']:.2g}" if 'w' in c else '')


# ---------------------------------------------------------------- 1. screen
print('# 1. diversity_screen: 12 silenced agents, first round. right = share of first actions right; modal = share on')
print('#    the modal pair; gain6 = predicted 6 independent agents - 1 agent from per-target rates; any12 = some agent right')
RESULTS['screen'] = {}
for s in SETTINGS:
    print('==', s)
    for m in M:
        for v in SCR_VARIANTS:
            rows = [first_round(*moves(run)[:2]) for _, run in runs(SCR, f'{m}__fully_connected12__{s}__{v}', 'all_independent')]
            e = {'right': mean([r['p'] for r in rows]), 'modal': mean([r['modal'] for r in rows]),
                 'distinct': mean([r['distinct'] for r in rows]), 'answered': mean([r['answered'] for r in rows]),
                 'gain6': mean([1 - (1 - r['p']) ** 6 - r['p'] for r in rows]),
                 'any12': mean([float(r['p'] > 0) for r in rows]), 'n': len(rows)}
            RESULTS['screen'][(m, s, v)] = e
            print(f"  {m:11s} {v:16s} right {e['right']:.2f}  modal {n2(e['modal'])}  distinct {e['distinct']:4.1f}/12  "
                  f"answered {e['answered']:.2f}  gain6 {100 * e['gain6']:+5.1f}  any12 {e['any12']:.2f}")

# ---------------------------------------------------------------- 2. silenced teams
print('\n# 2. diversity, 6 silenced agents: team success, agent solve rate q, team - q (seen / predicted 1-(1-q)^6 - q),')
print('#    first-round right and modal share; then variant - plain paired by target [95%]')
team, gap, agent = {}, {}, {}
RESULTS['silenced'] = {}
for s in SETTINGS:
    print('==', s)
    for m in M:
        for v in DIV_VARIANTS:
            T, G, A, P, fr = {}, {}, {}, [], []
            for rep, run in runs(DIV, f'{m}__fully_connected__{s}__{v}', 'all_independent'):
                agents, acts, solved = moves(run)
                q = len(solved) / len(agents)
                T[rep], A[rep], G[rep] = float(bool(solved)), q, float(bool(solved)) - q
                P.append(1 - (1 - q) ** len(agents) - q); fr.append(first_round(agents, acts))
            team[(m, s, v)], gap[(m, s, v)], agent[(m, s, v)] = T, G, A
            e = {'team': mean(list(T.values())), 'agent': mean(list(A.values())), 'gap': mean(list(G.values())),
                 'gap_pred': mean(P), 'first_right': mean([r['p'] for r in fr]), 'modal': mean([r['modal'] for r in fr])}
            line = (f"  {m:11s} {v:9s} team {100 * e['team']:5.1f}  agent {100 * e['agent']:5.1f}  gap {100 * e['gap']:+5.1f}"
                    f" (pred {100 * e['gap_pred']:+5.1f})  first right {e['first_right']:.2f} modal {n2(e['modal'])}")
            if v != 'plain':
                b = (m, s, 'plain')
                e['team_vs_plain'], e['gap_vs_plain'], e['agent_vs_plain'] = pair(T, team[b]), pair(G, gap[b]), pair(A, agent[b])
                line += f"\n      vs plain: team {show(e['team_vs_plain'])}; gap {show(e['gap_vs_plain'])}; agent {show(e['agent_vs_plain'])}"
            RESULTS['silenced'][(m, s, v)] = e
            print(line)

# ---------------------------------------------------------------- 3. talk
print('\n# 3. talk - silenced per variant (paired by target), and the modal share of the six agents\' actions by round')
RESULTS['talk'] = {}
for s in SETTINGS:
    print('==', s)
    for m in M:
        for v in DIV_VARIANTS:
            c = f'{m}__fully_connected__{s}__{v}'
            sv = {k: float(r['solved_any']) for k, r in ((int(r['replicate']), r) for r in load(f'{DIV}/runs.csv')
                  if r['cell'] == c and r['version'] == 'base')}
            byround = {}
            for ver in ['all_independent', 'base']:
                per_t = defaultdict(list)
                for _, run in runs(DIV, c, ver):
                    agents, acts, _ = moves(run)
                    for t in range(4):
                        pairs = [x[1] for a in agents for x in acts[a] if x[0] == t]
                        if len(pairs) >= 2:
                            per_t[t].append(Counter(pairs).most_common(1)[0][1] / len(pairs))
                byround[ver] = [mean(per_t[t]) for t in range(4)]
            d = pair(sv, team[(m, s, v)])
            RESULTS['talk'][(m, s, v)] = {'talk': mean(list(sv.values())), 'silenced': mean(list(team[(m, s, v)].values())),
                                          'diff': d, 'modal_by_round': byround}
            r = lambda xs: '/'.join('-' if x is None else f'{x:.2f}' for x in xs)
            print(f"  {m:11s} {v:9s} talk {100 * mean(list(sv.values())):5.1f} silenced {100 * mean(list(team[(m, s, v)].values())):5.1f}"
                  f"  talk - silenced {show(d)}   modal by round silenced {r(byround['all_independent'])} talk {r(byround['base'])}")

# ---------------------------------------------------------------- 4. replay check
print('\n# 4. plain against the runs it replays: same solved_any and total_tokens, run by run')
OLD = {'qwen3-4b': 'run_followup/followup', 'llama3.2-3b': 'run_followup/followup', 'gemma3-4b': 'run_main/main'}
new = {(r['model'], r['depth'], r['distractors'], r['version'], r['replicate']): r for r in load(f'{DIV}/runs.csv') if r['variant'] == 'plain'}
for m, root in OLD.items():
    old = {(r['model'], r['depth'], r['distractors'], r['version'], r['replicate']): r for r in load(f'{root}/runs.csv')
           if r['model'] == m and r['protocol'] == 'fully_connected'}
    ks = [k for k in new if k[0] == m and k in old]
    same = sum(new[k]['solved_any'] == old[k]['solved_any'] and new[k]['total_tokens'] == old[k]['total_tokens'] for k in ks)
    print(f"  {m:11s} {root.split('/')[-1]:9s} {same}/{len(ks)} identical (of {sum(k[0] == m for k in new)} plain runs)")
