# renamed_made / renamed_made_share (made-up names + the "Items you made" line, 2026-11-22) against renamed /
# renamed_share (same targets, notes and names, run by run): F65, F66
# 1. made - not made by model, cell and version; remake share (k12.py's measure)
# 2. the token-matched single agent (one_vs_multi_token: both path notes, the team's tokens, sees what is left)
#    against one agent with 4 steps and the team; steps it played, distinct pairs, when it solved
# 3. the share instruction with the made line: share - one agent, share - token-matched agent; who tells, who plays
import sys, json, glob, runpy, contextlib, io
from collections import defaultdict
sys.path.insert(0, sys.argv[1])
from lib import load, boot, fmt, sign_test, mean
with contextlib.redirect_stdout(io.StringIO()):
    k12 = runpy.run_path(sys.argv[1] + '/k12.py')
summary, S = k12['summary'], k12['S']

RN, RNS = 'run_renamed/renamed', 'run_renamed_share/renamed_share'
RM, RMS = 'run_renamed_made/renamed_made', 'run_renamed_made_share/renamed_made_share'
M = ['qwen3-4b', 'qwen3-8b', 'gemma3-4b', 'gemma3-12b']
cell = lambda m, h: f'{m}__fully_connected__hints{h}__decoysTrue'
VERS = ['all_independent', 'base', 'one_agent']
RESULTS = {}


def pair(a, b):
    ks = sorted(set(a) & set(b)); x, y = [a[k] for k in ks], [b[k] for k in ks]
    if not ks:
        return None
    m, lo, hi = boot([u - v for u, v in zip(x, y)], cluster=ks)
    w, l, p = sign_test(x, y)
    return {'d': round(100 * m, 1), 'lo': round(100 * lo, 1), 'hi': round(100 * hi, 1), 'w': w, 'l': l, 'p': round(p, 4), 'n': len(ks)}


def rate(x):
    return round(100 * mean(list(x.values())), 1) if x else None


def show(label, c):
    if c is None:
        print(f'  {label:44s} (no pairs)'); return
    print(f"  {label:44s} {c['d']:+6.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]  sign {c['w']}/{c['l']} p={c['p']:.3g}")


def token_runs(folder):
    """per run of a folder: steps played, distinct pairs, step of the first solve, tokens"""
    out = {}
    for run in sorted(glob.glob(folder + '/seed0_rep*')):
        rep = int(run.rsplit('rep', 1)[1]); combos, first = [], None
        for l in open(run + '/events.jsonl'):
            e = json.loads(l)
            if e['kind'] == 'env_step':
                combos.append(tuple(sorted(e['data']['combo'])))
                if first is None and json.load(open(run + '/meta.json'))['task']['target'] in e['data']['new_items']:
                    first = len(combos)
        out[rep] = {'steps': len(combos), 'distinct': len(set(combos)), 'first': first}
    return out


rows = {}
for root in (RM, RMS):
    rows[root] = {(r['cell'], r['version'], int(r['replicate'])): r for r in load(f'{root}/runs.csv')}
tok = lambda root, c, v: mean([float(r['total_tokens']) for (c_, v_, _), r in rows[root].items() if c_ == c and v_ == v])

print('# 1. made line on renamed items: success not made -> made, made - not made [95%], remake share')
for m in M:
    RESULTS[m] = {}
    for h in ['split', 'all']:
        e = {}
        for v in VERS:
            a, b = S(RM, cell(m, h), v), S(RN, cell(m, h), v)
            ra, rb = summary(f'{RM}/{cell(m, h)}/{v}'), summary(f'{RN}/{cell(m, h)}/{v}')
            e[v] = {'without': rate(b), 'with': rate(a), 'diff': pair(a, b),
                    'remake_without': round(100 * rb['remake'], 1) if rb['remake'] is not None else None,
                    'remake_with': round(100 * ra['remake'], 1) if ra['remake'] is not None else None}
            print(f"  {m:11s} {h:5s} {v:16s} {rate(b):5.1f} -> {rate(a):5.1f}", end='')
            show('', e[v]['diff'])
            print(f"      remake {e[v]['remake_without']} -> {e[v]['remake_with']}  (n {rb['n_remake']} / {ra['n_remake']})")
        mute, talk = S(RM, cell(m, h), 'all_independent'), S(RM, cell(m, h), 'base')
        e['talk_minus_mute'] = pair(talk, mute)
        show(f'{m} {h} made: talk - silenced', e['talk_minus_mute'])
        RESULTS[m][h] = e

print('\n# 2. token-matched single agent (both path notes, the team talk run\'s tokens)')
for m in M:
    for h, root, ref in [('split', RM, 'base'), ('all', RM, 'base'), ('split_share', RMS, 'base')]:
        c = cell(m, 'split' if h != 'all' else 'all')
        tm, one = S(root, c, 'one_vs_multi_token'), S(RM, c, 'one_agent')
        team = S(root, c, ref)
        tr = token_runs(f'{root}/{c}/one_vs_multi_token')
        steps = [x['steps'] for x in tr.values()]; dist = [x['distinct'] for x in tr.values()]
        firsts = sorted(x['first'] for x in tr.values() if x['first'] is not None)
        e = {'token': rate(tm), 'one': rate(one), 'team': rate(team), 'token_minus_one': pair(tm, one),
             'team_minus_token': pair(team, tm), 'steps': round(mean(steps), 1), 'distinct': round(mean(dist), 1),
             'first_median': firsts[len(firsts) // 2] if firsts else None, 'first_le4': sum(f <= 4 for f in firsts),
             'tokens_token': round(tok(root, c, 'one_vs_multi_token')), 'tokens_team': round(tok(root, c, ref))}
        print(f"  {m:11s} {h:11s} token-matched {e['token']:5.1f}, one agent {e['one']:5.1f}, team ({'share' if 'share' in h else 'talk'}) {e['team']:5.1f};"
              f" steps {e['steps']}, distinct pairs {e['distinct']}, solved at step median {e['first_median']} ({e['first_le4']} by step 4);"
              f" tokens {e['tokens_token']} vs team {e['tokens_team']}")
        show('    token-matched - one agent', e['token_minus_one'])
        show('    team - token-matched', e['team_minus_token'])
        RESULTS[m].setdefault('token', {})[h] = e

print('\n# 3. share instruction with the made line (renamed_made_share) against renamed_share and renamed_made')
for m in M:
    c = cell(m, 'split')
    sh, sh0 = S(RMS, c, 'base'), S(RNS, c, 'base')
    talk, one, mute = S(RM, c, 'base'), S(RM, c, 'one_agent'), S(RM, c, 'all_independent')
    allmute = S(RM, cell(m, 'all'), 'all_independent')
    lg, lg0 = summary(f'{RMS}/{c}/base'), summary(f'{RNS}/{c}/base')
    e = {'share': rate(sh), 'share_old': rate(sh0), 'made_minus_not': pair(sh, sh0), 'share_minus_talk': pair(sh, talk),
         'share_minus_one': pair(sh, one), 'share_minus_token': pair(sh, S(RMS, c, 'one_vs_multi_token')),
         'share_minus_all_mute': pair(sh, allmute),
         'named': round(100 * lg['tgt_named'], 1), 'named_old': round(100 * lg0['tgt_named'], 1),
         'play': round(100 * lg['tgt_play'], 1) if lg['tgt_play'] is not None else None,
         'play_old': round(100 * lg0['tgt_play'], 1) if lg0['tgt_play'] is not None else None,
         'n_play': lg['n_play'], 'solvers': dict(lg['solvers']),
         'remake': round(100 * lg['remake'], 1) if lg['remake'] is not None else None,
         'remake_old': round(100 * lg0['remake'], 1) if lg0['remake'] is not None else None}
    print(f"  {m:11s} share {e['share_old']} -> {e['share']} (made); holder names target recipe {e['named_old']}% -> {e['named']}%,"
          f" told receivers play it {e['play_old']}% -> {e['play']}% (n {e['n_play']}); remake {e['remake_old']} -> {e['remake']}; solvers {e['solvers']}")
    for k in ['made_minus_not', 'share_minus_talk', 'share_minus_one', 'share_minus_token', 'share_minus_all_mute']:
        show('    ' + k, e[k])
    RESULTS[m]['share'] = e
