# steer_attract and steer_notes (S4b, S4c of docs/STEERING_2026-12-04.md; F72, F76): pooling split notes when the
# content arrives as a vector. renamed_made(_share)'s split teams (made-up names, made line, decoy notes; the same
# targets, notes and names by replicate).
# steer_attract: fully connected with the share instruction; each receiver steered toward the pairs named in the
#   messages it just received (told) or a random direction (told_random). Text arm: renamed_made_share base.
# steer_notes: isolated (no text); each agent steered toward its teammates' notes it can play now (notes), random
#   (notes_random), or the same pairs as a text line (notes_text); *_nodecoys: only the two path notes are dealt.
#   Silenced: its all_independent (with and without decoys); references: renamed_made base (talk), renamed_made_share
#   base (share).
#   python3 docs/analysis/k24.py docs/analysis
# Per run, rebuilt from the log for every agent and round: its inventory (starting items + what it made), the pairs
# named in messages delivered to it (the engine's 'a' and 'b' rule, playable only), its teammates' notes it can play
# now and whose result it lacks (mates_notes' rule). Measures: solved_any; uptake = share of agent-turns with such
# pairs whose action is one of them (path recipe / decoy); the two-step agent (holds the target's note, lacks the
# intermediate) plays the intermediate's recipe at some round; decoy share of all actions.
# 0. checks: round 0 of told / told_random equals renamed_made_share's (no inbox yet); the silenced arms replay
#    renamed_made's; the steering's logged pairs equal the rebuilt ones
# 1. success per arm and paired contrasts (by target, exact sign test)
# 2. what agents play
import sys, json, re
from collections import defaultdict
sys.path.insert(0, sys.argv[1])
from lib import load, f, mean, boot, sign_test

NAMED_PAIR = re.compile(r"'([^']+)' and '([^']+)'")
MODELS = ['qwen3-4b', 'qwen3-8b']
G = {'attract': 'run_steer_attract/steer_attract', 'notes': 'run_steer_notes/steer_notes',
     'rm': 'run_renamed_made/renamed_made', 'rms': 'run_renamed_made_share/renamed_made_share'}


def local(run_dir, folder):
    return folder + '/' + run_dir.split('/runs/', 1)[1].split('/', 1)[1]


def canon(a, b):
    return tuple(sorted((a, b)))


def play(run):
    meta = json.load(open(run + '/meta.json'))
    task, notes = meta['task'], meta['notes']
    inter, target = canon(*task['path'][0][:2]), canon(*task['path'][1][:2])
    inter_item = task['path'][0][2]
    inv = {a: set(task['initial']) for a in notes}
    inbox = defaultdict(list)          # (agent, round) -> texts
    steps, first, logged = defaultdict(dict), [], {}
    for line in open(run + '/events.jsonl'):
        e = json.loads(line)
        d = e['data']
        if e['kind'] == 'msg_published' and d['message']['type'] == 'message':
            for r in d['receivers']:
                inbox[(r, d['due'])].append(d['message']['payload'].get('text', ''))
        elif e['kind'] == 'env_step':
            steps[e['t']][d['agent']] = (canon(*d['combo']), d['results'])
        elif e['kind'] == 'llm_call':
            if e['t'] == 0:
                first.append((d.get('agent'), d['completion'].get('text')))
            st = d.get('steering')
            if st and st.get('toward'):
                logged[(d['agent'], e['t'])] = {canon(*NAMED_PAIR.search(x).groups()) for x in st['toward']}
    # who holds which path note
    t_holder = [a for a, ns in notes.items() if any(canon(x, y) == target for x, y, _ in ns)]
    turns = []
    for t in sorted(steps):
        for a in sorted(notes):
            if a not in steps[t]:
                continue
            items = inv[a]
            told = {canon(x, y) for txt in inbox[(a, t)] for x, y in NAMED_PAIR.findall(txt) if x in items and y in items}
            mnotes = {canon(x, y) for b, ns in notes.items() if b != a for x, y, r in ns
                      if r not in items and x in items and y in items}
            act, res = steps[t][a]
            turns.append({'t': t, 'agent': a, 'act': act, 'told': told, 'notes': mnotes, 'has_inter': inter_item in items,
                          't_holder': a in t_holder, 'logged': logged.get((a, t))})
        for a, (act, res) in steps[t].items():
            inv[a] |= set(res)
    deco = {canon(x, y) for ns in notes.values() for x, y, _ in ns} - {inter, target}
    out = {'first': sorted(first), 'turns': turns, 'inter': inter, 'target': target, 'decoys': deco}
    # two-step agent: a target-note holder that lacks the intermediate at round 0
    two = [x for x in turns if x['t_holder'] and not x['has_inter']]
    out['two_inter'] = float(any(x['act'] == inter for x in two)) if two else None
    out['decoy_share'] = mean([x['act'] in deco for x in turns]) if turns else None
    return out


def uptake(o, key, which=None):
    """share of agent-turns with pairs of this kind whose action is one of them; which: 'path' / 'decoy' / None"""
    rows = []
    for x in o['turns']:
        pool = x[key]
        if which == 'path':
            pool = pool & {o['inter'], o['target']}
        elif which == 'decoy':
            pool = pool & o['decoys']
        if pool:
            rows.append(x['act'] in pool)
    return mean(rows) if rows else None


# arms[model][arm][rep] = (solved_any, folder)
arms = defaultdict(lambda: defaultdict(dict))
for name, folder in G.items():
    for r in load(folder + '/runs.csv'):
        if r['model'] not in MODELS or 'hintssplit' not in r['cell']:
            continue
        v, var = r['version'], r.get('variant', '')
        if name == 'attract':
            arm = var
        elif name == 'notes':
            nod = 'nodecoys' in var
            arm = ('silenced_nodecoys' if nod else 'silenced') if v == 'all_independent' else var
        elif name == 'rm':
            arm = {'base': 'talk', 'all_independent': 'rm_silenced'}.get(v)
        else:
            arm = 'share' if v == 'base' else None
        if arm:
            arms[r['model']][arm][int(r['replicate'])] = (f(r['solved_any']), local(r['run_dir'], folder))
logs = {}


def L(m, arm, k):
    if (m, arm, k) not in logs:
        logs[(m, arm, k)] = play(arms[m][arm][k][1])
    return logs[(m, arm, k)]


def contrast(m, a, b):
    ks = sorted(set(arms[m][a]) & set(arms[m][b]))
    x, y = [arms[m][a][k][0] for k in ks], [arms[m][b][k][0] for k in ks]
    mm, lo, hi = boot([u - v for u, v in zip(x, y)], cluster=ks, n=4000)
    w, l, p = sign_test(x, y)
    return f'{100 * mm:+6.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]  {w}/{l} p={p:.3g}'


def pmeas(m, a, b, fn):
    ks = sorted(k for k in set(arms[m][a]) & set(arms[m][b]) if fn(L(m, a, k)) is not None and fn(L(m, b, k)) is not None)
    if len(ks) < 3:
        return '  n/a'
    mm, lo, hi = boot([fn(L(m, a, k)) - fn(L(m, b, k)) for k in ks], cluster=ks, n=2000)
    return f'{100 * mm:+5.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] (n={len(ks)})'


print('== 0. checks ==')
for m in MODELS:
    for a, b in [('told', 'share'), ('told_random', 'share'), ('silenced', 'rm_silenced')]:
        ks = sorted(set(arms[m][a]) & set(arms[m][b]))
        same = sum(L(m, a, k)['first'] == L(m, b, k)['first'] for k in ks)
        print(f'{m}: round 0 of {a} = {b} in {same}/{len(ks)} runs')
    for a in ['told', 'notes', 'notes_nodecoys', 'notes_text']:
        rows = [x for k in arms[m][a] for x in L(m, a, k)['turns'] if x['logged'] is not None]
        key = 'told' if a == 'told' else 'notes'
        agree = sum(x['logged'] == x[key] for x in rows)
        print(f'   {a}: logged pairs = rebuilt {agree}/{len(rows)} turns')

print('\n== 1. success (solved_any, %) and contrasts by target ==')
for m in MODELS:
    print(m, '  ' + '  '.join(f'{a} {100 * mean([v[0] for v in arms[m][a].values()]):.1f}' for a in sorted(arms[m])))
    for a, b in [('told', 'share'), ('told', 'told_random'), ('told_random', 'share'),
                 ('notes', 'silenced'), ('notes', 'notes_text'), ('notes', 'notes_random'), ('notes_text', 'silenced'),
                 ('notes_random', 'silenced'), ('notes', 'talk'), ('notes_text', 'talk'), ('notes', 'share'),
                 ('notes_nodecoys', 'silenced_nodecoys'), ('notes_nodecoys', 'notes_nodecoys_text'),
                 ('notes_nodecoys', 'notes_nodecoys_random'), ('notes_nodecoys_text', 'silenced_nodecoys'),
                 ('notes_nodecoys_text', 'share'), ('notes_nodecoys', 'share'), ('silenced', 'rm_silenced')]:
        print(f'   {a:>20} - {b:<20} {contrast(m, a, b)}')

print('\n== 2. play ==')
print('# told: of turns with a pair named in a delivered message, share playing one (path recipes / decoys);')
print('# notes: of turns with a teammate note playable now, share playing one; two_inter: runs where the target-note')
print('# holder (lacking the intermediate) plays the intermediate\'s recipe; decoys: share of all actions on a decoy note')
for m in MODELS:
    print(m)
    for a in sorted(arms[m]):
        os_ = [L(m, a, k) for k in sorted(arms[m][a])]
        def avg(fn):
            v = [fn(o) for o in os_ if fn(o) is not None]
            return f'{100 * mean(v):5.1f}' if v else '  n/a'
        print(f'   {a:22s} told {avg(lambda o: uptake(o, "told"))} (path {avg(lambda o: uptake(o, "told", "path"))},'
              f' decoy {avg(lambda o: uptake(o, "told", "decoy"))})  notes {avg(lambda o: uptake(o, "notes"))} (path'
              f' {avg(lambda o: uptake(o, "notes", "path"))}, decoy {avg(lambda o: uptake(o, "notes", "decoy"))})'
              f'  two_inter {avg(lambda o: o["two_inter"])}  decoys {avg(lambda o: o["decoy_share"])}')
    for a, b, key in [('told', 'share', 'told'), ('told', 'told_random', 'told'), ('notes', 'silenced', 'notes'),
                      ('notes', 'notes_text', 'notes'), ('notes', 'notes_random', 'notes'),
                      ('notes_nodecoys', 'silenced_nodecoys', 'notes'), ('notes_nodecoys', 'notes_nodecoys_text', 'notes')]:
        print(f'   {a:>16} - {b:<18} uptake {pmeas(m, a, b, lambda o: uptake(o, key))}  path '
              f'{pmeas(m, a, b, lambda o: uptake(o, key, "path"))}  decoy {pmeas(m, a, b, lambda o: uptake(o, key, "decoy"))}'
              f'  two_inter {pmeas(m, a, b, lambda o: o["two_inter"])}')
    # round 1 of told vs share: the same inbox (round 0 identical), vector or not
    for a in ('told', 'told_random'):
        both = [(k, x, y) for k in sorted(set(arms[m][a]) & set(arms[m]['share'])) if L(m, a, k)['first'] == L(m, 'share', k)['first']
                for x in L(m, a, k)['turns'] for y in L(m, 'share', k)['turns']
                if x['t'] == 1 and y['t'] == 1 and x['agent'] == y['agent'] and x['told'] and x['told'] == y['told']]
        for which in (None, 'path', 'decoy'):
            rows = []
            for k, x, y in both:
                o = L(m, a, k)
                pool = x['told'] if which is None else x['told'] & ({o['inter'], o['target']} if which == 'path' else o['decoys'])
                if pool:
                    rows.append((k, (x['act'] in pool) - (y['act'] in pool), x['act'] in pool, y['act'] in pool))
            if rows:
                mm, lo, hi = boot([r[1] for r in rows], cluster=[r[0] for r in rows], n=2000)
                print(f'   round 1, same inbox, {a} - share, plays a told {which or "pair"}: {100 * mean([r[2] for r in rows]):.1f}'
                      f' vs {100 * mean([r[3] for r in rows]):.1f}%  {100 * mm:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] ({len(rows)} turns)')
