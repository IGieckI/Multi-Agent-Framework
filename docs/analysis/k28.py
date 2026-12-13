# puzzle_pool and puzzle_pool_share, part 2 (k21 has the rates and contrasts): the checks against the logs, H1 with
# F55's prediction, H2 by round, and whether receivers use the clues they are told.
#   python3 docs/analysis/k28.py docs/analysis [run_puzzle_pool] [run_puzzle_pool_share]
# 0. check: runs.csv's solved_any / solved_vote / first-round numbers recomputed from events.jsonl (env_step answers
#    against the solution); the same puzzle and deal in every arm of a replicate; one_agent split = one_agent all
# 1. H1 (clues all, silenced): first-round modal share, agents right, any of 6 seen vs F55's prediction 1-(1-p)^6
#    from the same agents' per-puzzle rate p, and out of sample (agents 0-2's rate predicts any of agents 3-5 and the
#    reverse); the gap team - mean agent at the end; silenced team - one agent
# 2. H2 (clues all): modal share and agents right by round, talk vs silenced
# 3. clue uptake (split talk, share, against split silenced on the same puzzle and deal): share of agents' last
#    answers that satisfy their own clues, a teammate's clue told before the last round, a teammate's clue not told;
#    told = the clue's sentence quoted in a message (a strict reading; k21's word test also counts answers that
#    happen to contain a clue's words); answers consistent with everything the agent holds or was told vs right
import sys, os, json, re
from collections import defaultdict, Counter
sys.path.insert(0, sys.argv[1])
from lib import load, f, mean, boot, sign_test

POOL = (sys.argv[2] if len(sys.argv) > 2 else 'run_puzzle_pool') + '/puzzle_pool'
SHARE = (sys.argv[3] if len(sys.argv) > 3 else 'run_puzzle_pool_share') + '/puzzle_pool_share'
MODELS = ['qwen3-4b', 'qwen3-8b', 'gemma3-4b', 'gemma3-12b']


def local(run_dir, folder):
    return folder + '/' + run_dir.split('/runs/', 1)[1].split('/', 1)[1]


rows = defaultdict(dict)
for folder in (POOL, SHARE):
    for r in load(folder + '/runs.csv'):
        setting = 'share' if folder == SHARE else re.search(r'__clues(all|split)', r['cell']).group(1)
        r['local'] = local(r['run_dir'], folder)
        rows[(r['model'], setting, r['version'])][int(r['replicate'])] = r

_cache = {}


def run(path):
    """meta, answers[agent][round] (env_step), messages [(round, sender, text)]"""
    if path in _cache:
        return _cache[path]
    meta = json.load(open(path + '/meta.json'))
    answers, msgs = defaultdict(dict), []
    for line in open(path + '/events.jsonl'):
        e = json.loads(line)
        if e['kind'] == 'env_step':
            answers[e['data']['agent']][e['t']] = e['data']['answer']
        elif e['kind'] == 'msg_published' and e['data']['message']['type'] == 'message':
            x = e['data']['message']
            msgs.append((e['tick'], x['sender'], str(x['payload'].get('text', ''))))
    _cache[path] = meta, answers, msgs
    return _cache[path]


def assignment(task, answer):
    """an answer [[person, [value per category]]] -> per category, the index of each person's value (the
    generator's encoding: values sorted as in the task), or None"""
    people = task['people']
    vals = [v for _, v in task['categories']]
    by = {p: items for p, items in answer}
    try:
        return tuple(tuple(vals[c].index(by[p][c]) for p in people) for c in range(len(vals)))
    except (KeyError, ValueError, IndexError):
        return None


def holds(clue, a):
    kind = clue[0]
    if kind == 'is':
        return a[clue[2]][clue[1]] == clue[3]
    if kind == 'not':
        return a[clue[2]][clue[1]] != clue[3]
    _, c, v, c2, v2 = clue
    person = a[c].index(v)
    return (a[c2][person] == v2) == (kind == 'same')


def norm(s):
    return re.sub(r'[^a-z ]', ' ', s.lower()).split()


def quoted(clue, text):
    """the clue's sentence appears in the text (words in order, punctuation and case ignored)"""
    c, t = ' '.join(norm(clue)), ' '.join(norm(text))
    return f' {c} ' in f' {t} '


def last(answers, agent):
    by = answers.get(agent, {})
    return by[max(by)] if by else None


def pct(xs):
    xs = [x for x in xs if x is not None]
    return f'{100 * mean(xs):5.1f}' if xs else '    -'


def contrast(a, b):
    ks = sorted(set(a) & set(b))
    x, y = [a[k] for k in ks], [b[k] for k in ks]
    m, lo, hi = boot([u - v for u, v in zip(x, y)])
    w, l, p = sign_test(x, y)
    return f'{100 * m:+6.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]  {w}/{l} p={p:.3g}'


print('# 0. checks')
bad = Counter()
for (m, s, v), arm in rows.items():
    for k, r in arm.items():
        meta, answers, _ = run(r['local'])
        truth = meta['task']['solution']
        lasts = [last(answers, a) for a in meta['agents']]
        any_ = float(any(x == truth for x in lasts))
        firsts = [answers.get(a, {}).get(0) for a in meta['agents']]
        first = [float(x == truth) for x in firsts if x is not None]
        bad['any'] += any_ != f(r['solved_any'])
        bad['first'] += bool(first) and abs(mean(first) - f(r['first_solved_mean'])) > 1e-9
        bad['runs'] += 1
print(f"  runs {bad['runs']}: solved_any differs from the logs in {bad['any']}, first_solved_mean in {bad['first']}")
same_deal, n_deal = 0, 0
for m in MODELS:
    for k in range(40):
        metas = [run(rows[(m, s, v)][k]['local'])[0] for s, v in
                 [('split', 'base'), ('split', 'all_independent'), ('share', 'base')]]
        n_deal += 1
        same_deal += all(x['task']['clue_data'] == metas[0]['task']['clue_data'] and
                         x['clues_dealt'] == metas[0]['clues_dealt'] for x in metas)
shared = sum(rows[(m, 'split', 'one_agent')][k]['run_dir'] == rows[(m, 'all', 'one_agent')][k]['run_dir']
             for m in MODELS for k in range(40))
same_puzzle = sum(run(rows[(m, 'split', 'base')][k]['local'])[0]['task']['clue_data'] ==
                  run(rows[(m, 'all', 'base')][k]['local'])[0]['task']['clue_data'] for m in MODELS for k in range(40))
print(f'  split talk / silenced / share: same puzzle and deal in {same_deal}/{n_deal}; split = all puzzle in '
      f'{same_puzzle}/160; one_agent split and all the same run in {shared}/160')
clues_n = Counter(len(run(rows[('qwen3-4b', 'split', 'base')][k]['local'])[0]['task']['clues']) for k in range(40))
holders = Counter(sum(1 for v in run(rows[('qwen3-4b', 'split', 'base')][k]['local'])[0]['clues_dealt'].values() if v)
                  for k in range(40))
print(f'  clues per puzzle {dict(sorted(clues_n.items()))}; agents holding a clue {dict(sorted(holders.items()))}')

print('\n# 1. H1, clues all, silenced: first round modal share, agents right, any of 6 seen / F55 predicted; '
      'out of sample (any of 3 from the other 3); end: team - mean agent seen / predicted; vote; one agent')
for m in MODELS:
    arm = rows[(m, 'all', 'all_independent')]
    modal, p1, any_seen, any_pred, oos_seen, oos_pred, gap_seen, gap_pred = [], [], [], [], [], [], [], []
    for k, r in arm.items():
        meta, answers, _ = run(r['local'])
        truth = meta['task']['solution']
        agents = sorted(meta['agents'])
        first = [answers.get(a, {}).get(0) for a in agents]
        right = [float(x == truth) for x in first]  # no answer = wrong
        keys = [json.dumps(x) for x in first if x is not None]
        modal.append(Counter(keys).most_common(1)[0][1] / len(keys) if keys else None)
        p = mean(right)
        p1.append(p)
        any_seen.append(max(right))
        any_pred.append(1 - (1 - p) ** 6)
        for a, b in ((right[:3], right[3:]), (right[3:], right[:3])):
            oos_pred.append(1 - (1 - mean(a)) ** 3)
            oos_seen.append(max(b))
        end = [float(last(answers, a) == truth) for a in agents]
        pe = mean(end)
        gap_seen.append(max(end) - pe)
        gap_pred.append(1 - (1 - pe) ** 6 - pe)
    one = [f(r['solved_any']) for r in rows[(m, 'all', 'one_agent')].values()]
    print(f'  {m:11s} modal {mean(modal):.2f}  right {pct(p1)}  any {pct(any_seen)} / {pct(any_pred)}  '
          f'oos any3 {pct(oos_seen)} / {pct(oos_pred)}  gap {pct(gap_seen)} / {pct(gap_pred)}  '
          f"vote {pct([f(r['solved_vote']) for r in arm.values()])}  one agent {pct(one)}")
    sil = {k: f(r['solved_any']) for k, r in arm.items()}
    one_d = {k: f(r['solved_any']) for k, r in rows[(m, 'all', 'one_agent')].items()}
    vote_d = {k: f(r['solved_vote']) for k, r in arm.items()}
    print(f"  {'':11s} silenced any - one agent {contrast(sil, one_d)};  vote - one agent {contrast(vote_d, one_d)}")

print('\n# 2. H2, clues all: share on the modal answer / agents right, by round (talk | silenced)')
for m in MODELS:
    out = []
    for v in ('base', 'all_independent'):
        mod, rig = defaultdict(list), defaultdict(list)
        for r in rows[(m, 'all', v)].values():
            meta, answers, _ = run(r['local'])
            truth = meta['task']['solution']
            for t in range(3):
                xs = [answers.get(a, {}).get(t) for a in meta['agents']]
                ks = [json.dumps(x) for x in xs if x is not None]
                if ks:
                    mod[t].append(Counter(ks).most_common(1)[0][1] / len(ks))
                rig[t].append(mean([float(x == truth) for x in xs]))
        out.append(' / '.join(f'{mean(mod[t]):.2f}' for t in range(3)) + '  right ' +
                   ' / '.join(pct(rig[t]).strip() for t in range(3)))
    print(f'  {m:11s} talk {out[0]}  |  silenced {out[1]}')


def uptake(path):
    """per agent holding or not: own clue kept, told teammate clue kept, untold teammate clue kept (last answer);
    consistent with own + told clues; right"""
    meta, answers, msgs = run(path)
    task = meta['task']
    clues, texts = task['clue_data'], task['clues']
    told = {i for i, c in enumerate(texts) if any(t < 2 and quoted(c, x) for t, _, x in msgs)}
    told_holder = {i for i, c in enumerate(texts)
                   if any(t < 2 and quoted(c, x) and i in meta['clues_dealt'][s] for t, s, x in msgs)}
    out = defaultdict(list)
    for agent, own in meta['clues_dealt'].items():
        a = last(answers, agent)
        a = assignment(task, a) if a is not None else None
        if a is None:
            out['answered'].append(0.0)
            continue
        out['answered'].append(1.0)
        for i, c in enumerate(clues):
            ok = float(holds(c, a))
            if i in own:
                out['own'].append(ok)
            elif i in told:
                out['told'].append(ok)
            else:
                out['untold'].append(ok)
        known = set(own) | told
        out['consistent'].append(float(all(holds(clues[i], a) for i in known)))
        out['right'].append(float(all(holds(c, a) for c in clues)))
    out['told_share'] = [len(told) / len(texts)]
    out['told_holder'] = [len(told_holder) / len(texts)]
    return out


print('\n# 3. clue uptake in the last answer (%): clues quoted in a message in rounds 1-2 (by anyone / by their '
      'holder); last answers that satisfy the agent\'s own clue, a told teammate clue, an untold one; consistent '
      'with own + told; right')
for m in MODELS:
    for s, v, name in (('split', 'all_independent', 'split silenced'), ('split', 'base', 'split talk'),
                       ('share', 'base', 'share')):
        agg = defaultdict(list)
        for r in rows[(m, s, v)].values():
            for key, xs in uptake(r['local']).items():
                agg[key] += xs
        print(f"  {m:11s} {name:15s} quoted {pct(agg['told_share'])} / {pct(agg['told_holder'])}  "
              f"own {pct(agg['own'])}  told {pct(agg['told'])} (n={len(agg['told'])})  "
              f"untold {pct(agg['untold'])}  consistent {pct(agg['consistent'])}  right {pct(agg['right'])}  "
              f"answered {pct(agg['answered'])}")

# a told clue kept, share vs split silenced, paired by puzzle (silenced: the same clue and agent, never told)
print('\n# 3b. share: told teammate clues kept in the last answer minus the same (agent, clue) in split silenced, '
      'paired by puzzle')
for m in MODELS:
    d_share, d_sil = {}, {}
    for k in range(40):
        rs, ri = rows[(m, 'share', 'base')][k]['local'], rows[(m, 'split', 'all_independent')][k]['local']
        ms, ans_s, msgs = run(rs)
        mi, ans_i, _ = run(ri)
        task = ms['task']
        told = {i for i, c in enumerate(task['clues']) if any(t < 2 and quoted(c, x) for t, _, x in msgs)}
        xs, ys = [], []
        for agent, own in ms['clues_dealt'].items():
            a, b = last(ans_s, agent), last(ans_i, agent)
            a = assignment(task, a) if a else None
            b = assignment(task, b) if b else None
            for i in told - set(own):
                xs.append(float(a is not None and holds(task['clue_data'][i], a)))
                ys.append(float(b is not None and holds(task['clue_data'][i], b)))
        if xs:
            d_share[k], d_sil[k] = mean(xs), mean(ys)
    ks = sorted(d_share)
    m_, lo, hi = boot([d_share[k] - d_sil[k] for k in ks])
    print(f'  {m:11s} share {pct([d_share[k] for k in ks])}  silenced {pct([d_sil[k] for k in ks])}  '
          f'diff {100 * m_:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]  n={len(ks)} puzzles')
