# puzzle_pool and puzzle_pool_share (run 2026-12-07 -> 12-09): does WordCraft's pooling result hold on logic puzzles?
# (H2-H4 of docs/HYPOTHESES_2026-12-01.md). 4 people x 2 categories, 6 agents fully connected, 3 rounds, 40 puzzles a
# model; the same puzzles (and deals) in every arm, so everything pairs by replicate.
# Arms: clues all / split x talk (base), silenced (all_independent), one agent holding every clue (one_agent); share =
# split talk with the instruction to tell one's clues (puzzle_pool_share).
#   python3 docs/analysis/k21.py docs/analysis [run_puzzle_pool] [run_puzzle_pool_share]
# 0. check: runs per arm, no-op turns, tokens
# 1. rates per arm: any agent right at the end (oracle), the team's vote, the share of agents right, first round
#    right; for split, an ideal silenced team that picks uniformly among the solutions its own clues leave
# 2. paired contrasts (by puzzle): talk - silenced (all, split), talk - one agent, share - talk, split - all
# 3. dynamics in the talk arms: wrong -> right and right -> wrong changes, copies, agreement at the end
# 4. pooling from the logs (split, share): share of clues their holder states in a message, of puzzles whose every
#    clue was stated, and success by whether every clue was stated
# Note: in runs.csv the `clues` column is the metric (how many clues the puzzle has), which overwrites the task's
# clues setting: the setting is read from the cell name.
import sys, os, json, glob, re
from collections import defaultdict
sys.path.insert(0, sys.argv[1])
from lib import load, f, mean, boot, sign_test

POOL = (sys.argv[2] if len(sys.argv) > 2 else 'run_puzzle_pool') + '/puzzle_pool'
SHARE = (sys.argv[3] if len(sys.argv) > 3 else 'run_puzzle_pool_share') + '/puzzle_pool_share'
MODELS = ['qwen3-4b', 'qwen3-8b', 'gemma3-4b', 'gemma3-12b']
ARMS = [('all', 'base'), ('all', 'all_independent'), ('all', 'one_agent'),
        ('split', 'base'), ('split', 'all_independent'), ('split', 'one_agent'), ('share', 'base')]
NAME = {('all', 'base'): 'all talk', ('all', 'all_independent'): 'all silenced', ('all', 'one_agent'): 'all one agent',
        ('split', 'base'): 'split talk', ('split', 'all_independent'): 'split silenced',
        ('split', 'one_agent'): 'split one agent', ('share', 'base'): 'split talk + share'}


def local(run_dir, grid_folder):
    """the cluster's run_dir -> the downloaded copy"""
    return grid_folder + '/' + run_dir.split('/runs/', 1)[1].split('/', 1)[1]


# rows[(model, setting, version)][replicate] = runs.csv row (with the local folder)
rows = defaultdict(dict)
for folder in (POOL, SHARE):
    path = folder + '/runs.csv'
    if not os.path.exists(path):
        print(f'missing {path}: run sweep.py evaluate on giano and download it')
        continue
    for r in load(path):
        setting = 'share' if folder == SHARE else re.search(r'__clues(all|split)', r['cell']).group(1)
        r['local'] = local(r['run_dir'], folder)
        rows[(r['model'], setting, r['version'])][int(r['replicate'])] = r


def metric(arm, m):
    return {k: f(r[m]) for k, r in arm.items() if f(r[m]) is not None}


def ideal(arm):
    """an ideal silenced team: each agent answers uniformly among the solutions its own clues leave (any / mean)"""
    out_any, out_mean = {}, {}
    for k, r in arm.items():
        left = list(json.load(open(r['local'] + '/meta.json'))['solutions_left'].values())
        miss = 1.0
        for n in left:
            miss *= 1 - 1 / n
        out_any[k], out_mean[k] = 1 - miss, mean([1 / n for n in left])
    return out_any, out_mean


def pair(a, b):
    ks = sorted(set(a) & set(b))
    if not ks:
        return None
    x, y = [a[k] for k in ks], [b[k] for k in ks]
    m, lo, hi = boot([u - v for u, v in zip(x, y)])
    w, l, p = sign_test(x, y)
    return f'{100 * m:+6.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]  {w}/{l} p={p:.3g}  n={len(ks)}'


def pct(d):
    return f'{100 * mean(list(d.values())):5.1f}' if d else '    -'


print('# 0. check: runs per arm (of 40), mean no-op turns per run, completion tokens per call')
for m in MODELS:
    cells = []
    for arm in ARMS:
        a = rows.get((m, *arm), {})
        if a:
            noop = mean([f(r['no_op_turns']) for r in a.values()])
            tok = mean([f(r['completion_tokens']) / f(r['calls']) for r in a.values() if f(r['calls'])])
            cells.append(f"{NAME[arm]} {len(a)} ({noop:.1f}, {tok:.0f})")
        else:
            cells.append(f"{NAME[arm]} 0")
    print(f'{m:11s} ' + '; '.join(cells))

print('\n# 1. rates (%): any agent right at the end / the vote / agents right at the end / agents right in round 1')
for m in MODELS:
    print(m)
    for arm in ARMS:
        a = rows.get((m, *arm))
        if not a:
            continue
        print(f"  {NAME[arm]:20s} any {pct(metric(a, 'solved_any'))}  vote {pct(metric(a, 'solved_vote'))}  "
              f"agents {pct(metric(a, 'solved_mean'))}  round 1 {pct(metric(a, 'first_solved_mean'))}")
    if rows.get((m, 'split', 'all_independent')):
        i_any, i_mean = ideal(rows[(m, 'split', 'all_independent')])
        print(f"  {'ideal split silenced':20s} any {pct(i_any)}             agents {pct(i_mean)}  "
              f"(uniform among the solutions each agent's clues leave; chance 1/576 = 0.2)")

print('\n# 2. paired contrasts by puzzle, points [95% bootstrap]  sign test: puzzles a won / b won')
CONTRASTS = [(('all', 'base'), ('all', 'all_independent')), (('split', 'base'), ('split', 'all_independent')),
             (('split', 'base'), ('split', 'one_agent')), (('share', 'base'), ('split', 'base')),
             (('share', 'base'), ('split', 'all_independent')), (('share', 'base'), ('split', 'one_agent')),
             (('split', 'base'), ('all', 'base')), (('split', 'all_independent'), ('all', 'all_independent'))]
for m in MODELS:
    print(m)
    for a, b in CONTRASTS:
        A, B = rows.get((m, *a)), rows.get((m, *b))
        if not A or not B:
            continue
        for met, label in (('solved_any', 'any'), ('solved_vote', 'vote')):
            c = pair(metric(A, met), metric(B, met))
            if c:
                print(f'  {NAME[a] + " - " + NAME[b]:42s} {label:4s} {c}')
    if rows.get((m, 'split', 'all_independent')):
        S = rows[(m, 'split', 'all_independent')]
        i_any, _ = ideal(S)
        print(f"  {'split silenced - ideal split silenced':42s} any  {pair(metric(S, 'solved_any'), i_any)}")

print('\n# 3. talk arms: per run, wrong->right and right->wrong changes, share of changes copied from a teammate, '
      'agreement at the end (modal share)')
for m in MODELS:
    for arm in [('all', 'base'), ('split', 'base'), ('share', 'base'), ('split', 'all_independent')]:
        a = rows.get((m, *arm))
        if not a:
            continue
        print(f"  {m:11s} {NAME[arm]:20s} w->r {mean(list(metric(a, 'wrong_to_right').values())):.2f}  "
              f"r->w {mean(list(metric(a, 'right_to_wrong').values())):.2f}  "
              f"copied {pct(metric(a, 'copy_rate'))}%  agreement {pct(metric(a, 'last_modal_share'))}%")


def vocab(task):
    """people and values of the puzzle (the words a clue's sentence is built on)"""
    words = set(task['people'])
    for _, values in task['solution']:
        words.update(values)
    return words


def has(text, word):
    return re.search(r'\b' + re.escape(word.lower()) + r'\b', text) is not None


def stated(run):
    """clue index -> stated in a message by an agent that holds it (all its names and values in one message)"""
    meta = json.load(open(run + '/meta.json'))
    task, dealt = meta['task'], meta['clues_dealt']
    words = vocab(task)
    keys = [[w for w in words if has(c.lower(), w)] for c in task['clues']]
    said = {i: False for i in range(len(task['clues']))}
    texts = 0
    for line in open(run + '/events.jsonl'):
        e = json.loads(line)
        if e['kind'] != 'msg_published':
            continue
        x = e['data']['message']
        if x['type'] != 'message':
            continue
        texts += 1
        text = str(x['payload'].get('text', '')).lower()
        for i in dealt.get(x['sender'], []):
            if keys[i] and all(has(text, w) for w in keys[i]):
                said[i] = True
    return said, texts


print('\n# 4. pooling from the logs: messages per run, clues stated by their holder, puzzles with every clue stated; '
      'success (any) when every clue was stated / when not')
for m in MODELS:
    for arm in [('split', 'base'), ('share', 'base'), ('all', 'base')]:
        a = rows.get((m, *arm))
        if not a:
            continue
        per, full, msgs, by_full = [], 0, [], {True: [], False: []}
        for k, r in a.items():
            if not os.path.exists(r['local'] + '/events.jsonl'):
                continue
            said, texts = stated(r['local'])
            per.append(mean([float(v) for v in said.values()]))
            everything = all(said.values())
            full += everything
            msgs.append(texts)
            by_full[everything].append(f(r['solved_any']))
        if not per:
            continue
        yes, no = by_full[True], by_full[False]
        print(f"  {m:11s} {NAME[arm]:20s} messages {mean(msgs):5.1f}  clues stated {100 * mean(per):5.1f}%  "
              f"every clue {full}/{len(per)}  solved: every clue {pct(dict(enumerate(yes)))}% (n={len(yes)}), "
              f"not {pct(dict(enumerate(no)))}% (n={len(no)})")
