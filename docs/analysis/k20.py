# Text against vector on the path's recipes (scripts/steer_score.py's attract and plan scores).
# Part 1 (F76, run_steer/attract): why a told pair's vector does not move the agent that holds the intermediate toward
#   the target recipe (F72). Per subset of told path recipes: how often the pair is already likely without messages
#   (P > 0.5), and, for the others, the change in log P that the text (orig - no_msgs) and the pair's vector
#   (told - no_msgs) bring, by how unlikely the pair was (log P without messages, in bins).
# Part 2 (plan scores, once downloaded): P of the told path recipe and of the path's other recipe under no messages,
#   the logged messages, a clean message with the recipe (recipe_text), the whole plan (plan_text), and vectors (told,
#   path = the mean of the path's playable recipes, random), per model, subset and strength.
#   python docs/analysis/k20.py docs/analysis [attract folder] [plan folder ...]
#   e.g. python docs/analysis/k20.py docs/analysis run_steer run_steer_plan run_steer_gemma
# Part 3: paired contrasts (plan_text against no messages, the recipe alone, the logged text and the vector).
import sys, json, glob, math, os, statistics as st
from collections import defaultdict
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else 'docs/analysis')

ATTRACT = sys.argv[2] if len(sys.argv) > 2 else 'run_steer'
PLANS = sys.argv[3:]
STRENGTH = {'qwen3-4b': 'L23a0.5', 'qwen3-8b': 'L23a0.5'}   # k18's choice (F72); Gemma: every strength printed
_init = {}


def initial(grid, cell, version, run):
    """the run's starting items (from the downloaded grid), to tell a made item in a pair"""
    key = (grid, cell, version, run)
    if key not in _init:
        meta = f'run_{grid}/{grid}/{cell}/{version}/{run}/meta.json'
        _init[key] = set(json.load(open(meta))['task']['initial']) if os.path.exists(meta) else None
    return _init[key]


def subset(x, i):
    tags = x['tags'][i]
    if 'path_target' in tags and x['has_inter']:
        return 'target recipe -> holds the intermediate (one step)'
    if 'path_inter' in tags and 'path_target' in x['holds']:
        return "intermediate's recipe -> target's holder (two steps)"
    if 'path_inter' in tags or 'path_target' in tags:
        return 'other path recipe'
    return 'not on the path'


def lines(root, exp):
    """(model, grid, cell, version, run, line)"""
    for f in sorted(glob.glob(f'{root}/{exp}/*/*/*/seed0_rep*.jsonl')):
        grid, cell, version, name = f.split('/')[-4:]
        for l in open(f):
            yield cell.split('__')[0], grid, cell, version, name[:-6], json.loads(l)


def part1():
    print(f'== Part 1 (F76): told pairs in {ATTRACT}/attract, log P (nats) ==')
    BINS = [(-1e9, -20), (-20, -10), (-10, -3), (-3, math.log(0.5))]
    by = defaultdict(list)
    for model, grid, cell, version, run, x in lines(ATTRACT, 'attract'):
        if model not in STRENGTH or grid == 'main':
            continue
        s = STRENGTH[model]
        i = x['pairs'].index(x['content'])
        lp = {c: x['logp'][c][i] for c in ('no_msgs', 'orig', f'told@{s}')}
        init = initial(grid, cell, version, run)
        made = init is not None and any(item not in init for item in x['content'])
        by[(model, subset(x, i))].append((lp['no_msgs'], lp['orig'], lp[f'told@{s}'], made))
    for (model, sub), rows in sorted(by.items()):
        likely = [r for r in rows if r[0] > math.log(0.5)]
        rest = [r for r in rows if r[0] <= math.log(0.5)]
        print(f'{model} {sub}: {len(rows)} turns, P > 0.5 without messages {100 * len(likely) / len(rows):.0f}%'
              f', pair with a made item {100 * sum(r[3] for r in rows) / len(rows):.0f}%')
        if rest:
            print(f'   the others ({len(rest)}): median log P no_msgs {st.median(r[0] for r in rest):+.1f}, '
                  f'change by text {st.median(r[1] - r[0] for r in rest):+.1f}, by the vector '
                  f'{st.median(r[2] - r[0] for r in rest):+.1f}; mean P no_msgs / text / vector '
                  f'{100 * st.mean(math.exp(r[0]) for r in rest):.1f} / {100 * st.mean(math.exp(r[1]) for r in rest):.1f}'
                  f' / {100 * st.mean(math.exp(r[2]) for r in rest):.1f}%')
    print('  by how unlikely the pair was (all subsets, P <= 0.5 without messages): median change text / vector')
    for model in STRENGTH:
        rest = [r for (m, _), rows in by.items() if m == model for r in rows if r[0] <= math.log(0.5)]
        for lo, hi in BINS:
            b = [r for r in rest if lo < r[0] <= hi]
            if b:
                print(f'   {model} log P in ({lo:g}, {hi:.2g}]: {len(b):4d} turns, text {st.median(r[1] - r[0] for r in b):+6.1f},'
                      f' vector {st.median(r[2] - r[0] for r in b):+6.1f}; P after text {100 * st.mean(math.exp(r[1]) for r in b):5.1f}%,'
                      f' after vector {100 * st.mean(math.exp(r[2]) for r in b):5.1f}%')


def part2(root):
    rows = defaultdict(list)
    for model, grid, cell, version, run, x in lines(root, 'plan'):
        i = x['pairs'].index(x['content'])
        other = [j for j, t in enumerate(x['tags']) if j != i and t and {'path_target', 'path_inter'} & set(t)]
        rows[(model, grid, subset(x, i))].append((x, i, other[0] if other else None))
    if not rows:
        return
    print(f'\n== Part 2: plan scores in {root}/plan: mean P (%) of the told path recipe [of the other path recipe] ==')
    for (model, grid, sub), xs in sorted(rows.items()):
        conds = [c for c in xs[0][0]['logp'] if '@' not in c]
        vecs = sorted({c for c in xs[0][0]['logp'] if '@' in c}, key=lambda c: (c.split('@')[1], c))
        print(f'{model} {grid}, {sub}: {len(xs)} turns')
        for c in conds + vecs:
            told = st.mean(100 * math.exp(x['logp'][c][i]) for x, i, _ in xs)
            oth = [100 * math.exp(x['logp'][c][j]) for x, _, j in xs if j is not None]
            fmt = st.mean(100 * math.exp(x['format'][c]) for x, _, _ in xs)
            print(f'   {c:22s} {told:5.1f} [{st.mean(oth) if oth else float("nan"):5.1f}]  format {fmt:5.1f}')


def part3(roots):
    """paired contrasts of the plan scores, the four grids pooled, by subset; P points, 95% bootstrap by run"""
    from lib import boot
    best = {'qwen3-4b': 'L23a0.5', 'qwen3-8b': 'L23a0.5', 'gemma3-4b': 'L22a0.032', 'gemma3-12b': 'L24a0.032'}
    rows = defaultdict(list)
    for root in roots:
        for model, grid, cell, version, run, x in lines(root, 'plan'):
            i = x['pairs'].index(x['content'])
            other = [j for j, t in enumerate(x['tags']) if j != i and t and {'path_target', 'path_inter'} & set(t)]
            rows[(model, subset(x, i))].append(((grid, run), x, i, other[0] if other else None))
    if not rows:
        return
    print('\n== Part 3: plan scores, the four renamed grids pooled: a - b in P points of the told recipe '
          '[of the other path recipe], 95% bootstrap by run ==')
    for (model, sub), xs in sorted(rows.items()):
        if sub == 'not on the path' or model not in best:
            continue
        v = f"told@{best[model]}"
        r = f"random@{best[model]}"
        print(f'{model}, {sub}: {len(xs)} turns, {len({k for k, *_ in xs})} runs (vector {best[model]})')
        for a, b in (('plan_text', 'no_msgs'), ('recipe_text', 'no_msgs'), ('plan_text', 'recipe_text'),
                     ('plan_text', 'orig'), (v, r), ('plan_text', v)):
            if a not in xs[0][1]['logp'] or b not in xs[0][1]['logp']:
                continue
            cl = [k for k, *_ in xs]
            d = [100 * (math.exp(x['logp'][a][i]) - math.exp(x['logp'][b][i])) for _, x, i, _ in xs]
            m, lo, hi = boot(d, cluster=cl, n=2000)
            oth = [(k, 100 * (math.exp(x['logp'][a][j]) - math.exp(x['logp'][b][j]))) for k, x, _, j in xs if j is not None]
            o = boot([d for _, d in oth], cluster=[k for k, _ in oth], n=2000) if oth else None
            print(f"   {a.split('@')[0]:>11} - {b.split('@')[0]:<11} {m:+6.1f} [{lo:+.1f}, {hi:+.1f}]"
                  + (f"   [other {o[0]:+6.1f} ({o[1]:+.1f}, {o[2]:+.1f})]" if o else ''))


part1()
for root in PLANS:
    part2(root)
# Part 3 (2026-12-09): paired contrasts on every plan folder given (run_steer_plan: Qwen; run_steer_gemma: Gemma)
part3(PLANS)
