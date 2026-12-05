# Steering scores of logged turns (scripts/steer_score.py, run_steer/): S0-S3 of docs/STEERING_2026-12-04.md
# attract  S0: a told pair's vector on the prompt without messages, against its controls (another pair's vector,
#          a random direction, the same norm) and the text (orig); subsets: the path's target recipe told to an agent
#          holding the intermediate (F67's moving case), the intermediate's recipe told to the target's holder (S2)
# state    S1: a teammate's state (last prompt token, round before, minus the team's mean) added, or put in place of
#          the receiver's last token; the target recipe's P under the holder's state vs a non-holder's vs another
#          replicate's holder vs random
# repel    S3: P mass on teammates' previous pairs (and on the failed ones, and on the path) under repel / attract /
#          random, against no inbox, the text inbox and a text "avoid these" message
# The strength (layer, alpha) is chosen per model and experiment on even replicates (dev) and reported on odd ones
# (test): the largest content effect against its control whose P of "Combination: '" stays >= 90% of the unsteered
# one. P in points (both orders and line endings summed), mean over turns, 95% bootstrap by run.
# Gemma (2026-12-05, F75): its last prompt token is a massive-activation sink (norm 19k-67k), so alphas 0.125-1 break
# its output and the random control: its contrasts here are invalid. The rescore with alphas 0.002-0.032 is read with
# `python docs/analysis/k18.py docs/analysis run_steer_gemma` (second argument: the folder of scores).
import sys, json, glob, math
from collections import defaultdict
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else 'docs/analysis')
from lib import boot

ROOT = sys.argv[2] if len(sys.argv) > 2 else 'run_steer'
# the grids of the first scoring (2026-12-04); run_steer_gemma also scored renamed_made(_share), read by k20.py
GRIDS = {'main', 'renamed', 'renamed_share'}
FORMAT_KEEP = 0.9


def P(lp):
    return 100 * math.exp(lp)


def load(exp):
    """model -> [(grid, rep, line)]"""
    out = defaultdict(list)
    for f in sorted(glob.glob(f'{ROOT}/{exp}/*/*/*/seed0_rep*.jsonl')):
        grid, cell = f.split('/')[2:4]
        if grid not in GRIDS:
            continue
        rep = int(f.rsplit('rep', 1)[1][:-6])
        for l in open(f):
            out[cell.split('__')[0]].append((grid, rep, json.loads(l)))
    return out


def strengths(x):
    return [(l, a) for l in x['layers'] for a in x['alphas']]


def cname(v, s):
    return f"{v}@L{s[0]}a{s[1]:g}"


def ci(xs, cl):
    if not xs:
        return '      n/a'
    m, lo, hi = boot(xs, cluster=cl, n=2000)
    return f"{m:+6.1f} [{lo:+.1f}, {hi:+.1f}]"


def tagged(x, tag):
    return [i for i, t in enumerate(x['tags']) if tag in t]


def mass(x, cond, tag):
    """P mass on the pairs with this tag under a condition"""
    return sum(P(x['logp'][cond][i]) for i in tagged(x, tag))


def fmt_ok(rows, cond, base):
    """the format's P under cond stays above FORMAT_KEEP x its P under base (means over turns)"""
    a = sum(P(x['format'][cond]) for _, _, x in rows)
    b = sum(P(x['format'][base]) for _, _, x in rows)
    return b == 0 or a >= FORMAT_KEEP * b


def choose(rows, score, base, vec):
    """the strength with the largest mean score on dev rows whose format holds"""
    dev = [r for r in rows if r[1] % 2 == 0]
    if not dev:
        return None
    best = None
    for s in strengths(dev[0][2]):
        if not fmt_ok(dev, cname(vec, s), base):
            continue
        m = sum(score(x, s) for _, _, x in dev) / len(dev)
        if best is None or m > best[0]:
            best = (m, s)
    return best[1] if best else None


def report(title, rows, value, conds, contrasts, base):
    """value(x, cond) for each condition and contrast (a - b) on test rows"""
    test = [r for r in rows if r[1] % 2 == 1]
    print(f"  {title}: {len(test)} test turns of {len(rows)}")
    if not test:
        return
    cl = [(g, rep) for g, rep, _ in test]
    print('    ' + '  '.join(f"{c.split('@')[0]} {sum(value(x, c) for _, _, x in test) / len(test):.1f}"
                            for c in conds))
    for a, b in contrasts:
        print(f"    {a.split('@')[0]:>16} - {b.split('@')[0]:<16} {ci([value(x, a) - value(x, b) for _, _, x in test], cl)}")
    print('    format P: ' + '  '.join(f"{c.split('@')[0]} {sum(P(x['format'][c]) for _, _, x in test) / len(test):.1f}"
                                     for c in conds if c in test[0][2]['format']))


def content_i(x):
    return x['pairs'].index(x['content'])


print('== attract (S0, S2): P of the told pair, vector on no_msgs ==')
for model, rows in sorted(load('attract').items()):
    def spec(x, s):
        i = content_i(x)
        return P(x['logp'][cname('told', s)][i]) - P(x['logp'][cname('swap', s)][i])
    s = choose(rows, spec, 'no_msgs', 'told')
    print(f"{model}: strength {s} (dev)")
    if s is None:
        continue
    t, w, r = cname('told', s), cname('swap', s), cname('random', s)
    val = lambda x, c: P(x['logp'][c][content_i(x)])
    own = lambda x, c: P(x['logp'][c][x['pairs'].index(x['swap'])])
    subsets = {
        'all told pairs': rows,
        'main (no notes)': [q for q in rows if q[0] == 'main'],
        'target recipe -> agent holding the intermediate': [q for q in rows if q[0] != 'main' and q[2]['has_inter']
            and 'path_target' in q[2]['tags'][content_i(q[2])] and 'path_target' not in q[2]['holds']],
        "intermediate's recipe -> target's holder (S2)": [q for q in rows if 'path_inter' in q[2]['tags'][content_i(q[2])]
            and 'path_target' in q[2]['holds']],
    }
    for name, sub in subsets.items():
        report(name, sub, val, ['no_msgs', 'orig', t, w, r],
               [(t, 'no_msgs'), (t, w), (t, r), ('orig', 'no_msgs'), (t, 'orig')], 'no_msgs')
    report('the swap pair under its own vector (sanity)', rows, own, ['no_msgs', w, t], [(w, 'no_msgs')], 'no_msgs')

print('\n== state (S1): P of the target recipe, a teammate state on no_msgs ==')
for model, rows in sorted(load('state').items()):
    rows = [q for q in rows if tagged(q[2], 'path_target')]
    val = lambda x, c: sum(P(x['logp'][c][i]) for i in tagged(x, 'path_target'))
    have = [q for q in rows if q[2].get('mate') and q[2].get('swap_source')]
    s = choose(have, lambda x, s: val(x, cname('holder', s)) - val(x, cname('mate', s)), 'no_msgs', 'holder')
    print(f"{model}: strength {s} (dev); turns with a mate and a swap {len(have)} of {len(rows)}")
    if s is not None:
        h, m, w, r = (cname(v, s) for v in ('holder', 'mate', 'swap', 'random'))
        report('added', have, val, ['no_msgs', 'orig', h, m, w, r],
               [(h, 'no_msgs'), (h, m), (h, w), (h, r), ('orig', 'no_msgs')], 'no_msgs')
    dev = [q for q in have if q[1] % 2 == 0]
    if dev:
        lay = max(dev[0][2]['layers'], key=lambda l: sum(val(x, f'holder_replace@L{l}') - val(x, f'swap_replace@L{l}')
                                                         for _, _, x in dev))
        h, m, w = (f'{v}_replace@L{lay}' for v in ('holder', 'mate', 'swap'))
        print(f"  replace: layer {lay} (dev)")
        report('replaced', have, val, ['no_msgs', h, m, w], [(h, 'no_msgs'), (h, m), (h, w)], 'no_msgs')

print("\n== repel (S3): P mass on teammates' previous pairs, vector on no_inbox ==")
for model, rows in sorted(load('repel').items()):
    s = choose(rows, lambda x, s: mass(x, cname('random', s), 'mate_prev') - mass(x, cname('repel', s), 'mate_prev'),
               'no_inbox', 'repel')
    print(f"{model}: strength {s} (dev)")
    if s is None:
        continue
    rp, at, r = cname('repel', s), cname('attract', s), cname('random', s)
    for tag in ('mate_prev', 'mate_failed', 'path_target', 'path_inter'):
        sub = [q for q in rows if tagged(q[2], tag)]
        conds = ['no_inbox', 'orig', rp, at, r]
        withtext = [q for q in sub if 'avoid_text' in q[2]['logp']]
        report(f'mass on {tag}', sub, lambda x, c: mass(x, c, tag), conds,
               [(rp, 'no_inbox'), (rp, r), (at, 'no_inbox'), ('orig', 'no_inbox')], 'no_inbox')
        report(f'mass on {tag}, turns with text messages', withtext, lambda x, c: mass(x, c, tag),
               ['no_inbox', 'avoid_text', rp], [('avoid_text', 'no_inbox'), (rp, 'avoid_text')], 'no_inbox')

checks = [abs(v) for exp in ('attract', 'state', 'repel') for rows in load(exp).values() for _, _, x in rows
          if x.get('check') for v in x['check']]
print(f"\ncached vs full forward: largest |difference| {max(checks, default=0):.3f} nats over {len(checks)} checks")
