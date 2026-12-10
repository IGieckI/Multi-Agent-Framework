# puzzle_recal (max_tokens 1536) against puzzle_calibration (768): the 3-category puzzles measured again (F71).
# Both grids: first round of 6 silenced agents holding every clue, 20 puzzles per size, the same puzzles by replicate.
# Per model and size: agent turns cut by max_tokens (the turn's last call ends with finish_reason length and no answer
# is logged), turns with no answer at all, share of agents right (no answer = wrong), right among those that answered,
# modal share, any of 6 right, the team's vote, tokens and seconds per call; then 1536 - 768 paired by puzzle.
#   python3 docs/analysis/k22.py docs/analysis
import sys, json, glob, statistics as st
from collections import defaultdict
sys.path.insert(0, sys.argv[1])
from lib import boot, mean

GRIDS = {768: 'run_puzzle_calibration/puzzle_calibration', 1536: 'run_puzzle_recal/puzzle_recal'}
MODELS = ['qwen3-4b', 'qwen3-8b', 'gemma3-4b', 'gemma3-12b', 'llama3.2-3b']
SIZES = [(3, 2), (4, 2), (3, 3), (4, 3)]


def run_measures(run):
    meta = json.load(open(run + '/meta.json'))
    truth = meta['task']['solution']
    first_call, last_call, answer, toks, secs = {}, {}, {}, [], []
    for line in open(run + '/events.jsonl'):
        e = json.loads(line)
        d = e['data']
        if e['kind'] == 'llm_call' and e['t'] == 0:
            c = d['completion']
            first_call.setdefault(d['agent'], c.get('finish_reason'))
            last_call[d['agent']] = c.get('finish_reason')
            toks.append(c.get('generated_tokens') or 0)
            secs.append(c.get('elapsed_s') or 0)
        elif e['kind'] == 'env_step' and e['t'] == 0:
            answer[d['agent']] = d['answer']
    agents = sorted(meta['agents'])
    cut = [a not in answer and last_call.get(a) == 'length' for a in agents]
    right = [answer.get(a) == truth for a in agents]
    answered = [answer[a] == truth for a in agents if a in answer]
    keys = [json.dumps(answer[a]) for a in agents if a in answer]
    modal = max(keys.count(k) for k in set(keys)) / len(keys) if keys else None
    top = max((keys.count(k) for k in set(keys)), default=0)
    tied = [k for k in set(keys) if keys.count(k) == top]
    vote = (json.dumps(truth) in tied) / len(tied) if tied else 0.0
    return {'cut1': mean([first_call.get(a) == 'length' for a in agents]), 'cut': mean(cut),
            'noans': 1 - len(answer) / len(agents), 'badformat': mean([a not in answer and not c for a, c in zip(agents, cut)]), 'right': mean(right),
            'right_ans': mean(answered) if answered else None, 'modal': modal, 'any': float(any(right)),
            'vote': vote, 'toks': toks, 'secs': secs}


def cell(cap, m, p, c):
    out = {}
    for run in glob.glob(f'{GRIDS[cap]}/{m}__fully_connected__people{p}__categories{c}__tok{cap}/all_independent/seed0_rep*'):
        out[int(run.rsplit('rep', 1)[1])] = run_measures(run)
    return out


def pct(xs):
    xs = [x for x in xs if x is not None]
    return f'{100 * mean(xs):5.1f}' if xs else '  n/a'


print('# cut1 = first call cut by max_tokens (F71\'s measure); cut = turn left with no answer, its last call cut;')
print('# badformat = no answer after 3 tries, not cut (e.g. two items a person in a 3-category puzzle);')
print('# noans = no answer at all; right = agents right (no answer = wrong);')
print('# right|ans = right among answers; any = some agent of 6 right; vote = the team vote; tokens / s per call: median')
data = {}
for m in MODELS:
    for p, c in SIZES:
        for cap in GRIDS:
            rows = cell(cap, m, p, c)
            if not rows:
                continue
            data[(m, p, c, cap)] = rows
            r = list(rows.values())
            toks = [t for x in r for t in x['toks']]
            secs = [s for x in r for s in x['secs']]
            print(f"{m:11s} {p}x{c} tok{cap:<4d} n={len(r):2d}  cut1 {pct(x['cut1'] for x in r)}  cut {pct(x['cut'] for x in r)}  badformat {pct(x['badformat'] for x in r)}"
                  f"  right {pct(x['right'] for x in r)}  right|ans {pct(x['right_ans'] for x in r)}  modal {pct(x['modal'] for x in r)}"
                  f"  any {pct(x['any'] for x in r)}  vote {pct(x['vote'] for x in r)}  tokens {st.median(toks):5.0f}"
                  f"  s/call {st.median(secs):5.1f} (p90 {sorted(secs)[int(0.9 * len(secs))]:5.1f})")

print('\n== 1536 - 768, paired by puzzle (points, 95% bootstrap by puzzle) ==')
for m in MODELS:
    for p, c in SIZES:
        a, b = data.get((m, p, c, 1536)), data.get((m, p, c, 768))
        if not a or not b:
            continue
        ks = sorted(set(a) & set(b))
        out = []
        for key in ('cut1', 'right', 'any'):
            d = [a[k][key] - b[k][key] for k in ks]
            mm, lo, hi = boot(d, cluster=ks, n=2000)
            out.append(f'{key} {100 * mm:+6.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]')
        print(f'{m:11s} {p}x{c}: ' + '   '.join(out))
