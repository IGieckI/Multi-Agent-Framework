# Counterfactual scores of logged turns (scripts/counterfactual.py, run_counterfactual/, jobs 76545-76551): F67
# 0. validation: orig log P(played pair) - rescore.py's combo_logprob for the same call (F56), and the line ending the
#    model writes after the closing quote (the scored answer ended at the quote: right for "'  \n", not for "'\n")
# 1. renamed / renamed_share split: does a message naming a path recipe raise the receiver's P of playing it?
#    orig - drop:<that message>, per model; P orig vs drop, and how often the receiver played it
# 2. main fully connected: orig vs swap_msgs (another target's messages) vs no_msgs, for the pair played, pairs named
#    in messages, teammates' previous pairs (content or presence of messages); no_results for the results channel
# Differences are in probability points (P sums both orders), averaged over turns, 95% bootstrap by run (replicate). The bf16 models (gemma3-4b,
# gemma3-12b, qwen3-8b) carry zero-mean rounding noise up to ~1-2 nats per turn: averages only.
import sys, json, glob, math, re, statistics as st
from collections import defaultdict, Counter
sys.path.insert(0, sys.argv[1])
from lib import boot, mean

CF = 'run_counterfactual'
PAIR = re.compile(r"'([^']+)' and '([^']+)'")
RESULTS = {}


def runs(grid, cell_part, model):
    for f in sorted(glob.glob(f'{CF}/{grid}/{model}__{cell_part}/base/seed0_rep*.jsonl')):
        rep = int(f.rsplit('rep', 1)[1][:-6])
        yield rep, f, [json.loads(l) for l in open(f)]


def ci(xs, cl):
    if not xs:
        return None
    m, lo, hi = boot(xs, cluster=cl, n=2000)
    return {'d': round(m, 2), 'lo': round(lo, 2), 'hi': round(hi, 2), 'n': len(xs)}


def s(c):
    return '(none)' if c is None else f"{c['d']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] n={c['n']}"


# ---------------------------------------------------------------- 0. validation
print('# 0. orig P(played) - rescore combo_logprob (median, IQR), and the line ending after the closing quote')
def rescored(grid, cell, rep):
    for g in [grid, 'followup', 'main']:
        f = f'run_confidence/{g}/{cell}/base/seed0_rep{rep}.jsonl'
        if glob.glob(f):
            return {(x['agent'], x['t']): x for x in map(json.loads, open(f))
                    if x['attempt'] == 0 and x.get('combo_logprob') is not None and x.get('action')}
val = defaultdict(list)
for f in glob.glob(f'{CF}/*/*/base/*.jsonl'):
    _, grid, cell, _, name = f.split('/'); rep = name[len('seed0_rep'):-6]
    R = rescored(grid, cell, rep)
    if not R:
        continue
    for x in map(json.loads, open(f)):
        r = R.get((x['agent'], x['t']))
        if x['error'] or not x['action'] or r is None or sorted(r['action']) != sorted(x['action']):
            continue
        i = [j for j, tg in enumerate(x['tags']) if 'played' in tg]
        if i:
            val[cell.split('__')[0]].append(x['logp']['orig'][i[0]] - r['combo_logprob'])
ENDINGS = {}
for m, root in [('qwen3-4b', 'run_followup/followup'), ('qwen3-8b', 'run_main/main'), ('llama3.2-3b', 'run_followup/followup'),
                ('gemma3-4b', 'run_main/main'), ('gemma3-12b', 'run_renamed/renamed'), ('qwen3-8b-renamed', 'run_renamed/renamed'),
                ('qwen3-4b-renamed', 'run_renamed/renamed')]:
    c = Counter()
    for f in sorted(glob.glob(f"{root}/{m.split('-renamed')[0]}__fully_connected__*/base/seed0_rep*/events.jsonl")):
        for e in map(json.loads, open(f)):
            if e['kind'] == 'llm_call' and isinstance(e['data'].get('completion'), dict):
                mm = re.search(r"Combination: '[^']+' and '[^']+'( *)\n", e['data']['completion']['text'])
                if mm:
                    c['spaces' if mm.group(1) else 'newline'] += 1
    ENDINGS[m] = round(c['spaces'] / max(1, sum(c.values())), 2)
for m, v in sorted(val.items()):
    v = sorted(v); q = lambda p: v[int(p * (len(v) - 1))]
    print(f"  {m:12s} n={len(v):4d} median {st.median(v):+.2f} IQR [{q(.25):+.2f}, {q(.75):+.2f}]")
print('  share of answers ending "\'  \\n" (quote, spaces, newline) rather than "\'\\n":', ENDINGS)
RESULTS['validation'] = {m: {'median': round(st.median(v), 2), 'q1': round(sorted(v)[len(v) // 4], 2),
                             'q3': round(sorted(v)[3 * len(v) // 4], 2), 'n': len(v)} for m, v in val.items()}
RESULTS['endings'] = ENDINGS


# ---------------------------------------------------------------- 1. told path recipes (renamed, renamed_share)
def msg_texts(grid, cell, rep):
    root = {'renamed': 'run_renamed/renamed', 'renamed_share': 'run_renamed_share/renamed_share'}[grid]
    out = {}
    for e in map(json.loads, open(f'{root}/{cell}/base/seed0_rep{rep}/events.jsonl')):
        if e['kind'] == 'msg_published' and e['data']['message']['type'] == 'message':
            out[e['data']['message']['id']] = e['data']['message']['payload']['text']
    return out


def run_meta(grid, cell, rep):
    root = {'renamed': 'run_renamed/renamed', 'renamed_share': 'run_renamed_share/renamed_share'}[grid]
    return json.load(open(f'{root}/{cell}/base/seed0_rep{rep}/meta.json'))


def pp(xs, cl):
    """mean difference of probabilities in points, 95% bootstrap by run"""
    if not xs:
        return None
    m, lo, hi = boot([100 * x for x in xs], cluster=cl, n=2000)
    return {'d': round(m, 1), 'lo': round(lo, 1), 'hi': round(hi, 1), 'n': len(xs)}


def sp(c):
    return '(none)' if c is None else f"{c['d']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}] n={c['n']}"


same = lambda a, b: sorted(a) == sorted(b)
print('\n# 1. a message naming a path recipe to the agent that can use it: the target recipe to an agent holding the')
print('#    intermediate, the intermediate recipe to the target recipe\'s holder. P (%) orig / drop that message / no')
print('#    messages; orig - drop and orig - none in points; played (%)')
told = {}
for grid in ['renamed', 'renamed_share']:
    for m in ['qwen3-4b', 'qwen3-8b', 'gemma3-4b', 'gemma3-12b']:
        cell = f'{m}__fully_connected__hintssplit__decoysTrue'
        for kind in ['path_target', 'path_inter']:
            dd, dn, cl, po, pd, pn, played = [], [], [], [], [], [], []
            for rep, f, lines in runs(grid, 'fully_connected__hintssplit__decoysTrue', m):
                texts, meta = msg_texts(grid, cell, rep), run_meta(grid, cell, rep)
                path = meta['task']['path']
                tgt_holders = {ag for ag, ns in meta['notes'].items() if any(same(n[:2], path[1][:2]) for n in ns)}
                for x in lines:
                    if kind == 'path_inter' and x['agent'] not in tgt_holders:
                        continue
                    for j, (p, tg) in enumerate(zip(x['pairs'], x['tags'])):
                        if kind not in tg or 'told' not in tg:
                            continue
                        refs = [mm['ref'] for mm in x['messages'] if mm['kind'] == 'message' and f"drop:{mm['ref']}" in x['logp']
                                and any(same(q, p) for q in PAIR.findall(texts.get(mm['ref'], '')))]
                        if not refs:
                            continue
                        o, dr, no = (math.exp(x['logp'][k][j]) for k in ('orig', f'drop:{refs[0]}', 'no_msgs'))
                        dd.append(o - dr); dn.append(o - no); cl.append(rep); po.append(o); pd.append(dr); pn.append(no)
                        played.append('played' in tg)
            e = {'drop': pp(dd, cl), 'none': pp(dn, cl), 'p_orig': round(100 * mean(po), 1) if po else None,
                 'p_drop': round(100 * mean(pd), 1) if pd else None, 'p_none': round(100 * mean(pn), 1) if pn else None,
                 'played': round(100 * mean(played), 1) if played else None}
            told[(grid, m, kind)] = e
            print(f"  {grid:13s} {m:11s} {kind:11s} P {e['p_orig']} / {e['p_drop']} / {e['p_none']}; orig - drop {sp(e['drop'])};"
                  f" orig - none {sp(e['none'])}; played {e['played']}")
RESULTS['told'] = {f'{g}|{m}|{k}': v for (g, m, k), v in told.items()}

# ---------------------------------------------------------------- 2. main: content or presence; results channel
print('\n# 2. main fully connected: P(edit) - P(orig) in points for swap_msgs / no_msgs / no_results, by candidate tag')
main = {}
for m in ['qwen3-4b', 'gemma3-4b', 'qwen3-8b', 'llama3.2-3b']:
    for tag in ['played', 'told', 'mate_prev', 'path_target', 'path_inter']:
        acc = defaultdict(list); cl = defaultdict(list)
        for depth in ['depth1__distractors3', 'depth2__distractors0']:
            for rep, f, lines in runs('main', f'fully_connected__{depth}', m):
                for x in lines:
                    for j, tg in enumerate(x['tags']):
                        if tag not in tg:
                            continue
                        o = x['logp']['orig'][j]
                        for k in ['swap_msgs', 'no_msgs', 'no_results']:
                            if k in x['logp']:
                                acc[k].append(math.exp(x['logp'][k][j]) - math.exp(o)); cl[k].append((depth, rep))
                        if 'swap_msgs' in x['logp']:
                            acc['p_orig'].append(math.exp(o)); acc['p_swap'].append(math.exp(x['logp']['swap_msgs'][j]))
                            acc['p_none'].append(math.exp(x['logp']['no_msgs'][j]))
        e = {k: pp(acc[k], cl[k]) for k in ['swap_msgs', 'no_msgs', 'no_results']}
        e |= {k: round(100 * mean(acc[k]), 1) if acc[k] else None for k in ['p_orig', 'p_swap', 'p_none']}
        main[(m, tag)] = e
        print(f"  {m:11s} {tag:11s} swap {sp(e['swap_msgs'])} | none {sp(e['no_msgs'])} | no results {sp(e['no_results'])}"
              f" | P orig {e['p_orig']}% swap {e['p_swap']}% none {e['p_none']}%")
RESULTS['main'] = {f'{m}|{t}': v for (m, t), v in main.items()}

# the same on renamed split (talk): what removing the messages or the results does to the path recipes
print('\n# 3. renamed / renamed_share split, every scored turn: P(edit) - P(orig) in points')
rn = {}
for grid in ['renamed', 'renamed_share']:
    for m in ['qwen3-4b', 'qwen3-8b', 'gemma3-4b', 'gemma3-12b']:
        for tag in ['path_inter', 'path_target', 'played']:
            acc = defaultdict(list); cl = defaultdict(list)
            for rep, f, lines in runs(grid, 'fully_connected__hintssplit__decoysTrue', m):
                for x in lines:
                    for j, tg in enumerate(x['tags']):
                        if tag in tg:
                            for k in ['no_msgs', 'no_results', 'swap_msgs']:
                                if k in x['logp']:
                                    acc[k].append(math.exp(x['logp'][k][j]) - math.exp(x['logp']['orig'][j])); cl[k].append(rep)
                            acc['orig'].append(math.exp(x['logp']['orig'][j]))
            e = {k: pp(acc[k], cl[k]) for k in ['no_msgs', 'no_results', 'swap_msgs']}
            e['p_orig'] = round(100 * mean(acc['orig']), 1) if acc['orig'] else None
            rn[(grid, m, tag)] = e
            print(f"  {grid:13s} {m:11s} {tag:11s} P orig {e['p_orig']}% | none {sp(e['no_msgs'])} | no results {sp(e['no_results'])} | swap {sp(e['swap_msgs'])}")
RESULTS['renamed_edits'] = {f'{g}|{m}|{t}': v for (g, m, t), v in rn.items()}
