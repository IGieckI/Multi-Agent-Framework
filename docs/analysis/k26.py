# Answer stability under random steering as an uncertainty signal (HANDOFF section 7, "Proposed 2026-12-10").
#   python3 docs/analysis/k26.py docs/analysis
# Per target (first round, 12 silenced agents): reference = the modal first pair without a vector; right = it makes
# the target (depth 1) or the intermediate (depth 2; k19's definition); measures that should be high when the
# reference is right: confidence (mean P of the agents' own first combination, F57), agreement (modal share),
# -entropy of the unsteered answers, stability (share of steered agents on the reference pair), -flips (agents whose
# steered answer differs from their own unsteered one: same sampling seed, a paired draw). AUROC of each for "reference
# right" [95% by target], all alphas (no picking), on all targets and on those where >= 11 of 12 unsteered agents
# agree (where agreement and confidence cannot separate anything). Means of stability for right / wrong references.
# Part 1, existing data: diversity_screen t1.0 (reference), steer_noise_screen(_gemma) (one direction per agent:
# direction and sampling mixed), size12 (confidence: the same seeds as diversity_screen's t1.0 agents, checked here);
# then does instability predict the silenced team's gain over its mean agent (diversity plain, 6 agents, 4 rounds)?
# Part 2, steer_uncertainty(_gemma) once downloaded: 8 team-wide directions x 12 samples per alpha, 120 targets.
# Entropy of the pooled answers = mean entropy within a direction (sampling: aleatoric) + the rest (between
# directions: epistemic, a mutual information). Plug-in entropies (2026-12-13): every agent has the same sampling
# seed under all 8 directions, so a vector that changes nothing gives 8 copies of the same 12 answers and the plug-in
# between part is exactly 0 (and never negative). The first version corrected pooled (n = 96) and within (n = 12)
# entropies by Miller-Madow, which with shared seeds subtracts about (K-1)/24 for K distinct answers: "epistemic"
# then partly re-measured disagreement (review 2026-12-11, section 3); it is still printed, with that bias. Also:
# AUROC differences against agreement (paired bootstrap by target), the effect of each direction (dose), and checks
# (plain replays diversity_screen t1.0, one steering seed per direction index across alphas and models, every
# agent's sampling seed the same in every variant).
import sys, os, glob, json, math, re
from collections import Counter, defaultdict
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else 'docs/analysis')
from lib import mean, boot, sign_test
import random

SCR, SIZE12, DIV = 'run_diversity_screen/diversity_screen', 'run_size12/size12', 'run_diversity/diversity'
NOISE = {'qwen3-4b': ('run_steer_noise_screen/steer_noise_screen', ['noise0.1', 'noise0.2', 'noise0.4', 'noise0.8']),
         'llama3.2-3b': ('run_steer_noise_screen/steer_noise_screen', ['noise0.1', 'noise0.2', 'noise0.4', 'noise0.8']),
         'gemma3-4b': ('run_steer_noise_screen_gemma/steer_noise_screen_gemma',
                       ['noise0.002', 'noise0.004', 'noise0.008', 'noise0.016', 'noise0.032'])}
UNC = {'qwen3-4b': 'run_steer_uncertainty/steer_uncertainty', 'llama3.2-3b': 'run_steer_uncertainty/steer_uncertainty',
       'qwen3-8b': 'run_steer_uncertainty/steer_uncertainty',
       'gemma3-4b': 'run_steer_uncertainty_gemma/steer_uncertainty_gemma'}
UNC = {m: os.environ.get('K26_UNC_' + m.replace('.', '').replace('-', '_'), r) for m, r in UNC.items()}  # tests
SETTINGS = ['depth1__distractors3', 'depth2__distractors0']
AGREE = 11 / 12


def first(run):
    """per agent: (first pair or None, right, P of its own first combination or None); and every pair seen -> right"""
    meta = json.load(open(run + '/meta.json'))
    target, inter = meta['task']['target'], (meta['task'].get('intermediate') or [None])[0]
    out = {a: [None, False, None] for a in meta['agents']}
    seeds = set()
    for line in open(run + '/events.jsonl'):
        e = json.loads(line)
        if e['t'] != 0:
            continue
        d = e['data']
        if e['kind'] == 'env_step':
            out[d['agent']][:2] = tuple(sorted(d['combo'])), target in d['results'] or (inter is not None and inter in d['results'])
        elif e['kind'] == 'llm_call':
            if d.get('action') is not None and (c := (d['completion'].get('meta') or {}).get('confidence')):
                out[d['agent']][2] = math.exp(c['combo_logprob'])
            if d.get('steering'):
                seeds.add(d['steering']['seed'])
    return out, seeds


def cell(root, m, s, v=None, version='all_independent'):
    c = f'{m}__fully_connected12__{s}' + (f'__{v}' if v else '')
    return {(s, int(r.rsplit('rep', 1)[1])): r for r in glob.glob(f'{root}/{c}/{version}/seed0_rep*')}


def entropy(counts):
    """Miller-Madow corrected entropy (nats) of a Counter"""
    n = sum(counts.values())
    return -sum(k / n * math.log(k / n) for k in counts.values() if k) + (len(counts) - 1) / (2 * n)


def auroc(score, label):
    pos = [s for s, l in zip(score, label) if l]
    neg = [s for s, l in zip(score, label) if not l]
    if not pos or not neg:
        return None
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def auroc_ci(score, label, n=1000):
    """AUROC [95% by target]"""
    a = auroc(score, label)
    if a is None:
        return '   n/a              '
    rng, idx, outs = random.Random(0), range(len(score)), []
    for _ in range(n):
        k = rng.choices(idx, k=len(score))
        if (b := auroc([score[i] for i in k], [label[i] for i in k])) is not None:
            outs.append(b)
    outs.sort()
    return f'{a:.2f} [{outs[int(.025 * len(outs))]:.2f}, {outs[int(.975 * len(outs)) - 1]:.2f}]'


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else float('nan')


def reference(runs):
    """per target: the unsteered agents' answers, the reference pair, its rightness, agreement, entropy, confidence"""
    ref = {}
    for k, run in runs.items():
        ans, _ = first(run)
        pairs = Counter(p for p, _, _ in ans.values())
        played = Counter(p for p, _, _ in ans.values() if p is not None)
        if not played:
            continue
        top = played.most_common(1)[0][0]
        ref[k] = {'ans': {a: x[0] for a, x in ans.items()}, 'pair': top,
                  'right': any(r for p, r, _ in ans.values() if p == top),
                  'agree': played[top] / len(ans), 'H': entropy(pairs),
                  'conf': mean([x[2] for x in ans.values()]), 'ok': sum(x[1] for x in ans.values()) / len(ans),
                  'right_pairs': {p for p, r, _ in ans.values() if r}}
    return ref


def show(rows, ks, ref, title):
    """AUROC of every measure for 'reference right', on all targets and on the agreeing ones"""
    lab = [ref[k]['right'] for k in ks]
    sub = [i for i, k in enumerate(ks) if ref[k]['agree'] >= AGREE]
    print(f'  {title}: {len(ks)} targets, reference right {sum(lab)} / wrong {len(lab) - sum(lab)};'
          f' agreeing (>= 11/12) {len(sub)}: right {sum(lab[i] for i in sub)} / wrong {sum(not lab[i] for i in sub)}')
    print(f'    {"measure":26s} {"AUROC all":20s}  {"AUROC agreeing":20s}  depth 1 / 2   mean if right / wrong')
    for name, vals in rows:
        if any(v is None for v in vals):
            print(f'    {name:26s} (missing for {sum(v is None for v in vals)} targets)')
            continue
        r = mean([v for v, l in zip(vals, lab) if l])
        w = mean([v for v, l in zip(vals, lab) if not l])
        dep = [auroc([v for v, k in zip(vals, ks) if k[0] == s], [l for l, k in zip(lab, ks) if k[0] == s]) for s in SETTINGS]
        print(f'    {name:26s} {auroc_ci(vals, lab)}  {auroc_ci([vals[i] for i in sub], [lab[i] for i in sub])}'
              f'  {" / ".join("n/a " if x is None else f"{x:.2f}" for x in dep)}'
              f'  {r if r is not None else float("nan"):+.2f} / {w if w is not None else float("nan"):+.2f}')


def part1():
    print('# Part 1: existing screens (main\'s 40 targets; one direction per agent, so direction and sampling mixed)')
    for m, (root, alphas) in NOISE.items():
        runs = {}
        for s in SETTINGS:
            runs.update(cell(SCR, m, s, 't1.0'))
        ref = reference(runs)
        # confidence from size12: the same seeds, so the same first answers (checked)
        same, tot, conf = 0, 0, {}
        for s in SETTINGS:
            for k, run in cell(SIZE12, m, s).items():
                ans, _ = first(run)
                if k in ref:
                    same += sum(ans[a][0] == ref[k]['ans'].get(a) for a in ans)
                    tot += len(ans)
                    conf[k] = mean([x[2] for x in ans.values()])
        print(f'== {m}: size12 first answers equal to diversity_screen t1.0: {same} / {tot}')
        ks = sorted(ref)
        rows = [('confidence (size12)', [conf.get(k) for k in ks]), ('agreement', [ref[k]['agree'] for k in ks]),
                ('-entropy unsteered', [-ref[k]['H'] for k in ks])]
        stab = {}
        for v in alphas:
            st, fl, ok = {}, {}, {}
            for s in SETTINGS:
                for k, run in cell(root, m, s, v).items():
                    if k not in ref:
                        continue
                    ans, _ = first(run)
                    st[k] = sum(x[0] == ref[k]['pair'] for x in ans.values()) / len(ans)
                    fl[k] = sum(x[0] != ref[k]['ans'][a] for a, x in ans.items()) / len(ans)
                    ok[k] = sum(x[1] for x in ans.values()) / len(ans)
            if not st:
                continue
            stab[v] = st
            rows += [(f'stability {v}', [st.get(k) for k in ks]), (f'-flips {v}', [-fl[k] if k in fl else None for k in ks])]
            print(f'  {v}: steered agents right {mean(list(ok.values())):.2f} (unsteered {mean([ref[k]["ok"] for k in ks]):.2f})')
        show(rows, ks, ref, m)
        team_gain(m, ref, stab)


def team_gain(m, ref, stab):
    """does instability (and disagreement) predict the silenced 6-agent team's gain over its mean agent?"""
    k16 = {}
    exec(open(os.path.join(sys.argv[1] if len(sys.argv) > 1 else 'docs/analysis', 'k16.py')).read().split('\ndef first_round')[0], k16)
    gap = {}
    for s in SETTINGS:
        for run in glob.glob(f'{DIV}/{m}__fully_connected__{s}__plain/all_independent/seed0_rep*'):
            agents, _, solved = k16['moves'](run)
            q = len(solved) / len(agents)
            gap[(s, int(run.rsplit('rep', 1)[1]))] = float(bool(solved)) - q
    ks = sorted(k for k in ref if k in gap)
    if not ks:
        return
    g = [gap[k] for k in ks]
    line = f'  team - mean agent (diversity plain, {len(ks)} targets), Spearman with: disagreement {spearman([1 - ref[k]["agree"] for k in ks], g):+.2f}'
    for v, st in stab.items():
        kk = [k for k in ks if k in st]
        line += f', instability {v} {spearman([1 - st[k] for k in kk], [gap[k] for k in kk]):+.2f}'
    print(line)


DIR_SEEDS = defaultdict(set)


def plugin(counts):
    """plug-in entropy (nats) of a Counter"""
    n = sum(counts.values())
    return -sum(k / n * math.log(k / n) for k in counts.values() if k)


def sampling_seeds(run):
    """agent -> sampling seed of its first-round call"""
    out = {}
    for line in open(run + '/events.jsonl'):
        e = json.loads(line)
        if e['kind'] == 'llm_call' and e['t'] == 0 and e['data']['agent'] not in out:
            out[e['data']['agent']] = e['data']['sampling']['seed']
    return out


def auroc_diff(a, b, label, n=1000):
    """AUROC(a) - AUROC(b) for the same targets [95% paired bootstrap by target]"""
    x, y = auroc(a, label), auroc(b, label)
    if x is None or y is None:
        return '   n/a              '
    rng, idx, outs = random.Random(0), range(len(a)), []
    for _ in range(n):
        k = rng.choices(idx, k=len(a))
        lab = [label[i] for i in k]
        u, v = auroc([a[i] for i in k], lab), auroc([b[i] for i in k], lab)
        if u is not None and v is not None:
            outs.append(u - v)
    outs.sort()
    return f'{x - y:+.2f} [{outs[int(.025 * len(outs))]:+.2f}, {outs[int(.975 * len(outs)) - 1]:+.2f}]'


def part2():
    print('\n# Part 2: steer_uncertainty(_gemma): 8 team-wide directions x 12 samples per alpha')
    for m, root in UNC.items():
        if not os.path.isdir(root):
            print(f'== {m}: {root} not downloaded')
            continue
        variants = sorted({p.split('__')[-1] for p in os.listdir(root) if p.startswith(m + '__')} - {'plain'})
        if not variants:
            print(f'== {m}: no runs in {root}')
            continue
        runs = {}
        for s in SETTINGS:
            runs.update(cell(root, m, s, 'plain'))
        ref = reference(runs)
        ks = sorted(ref)
        # checks: plain replays diversity_screen's t1.0 agents on main's targets; one steering seed per direction
        # index, the same at both alphas and in every model; each agent's sampling seed the same in every variant
        same = tot = 0
        for s in SETTINGS:
            for k, run in cell(SCR, m, s, 't1.0').items():
                if k in ref:
                    ans, _ = first(run)
                    same += sum(ans[a][0] == ref[k]['ans'].get(a) for a in ans)
                    tot += len(ans)
        by_alpha = defaultdict(dict)
        for v in variants:
            a, d = re.fullmatch(r'a([\d.]+)_d(\d+)', v).groups()
            by_alpha[a][int(d)] = v
        plain_seeds = {k: sampling_seeds(run) for k, run in runs.items()}
        print(f'== {m}: {len(ks)} targets; plain = diversity_screen t1.0 on {same} / {tot} agents (main\'s targets)')
        rows = [('confidence', [ref[k]['conf'] for k in ks]), ('agreement', [ref[k]['agree'] for k in ks]),
                ('-entropy unsteered', [-ref[k]['H'] for k in ks])]
        diffs = []
        for a, dirs in sorted(by_alpha.items(), key=lambda x: float(x[0])):
            per = defaultdict(dict)   # target -> direction -> answers
            seeds, seed_bad, seed_n = defaultdict(set), 0, 0
            for d, v in dirs.items():
                for s in SETTINGS:
                    for k, run in cell(root, m, s, v).items():
                        ans, sd = first(run)
                        per[k][d] = ans
                        seeds[d] |= sd
                        ss = sampling_seeds(run)
                        seed_n += len(ss)
                        seed_bad += sum(ss[ag] != plain_seeds.get(k, {}).get(ag) for ag in ss)
            for d, x in seeds.items():
                DIR_SEEDS[d] |= x
            bad = {d: len(x) for d, x in seeds.items() if len(x) != 1}
            st, fl, dfl, al, ep, tot_h, ok, mm, kd = {}, {}, {}, {}, {}, {}, {}, {}, {}
            dose = defaultdict(list)   # direction -> paired flip rate per target
            for k in ks:
                if len(per[k]) != len(dirs):
                    continue
                cs = {d: Counter(x[0] for x in ans.values()) for d, ans in per[k].items()}
                pooled = sum(cs.values(), Counter())
                n = sum(pooled.values())
                st[k] = pooled[ref[k]['pair']] / n
                f_d = {d: sum(x[0] != ref[k]['ans'][ag] for ag, x in ans.items()) / len(ans) for d, ans in per[k].items()}
                for d, x in f_d.items():
                    dose[d].append(x)
                fl[k] = mean(list(f_d.values()))
                dfl[k] = mean([float(c[ref[k]['pair']] < max(c.values())) for c in cs.values()])
                al[k] = mean([plugin(c) for c in cs.values()])
                tot_h[k] = plugin(pooled)
                ep[k] = tot_h[k] - al[k]
                mm[k] = entropy(pooled) - mean([entropy(c) for c in cs.values()])
                kd[k] = len(pooled)
                ok[k] = mean([sum(x[1] for x in ans.values()) / len(ans) for ans in per[k].values()])
            ks_ = sorted(ep)
            neg = sum(mm[k] < 0 for k in ks_)
            zero = sum(ep[k] < 1e-12 for k in ks_)
            doses = sorted((mean(x), d) for d, x in dose.items())
            print(f'  alpha {a}: unsteered right {mean([ref[k]["ok"] for k in ks]):.2f}; {len(dirs)} directions, {len(st)} targets complete;'
                  f' steering seeds per direction {"one each" if not bad else bad}; sampling seed differs from plain for'
                  f' {seed_bad} / {seed_n} agents; steered agents right {mean(list(ok.values())):.2f}')
            print(f'    plug-in entropy total {mean(list(tot_h.values())):.2f} = within {mean(list(al.values())):.2f}'
                  f' + between {mean(list(ep.values())):.2f} nats (between exactly 0 on {zero} targets: all 8'
                  f' directions gave the same answers); Miller-Madow between (first version) {mean(list(mm.values())):+.2f}, negative on {neg},'
                  f' Spearman of its bias (MM - plug-in) with the distinct answers K {spearman([mm[k] - ep[k] for k in ks_], [kd[k] for k in ks_]):+.2f}')
            print(f'    paired flips {mean(list(fl.values())):.2f}; per direction (dose) min {doses[0][0]:.2f} (d{doses[0][1]})'
                  f' / max {doses[-1][0]:.2f} (d{doses[-1][1]}); direction flips {mean(list(dfl.values())):.2f}')
            # paired: steered - plain agents right, by target; flips of agents whose plain answer is right vs wrong,
            # on targets with both (an agent's steered answers under the 8 directions against its own plain one)
            x, y = [ok[k] for k in ks_], [ref[k]['ok'] for k in ks_]
            mm_, lo, hi = boot([u - v for u, v in zip(x, y)])
            w, l, pv = sign_test(x, y)
            fr, fw = [], []
            for k in ks_:
                plain_right = {ag for ag, p in ref[k]['ans'].items() if p is not None and p in ref[k]['right_pairs']}
                if not plain_right or len(plain_right) == len(ref[k]['ans']):
                    continue
                per_ag = {ag: mean([float(ans[ag][0] != ref[k]['ans'][ag]) for ans in per[k].values()]) for ag in ref[k]['ans']}
                fr.append(mean([per_ag[ag] for ag in plain_right]))
                fw.append(mean([per_ag[ag] for ag in per_ag if ag not in plain_right]))
            mf, lof, hif = boot([u - v for u, v in zip(fw, fr)])
            wf, lf, pf = sign_test(fw, fr)
            print(f'    steered - plain agents right {100 * mm_:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] points, targets {w}/{l} p={pv:.3g};'
                  f' flips of plain-wrong - plain-right agents on {len(fr)} mixed targets {mf:+.2f} [{lof:+.2f}, {hif:+.2f}]'
                  f' ({mean(fw):.2f} vs {mean(fr):.2f}), targets {wf}/{lf} p={pf:.3g}')
            rows += [(f'stability a{a}', [st.get(k) for k in ks]), (f'-flips a{a}', [-fl[k] if k in fl else None for k in ks]),
                     (f'-direction flips a{a}', [-dfl[k] if k in dfl else None for k in ks]),
                     (f'-within (aleatoric) a{a}', [-al[k] if k in al else None for k in ks]),
                     (f'-between (epistemic) a{a}', [-ep[k] if k in ep else None for k in ks]),
                     (f'-between MM (biased) a{a}', [-mm[k] if k in mm else None for k in ks])]
            diffs += [(f'stability a{a}', st), (f'-flips a{a}', {k: -x for k, x in fl.items()}),
                      (f'-between (epistemic) a{a}', {k: -x for k, x in ep.items()})]
        show(rows, ks, ref, m)
        # does the perturbation add anything to agreement? AUROC(measure) - AUROC(agreement), by target
        agree = {k: ref[k]['agree'] for k in ks}
        print('    AUROC minus agreement\'s [95% by target], all / agreeing targets:')
        for name, vals in diffs:
            out = []
            for sub in (ks, [k for k in ks if ref[k]['agree'] >= AGREE]):
                kk = [k for k in sub if k in vals]
                out.append(auroc_diff([vals[k] for k in kk], [agree[k] for k in kk], [ref[k]['right'] for k in kk]))
            print(f'      {name:26s} {out[0]}   {out[1]}')
    print(f'  steering seeds by direction index over every alpha and model read: '
          f'{"one each" if all(len(x) == 1 for x in DIR_SEEDS.values()) else dict(DIR_SEEDS)}')


if __name__ == '__main__':
    part1()
    part2()
