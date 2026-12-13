# F86: does the repel line (steer_repel) tell agents anything new, or repeat their own tried pairs?
#   python3 docs/analysis/k27.py run_steer_repel/steer_repel
import json, glob, sys
from collections import defaultdict
root = sys.argv[1]
for model in ['qwen3-4b', 'qwen3-8b']:
  for arm in ['repel_text', 'repel']:
    tot = only_own = has_new = 0
    rep_only_own = rep_new = n_only_own = n_new = 0
    for run in glob.glob(f'{root}/{model}__isolated__*__{arm}/base/seed0_rep*'):
        tried = defaultdict(set)   # agent -> pairs it played before
        steps = {}
        calls = {}
        for line in open(run + '/events.jsonl'):
            e = json.loads(line); d = e['data']
            if e['kind'] == 'llm_call' and d['attempt'] == 0:
                calls[(d['agent'], e['t'])] = d.get('steering')
            if e['kind'] == 'env_step':
                steps[(d['agent'], e['t'])] = tuple(sorted(d['combo']))
        for (a, t), s in sorted(calls.items(), key=lambda x: x[0][1]):
            own = {steps[(a, u)] for u in range(t) if (a, u) in steps}
            if s and s.get('toward') and t >= 1:
                pairs = set()
                for l in s['toward']:
                    import re
                    m = re.findall(r"'([^']*)'", l); pairs.add(tuple(sorted(m)))
                tot += 1
                act = steps.get((a, t))
                if pairs <= own:
                    only_own += 1; n_only_own += 1; rep_only_own += act in own
                else:
                    has_new += 1; n_new += 1; rep_new += act in own
    if tot:
        print(f'{model} {arm}: steered turns {tot}; line lists only pairs the agent itself already played: {only_own/tot:.0%}; '
              f'replays own pair after an own-only line {rep_only_own/max(n_only_own,1):.0%}, after a line with new pairs {rep_new/max(n_new,1):.0%}')
  # silenced baseline own repeat rate
  tot = rep = 0
  for run in glob.glob(f'{root}/{model}__isolated__*__repel/all_independent/seed0_rep*'):
      steps = {}
      for line in open(run + '/events.jsonl'):
          e = json.loads(line); d = e['data']
          if e['kind'] == 'env_step': steps[(d['agent'], e['t'])] = tuple(sorted(d['combo']))
      for (a, t), p in steps.items():
          if t >= 1:
              tot += 1; rep += p in {steps[(a, u)] for u in range(t) if (a, u) in steps}
  print(f'{model} silenced: replays own pair {rep/tot:.0%} of round>=1 actions')
