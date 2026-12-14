# Findings

What the results have shown, one entry per finding, newest last. Each entry says what was seen, the evidence (numbers
and where they come from), what it changes, and its status: **open**, **acted on** (with the change), or **superseded**.

Success counts below are "x/24" or percentages of runs. With 24 runs a 95% interval is about ±20 points, with 240
about ±6: differences smaller than that are not findings.

---

## Pilot: `runs/pilot` (2026-10-29 → 2026-10-31)

Grid `configs/experiments/pilot.yaml`: 10 models × 3 protocols (isolated 6 agents, fully_connected 6, star 3) × 4 task
settings (depth 1/2 × distractors 0/3) × 6 replicates × 3 versions (base, all_independent, one_agent) = 2,160 runs,
prompts v1, 4 steps, temperature 1.0, on the DISI L40s. All 2,160 runs ended on their own (0 failed).
Sources: `run_56/shard0of2.jsonl`, `run_56/shard1of2.jsonl` (sweep logs), `run_56/results.csv` (`sweep.py evaluate`),
`run_56/seed0_rep3/` (one run: llama3.2-3b, star, depth 2, distractors 3, base).

### F1. Gemma 3-4B did not load: our backend read a field its config does not have
- `AttributeError: 'Gemma3Config' object has no attribute 'max_position_embeddings'` on every gemma3-4b run of the
  first submission (216 runs). Gemma 3-4B is multimodal: the field is in its nested text config.
- **Acted on**: `framework/agents/backends/hf_local.py` reads `config.get_text_config()`; the resubmission ran all 216.

### F2. The loaded weights' revision is not recorded when the hub is offline
- Every run's `engine.revision` is `null` (transformers sets no `_commit_hash` with `HF_HUB_OFFLINE=1`); only
  `requested_revision` (the pinned commit) is recorded. Offline loading can only serve that snapshot, so results stay
  traceable, but the record is not the check it was meant to be.
- **Closed**: `hf_local.py` reads the commit from the cache snapshot folder when transformers records none
  (`c59c6b9`); every hints run records it (e.g. Qwen3-4B `1cfa9a7…`, the pinned commit).

### F3. 44% of the pilot's runs were exact duplicates of other runs
- `one_agent` drops the protocol, so it is the same run in all 3 protocols of a model, task setting and replicate:
  480 of its 720 runs are repeats. `isolated` has no links, so its base, its all_independent and fully_connected's
  all_independent are the same run: 480 more. Checked on the logs: identical ended_by, steps, calls and tokens in 240/240
  cases for each. Only 1,200 of 2,160 runs are distinct.
- It also shows that runs are reproducible: same config and seed → byte-identical results.
- Consequence: pooled sample sizes are smaller than they look (one_agent: 24 distinct runs per model, not 72).
- **Acted on**: `framework/experiment.py` runs a run once when its config differs from another only in the cell name
  (`run_key`, `Unit.same_as`); `runs.csv` gets a `run_dir` column to count shared runs once. This removes the one_agent
  repeats (pilot: 2,160 → 1,680 runs). The `isolated` duplicates differ in config (protocol structure), so they are
  removed by design instead: **open**, drop `isolated` from the next grid (it is fully_connected's all_independent).

### F4. `ended_by: all_solved` means every agent solved, not the team
- `framework/tasks/wordcraft/task.py:106`: a multi-agent run ends `all_solved` only if *each* agent's own environment
  reached the target. Comparing it with one_agent (one agent must solve) penalises bigger teams: star (3 agents) looked
  better than fully_connected (6 agents) on it (39% vs 29%) only because fewer agents had to succeed.
- Use `solved_any` (any agent reached the target) from `results.csv` for team success; `all_solved` in the sweep log
  is a progress signal only.

### F5. Teams beat a single agent through more attempts, not through communication
- `solved_any`, all models pooled (240 runs per cell): one agent 39% [33–45]; fully_connected without messages
  (all_independent) 52% [46–58], with messages (base) 47% [41–53]; star without messages 54% [47–60], with 52% [46–58].
- Messages never help and sometimes hurt (not significant pooled). Clearest per model: gemma3-4b fully_connected 11/24
  with messages vs 17/24 without, star 15 vs 17; smollm2-360m fully_connected 7 vs 11.
- Same direction for `team_coverage` (FC 0.269 vs 0.289) and `steps_to_target`.
- **Acted on**: tested in the main experiment, see F16 (fully_connected messages hurt) and F18 (star: neutral).

### F6. The gain from a team follows how different its agents are
- Qwen3 agents behave almost like copies: `redundancy` 0.76–0.95 and final `pairwise_divergence` 0.00–0.03 in base,
  and a Qwen3-8B team barely beats one agent (58% vs 54%). Llama 3.2 and SmolLM2-1.7B teams are the most varied
  (redundancy 0.50–0.66, divergence 0.07–0.13; smollm2-360m 0.75 and 0.08) and gain the most: llama3.2-3b 17% alone →
  46–62% as a team, smollm2-1.7b 29% → 54–62%.
- Not a seeding bug: every call gets its own seed from (seed, replicate, agent, step, attempt) (`call_seed`,
  `framework/engine/engine.py:82`), checked in `seed0_rep3` (15 calls, 15 different seeds).
- Part of the Llama/SmolLM2 variety is noise from failed answers (F8).
- Consequence: temperature-driven variety (`all_independent_temp_sweep`) is the baseline to beat; but the sweep as
  built lowers the variety instead (F21), and a sweep centred on 1.0 changes nothing (F27): **superseded**, variety
  from temperature does not help. Variety *between families* does not help either (F49: a silenced mixed team solves
  what its members' agents predict, no more than Llama alone); this entry only shows that models whose agents differ more gain more from a team. Random agents add more
  variety than any LLM team (F30, F31).

### F7. Model ranking (single agent, one_agent, 24 distinct runs each, `solved_any`)
- gemma3-4b 62%, qwen3-8b 54%, qwen3-4b 50%, qwen3-1.7b 42%, gemma3-1b 38%, qwen3-0.6b 33%, smollm2-360m 33%,
  llama3.2-1b 29%, smollm2-1.7b 29%, llama3.2-3b 17%. Only the ends of the list are clearly apart (±20 points).
- Qwen3 improves with size in every version and protocol.
- Llama and SmolLM2 are ranked low partly because of the prompt (F8): **superseded for Llama** by F14 (with prompts
  v2 llama3.2-3b solves as often as qwen3-4b on the same targets); SmolLM2 stays low.

### F8. Llama and SmolLM2 mistake the rules' example for their own game (prompt v1)
- `parse_failure_rate` (answers refused and asked again): llama3.2-1b 76%, llama3.2-3b 74%, smollm2-1.7b 66%,
  smollm2-360m 59%, gemma3-1b 21%; qwen3 ≤2%, gemma3-4b 1%. Calls per counted answer 2.0–2.4 vs ~1.0.
- In `seed0_rep3` (llama3.2-3b; target 'roe', inventory 'ant', 'day', 'net', 'sea', 'wind') the first answer was
  `'metal' and 'human'`, "a cyborg often has metallic parts": the items and target of the example in
  `prompts/v1/wordcraft/rules_targeted.txt`. Other refused answers used items that are in no inventory ('fish',
  'water'). 4 of 15 calls were refused.
- Cause: in v1 the example is laid out exactly like the real task, under the same `<Current task>` header.
- **Acted on**: `prompts/v2` (task setting `prompts: v2`), which frames the example as another game (`<Example task>`
  … `<End of example>`) and says to use only items of the own inventory; nothing else changes.
  `configs/experiments/prompt_v2_check.yaml` measures it against the pilot, run by run: see F14 (v2 works).
  How often the example is copied in the whole pilot: see F13, its items are the most invented ones.

### F9. Some models barely use the communication channel
- Messages written per run (base, FC and star): qwen3 8.4–10.2, gemma3-4b 10.3, llama3.2 4.8–5.0, gemma3-1b 4.8,
  smollm2-1.7b 2.3, smollm2-360m 0.6. For SmolLM2 "with messages" is close to "without".
- Messages are followed: `adoption_rate` 0.81–0.96 for qwen3 and 0.81 for smollm2-360m, 0.45–0.71 for the others;
  blind adoption (following without own reason) 0.07–0.32, highest for smollm2-360m.

### F10. Two of the four task settings are at the ceiling or the floor
- `solved_any` (FC with messages / FC without / star with / one agent), all models:
  depth 1, 0 distractors 98/98/100/92%; depth 1, 3 distractors 57/63/62/38%; depth 2, 0 distractors 20/33/35/17%;
  depth 2, 3 distractors 13/13/12/8%.
- Only depth 1 with distractors and depth 2 without separate the versions. Depth 2 with distractors in 4 steps is
  nearly impossible. **Acted on**: the main grid and the later ones use only the two middle settings (`hints`
  and `hints2` use depth 2 with 6 distractors instead).

### F11. Cost: about 20 GPU-hours for the pilot, nearly independent of model size
- Mean seconds per run (base / all_independent / one_agent): qwen3-0.6b 29/24/5, qwen3-8b 35/30/6, gemma3-4b 29/21/4,
  llama3.2-3b 74/72/16, smollm2-1.7b 96/80/17. Generation (HF transformers, batch 1) is ~26 tokens/s and bound by
  per-token overhead, so an 8B model costs about what a 0.6B one does; the slow ones are slow because of retries (F8)
  and long answers.

### F12. Copying the example explains only 4–18% of the refused answers; most are invented items
**Superseded by F13**: the 4–18% counted only answers whose *two* items both come from the example. Most refused
answers pair one example item with one real item, so this undercounts the copying badly.
- Over every LLM call of the pilot's distinct runs (duplicates of F3 skipped; counted on giano over
  `runs/pilot/*/*/seed0_rep*/events.jsonl`, completions only), per model: refused answers, share of them refused for an
  item not in the inventory, share whose combination uses only the example's items ('fire', 'human', 'life',
  'metal'), and answers mentioning "cyborg":
  llama3.2-1b 2,528/3,433 refused (74%): 81% not in inventory, 18% example items, 569 mention cyborg;
  llama3.2-3b 2,874/3,609 (80%): 83%, 15%, 563; smollm2-360m 2,412/3,239 (74%): 58%, 12%, 438;
  smollm2-1.7b 2,428/3,289 (74%): 51%, 4%, 187; gemma3-1b 824/2,016 (41%): 54%, 4%, 22;
  gemma3-4b 38/1,293 (3%) and qwen3 0–44 per model (≤3%), none with example items.
- So the example of F8 is copied, but most refusals use items that are not from it ('fish', 'water' in `seed0_rep3`).
  The rules' inline examples ('fire' and 'water' → 'steam', 'wall' and 'wall' → 'house') may leak too: not yet counted.
  For SmolLM2 and gemma3-1b about half the refusals are something else than a missing item (likely format).
- **Open**: which items are invented and what the other refusals are (tally on giano); then decide whether v2 needs a
  further change (reword the inline examples, or repeat the inventory in the retry message).

### F13. What the refused answers are: the example's items, the game's classic elements, and broken format
- Tally on giano of the refused answers of llama3.2 ×2, smollm2 ×2 and gemma3-1b (pilot, distinct runs, prompts v1):
  items named in "not in your inventory" refusals, and the other error messages. Counts are of item mentions.
- The most invented items come from the prompt itself:
  - the v1 example ('metal', 'life', 'human', 'fire', 'robot'): llama3.2-1b 439/398/306/204/32, llama3.2-3b
    400/319/193/347, smollm2-360m 279/328/105/151/32, smollm2-1.7b 79/79/38/56;
  - the rules' inline examples ('fire' and 'water' → 'steam', 'wall' and 'wall' → 'house'): 'water' 143 (llama 1B),
    374 (llama 3B), 98 and 85 (smollm2); 'wall' 47 and 24; 'house' 33;
  - the answer format itself: smollm2-360m answered `'first item' and 'second item'` 162 times.
- Items of the real Little Alchemy 2, which starts from air, earth, fire and water: 'stone' 737, 'earth' 280, 'wood' 188,
  'rock' 163, 'air' 71 (llama3.2-3b); the model plays the game it knows, not the inventory it is given.
- The target used as an ingredient: 'roe' 94 (llama3.2-1b).
- gemma3-1b invents other plausible items ('mermaid' 61, 'petroleum' 61, 'explosion' 60, 'mineral' 56, 'steel' 56),
  more like items it hopes to make than copies.
- The refusals that are not about items are format: no line starting with `Combination:` (llama 388 and 463, smollm2
  985 and 539, gemma3-1b 353), a malformed combination line (smollm2-360m 352, llama3.2-1b 70), answers cut off at
  256 tokens (≤56 per model).
- (The ', ' "item" in the tally is an artifact of splitting the error message, not an answer.)
- Consequence: v2 targets the biggest single source (the example) but leaves the inline examples, the format
  placeholders and the inventory reminder as they are. **Open**: wait for `prompt_v2_check`; if the example items
  drop but failures stay high, a v3 could (a) reword the inline examples with items that are not Little Alchemy
  basics, (b) write the format as `Combination: '<an item of your inventory>' and '<another one>'`, (c) repeat the
  inventory in the retry message. These are failures of instruction following, so how far to remove them is a choice
  of the study, not a bug fix. See F14 for what v2 left.

---

## Prompt v2 check: `runs/prompt_v2_check` (2026-11-01, job 74062)

Grid `configs/experiments/prompt_v2_check.yaml`: llama3.2 ×2, smollm2 ×2, gemma3-1b and qwen3-4b (control) ×
fully_connected and star × depth 1 and 2 with 3 distractors × replicates 0–3 × base and one_agent, prompts v2. 192 runs,
144 distinct (one_agent shared across protocols, F3), 0 failed. Each run has the target of its pilot twin (same seed and
replicate), so v1 and v2 are compared pair by pair: 144 pairs, 24 per model. Intervals are 95% paired bootstraps.
Sources: `run_62/prompt_v2_check/` (runs, `runs.csv`), `run_62/runs.csv` (the pilot's `runs.csv`).

### F14. Prompt v2 cuts the weak models' refused answers by a third and lifts Llama's success; Qwen is unaffected
- `parse_failure_rate` v1 → v2: llama3.2-3b 0.59 → 0.22 [−0.52, −0.22], llama3.2-1b 0.63 → 0.45 [−0.27, −0.10],
  smollm2-1.7b 0.64 → 0.38 [−0.35, −0.18], smollm2-360m 0.69 → 0.63 [−0.12, 0.00], gemma3-1b 0.26 → 0.19
  [−0.16, +0.01]; all five pooled 0.56 → 0.37 [−0.24, −0.14]. Control qwen3-4b 0.04 → 0.03 (no change).
- Copying the example almost disappears: answers mentioning "cyborg" went from 16–17% of all Llama calls in the pilot
  (F13) to 6 of 483 (llama3.2-1b) and 0 of 323 (llama3.2-3b); smollm2-360m 14% → 30 of 648 (5%).
- Success (`solved_any`, pairs where v1 / v2 solved: both, v1 only, v2 only, neither): llama3.2-3b 9/0/4/11,
  0.38 → 0.54 [+0.04, +0.33]; llama3.2-1b 2/1/5/16, 0.12 → 0.29 [0.00, +0.38]; smollm2-1.7b 5/3/2/14,
  smollm2-360m 1/1/1/21 and gemma3-1b 6/3/1/14 (no change); qwen3-4b 15/0/0/9, the same outcome on every target.
  `team_coverage` and `invalid_combo_rate` do not change.
- Cheaper: calls per run llama3.2-3b 24.0 → 13.5, smollm2-1.7b 27.0 → 21.1, llama3.2-1b 24.5 → 20.1.
- What v2 leaves (refusals for an item not in the inventory, share by cause; 'fire' and 'water' are both in the
  rules' inline example and Little Alchemy's starting elements):
  llama3.2-3b: 'fire'/'water' 63%; llama3.2-1b: the target or its intermediate used as ingredient 25%, 'fire'/'water'
  18%; smollm2-360m: example items 22%, 'fire'/'water' 20%, the format's placeholders 14% (`'first item' and
  'second item'` 38 times), plus 203 answers with no or a malformed `Combination:` line; smollm2-1.7b: mostly format
  (100 answers with no or a malformed line); gemma3-1b: 'human' 63 and 'mermaid' 62 (46% count as example items, but it
  mentions "cyborg" once, so this looks like planning a recipe, not copying).
- Consequences: **v2 replaces v1** for the next experiments (it helps the weak models and does not change the strong
  one). With v2, llama3.2-3b (54%) is close to qwen3-4b (62%) on the same targets, so Llama 3.2-3B is a candidate third
  family again, with the most varied agents (F6). SmolLM2 stays unreliable (F7). **Open**: whether a v3 (inventory in
  the retry message, placeholders that cannot be copied, inline examples without 'fire'/'water') is worth another
  check; only the weak models would gain.

---

## Main experiment: `runs/main` (started 2026-11-01)

Grid `configs/experiments/main.yaml`: qwen3-4b, qwen3-8b, gemma3-4b, llama3.2-3b × fully_connected and star × (depth 1,
3 distractors) and (depth 2, 0 distractors) × 20 replicates × base, all_independent, all_independent_temp_sweep,
one_agent, one_vs_multi_token; prompts v2. 1,600 runs, 1,440 distinct. Gated by its first unit (`shard0of320.jsonl`).

### F15. The token-matched single agent is told the safety cap as its remaining rounds, not its real budget
- In the first unit (qwen3-4b, fully_connected, depth 1, rep 0) `one_vs_multi_token` and `one_agent` gave the same
  answer (57 completion tokens, solved in 1 step) but the first prompt of `one_vs_multi_token` was 2 tokens longer
  (493 vs 491): its "Remaining rounds:" line shows the horizon cap of `framework/baselines.py` (SAFETY_FACTOR 10 ×
  6 agents × 4 steps = 240), while the team's agents see 4. Its real limit is the team's token budget, which it does not
  see.
- So when it does not solve at once, it plays as if it had 240 rounds; the comparison "same tokens, one agent" holds,
  but the agent's urgency differs from the team's. All 5 versions of the unit ran without errors.
- Confirmed relevant by the full run (F19): 21 of its 95 fully_connected solves came after step 4.
- **Acted on**: `budget.show_matched_budget` (off by default) replaces the agent's "Remaining rounds" with
  "Remaining budget: N tokens"; on in `configs/experiments/followup.yaml`. It changes nothing (F28): **closed**, the
  main grid's `one_vs_multi_token` stands.

Full run (jobs 74066/74067, 2026-11-01 14:05 → 20:38; shard 0 6.5 h, shard 1 4.6 h): all 1,440 distinct runs ended on
their own, 0 failed. Every version of a replicate has the same target (task seed from seed and replicate), so all
comparisons below are paired: 160 pairs per protocol (4 models × 2 settings × 20 replicates), 40 per model and
protocol. Intervals are 95% paired bootstraps. Success is `solved_any`. Source: `run_main/main/runs.csv`.

### F16. In fully_connected, letting the agents talk makes the team worse
- Same 6 agents with and without messages: base − all_independent = −9.4 points [−14.4, −5.0] (53% vs 62%).
- Negative for every model (qwen3-4b −12 [−23, −3], qwen3-8b −7 [−17, 0], gemma3-4b −12 [−25, 0], llama3.2-3b −5
  [−12, 0]) and in both settings (depth 1 −8.7 [−15.0, −3.7], depth 2 −10.0 [−17.5, −2.5]).
- Team coverage falls too for qwen3-4b (−0.050 [−0.086, −0.019]) and qwen3-8b (−0.034 [−0.057, −0.014]).
- This is the clearest result of the study so far, and it confirms the pilot's direction (F5) with 4× the data.

### F17. Why: fully connected agents herd onto the same combinations
- base vs all_independent in fully_connected (means over runs): messages written 16.2 per run; agents adopt what
  they receive 87% of the time, 26% of the time with no reason of their own (blind adoption); 1.8 copy events per run.
- The team explores less: distinct paths 0.544 vs 0.644, final pairwise divergence 0.040 vs 0.060, repeat rate 0.360
  vs 0.316, new items found by the team 1.42 vs 1.61. Qwen3 agents were already near-copies (F6) and become more so
  (redundancy 0.97 vs 0.89 for qwen3-4b).
- So messages do not pool different knowledge; they pull six agents onto one plan. Refined by F26: both shared results
  and free messages do it.
- Revised (2026-11-22, F64): the adoption and copy numbers have no silenced baseline (0 by construction). Against the
  inbox a silenced agent would have received, talk adds +16 points of result adoption, +0.5 copy events and no blind
  adoption (+0.8). The herding reading rests on distinct paths, divergence and repeats, which are measured in both.

### F18. In star, messages neither help nor hurt
- base − all_independent = +1.2 points [−4.4, +6.9] (corrected 2026-11-03: it read −1.3 [−6.9, +4.4], the depth-1 number); depth 1 −1.3 [−8.7, +6.2], depth 2 +3.7 [−5.0, +12.5].
- The hub writes few messages (2.5 per run) and they are followed less, and rarely blindly (adoption 0.60, blind 0.06).
- Only cell with a clear gain: qwen3-4b +10 [+3, +20] (coverage +0.043 [+0.021, +0.068]). One positive cell in eight
  tests is what chance can give: not a finding on its own.
- Caveat: star has 3 agents and fully_connected 6 (F22), so F16 vs F18 compares two structures *and* two team sizes.

### F19. A single agent with the team's token budget matches the teams without messages and beats fully_connected
- Paired, vs the team with messages (base): one agent with the same number of steps (one_agent) −5.0 [−11.9, +1.9]
  vs fully_connected, −15.6 [−22.5, −8.7] vs star. One agent with the team's token budget (one_vs_multi_token):
  +6.9 [+0.6, +13.1] vs fully_connected, −9.4 [−16.3, −2.5] vs star.
- vs the team without messages: token-matched − all_independent = −2.5 [−6.9, +1.9] (fully_connected), −8.1
  [−13.8, −2.5] (star).
- So at equal tokens one agent is as good as six independent agents and better than six talking ones; three
  independent or star agents still beat one agent at equal tokens.
- It wins partly by playing longer: 17.3 steps per run on fully_connected's budget (up to 49), and 21 of its 95 solves
  came after step 4, the team's horizon. It is also told 240 remaining rounds (F15).

### F20. Messages in fully_connected cost 54% more tokens for less success
- Mean tokens per run / success / tokens per solved run: fully_connected with messages 14,461 / 53% / 27,545; without
  9,399 / 62% / 15,191 (1.8× cheaper per solve); star with 6,006 / 63% / 9,514; without 5,468 / 62% / 8,837; one
  agent 1,608 / 47% / 3,385.
- The difference, 5,062 tokens per run over about 20 agent turns (6 agents × 3.3 steps), is about 250 extra tokens
  per agent turn in fully_connected, where everyone reads everyone's messages.

### F21. The temperature sweep lowers variety instead of raising it
- `TEMP_SWEEP = (0.4, 0.7, 1.0, 1.3)` in `framework/baselines.py` averages 0.85, while every other version samples at
  1.0. Against all_independent (all at 1.0): distinct paths 0.606 vs 0.644, final divergence 0.049 vs 0.060, team new
  items 1.48 vs 1.61 (fully_connected); success −3.7 points [−7.5, −0.6] (fully_connected), −1.9 [−5.0, +1.3] (star).
- So it does not test "more variety helps"; it tests "some colder agents". **Acted on**: `sampling.sweep_temperatures`
  sets the sweep per grid without touching the other versions; the follow-up uses (0.7, 1.0, 1.3), mean 1.0: see F27.

### F22. Protocol and team size are confounded in this grid
- fully_connected has 6 agents and star 3, so "star is better than fully_connected" (63% vs 53% with messages) may be
  structure or size: the no-message teams are equal (62% vs 62%) although one has twice the agents, and the herding of
  F17 grows with the number of senders each agent reads.
- **Acted on**: the follow-up adds `fully_connected3` and `star6` (a hub and 5 spokes), and fully_connected sharing
  only results or only messages, to test where the herding of F17 comes from. **Closed** by F24 and F25: it is the
  structure, not the size.

---

## Follow-up: `runs/followup` (2026-11-02 → 2026-11-03)

Grid `configs/experiments/followup.yaml`: qwen3-4b, gemma3-4b, llama3.2-3b × 6 protocols (fully_connected and star
again; fully_connected3 with 3 agents; star6 with a hub and 5 spokes; fully_connected sharing only results or only
messages) × the main grid's 2 settings × 20 replicates × the main grid's 5 versions, with the temperature sweep centred on
1.0 (0.7, 1.0, 1.3) and the token-matched agent shown its budget. 3,600 runs, 2,520 distinct, all ended on their own,
code `78e7719` clean. The L40s were taken for days, so Qwen and Llama ran on RTX 2080 Ti in float16 (jobs 74110, 74114)
and Gemma on an L40 in bfloat16 (74115). Every version, protocol and model of a replicate has the same target, so all
comparisons are paired: 120 pairs per protocol (3 models × 2 settings × 20). Intervals are 95% paired bootstraps.
Source: `run_followup/followup/runs.csv`, compared with `run_main/main/runs.csv`.

### F23. Runs are reproducible across jobs and nodes, and the results hold in float16
- Gemma (bfloat16 in both): every repeated fully_connected and star run of base, all_independent and one_agent is
  byte-identical to the main experiment's (same steps, calls and tokens), on another node and another day.
- Qwen and Llama in float16: the exact tokens change (3–26 of 80 runs identical), the outcomes do not: success
  float16 − bfloat16 = 0.00 [−0.03, +0.03] (qwen3-4b) and −0.02 [−0.06, +0.02] (llama3.2-3b), 200 pairs each;
  parse failures 0.010 → 0.012 and 0.088 → 0.082. So the follow-up and the main experiment can be read together.

### F24. Fully connected talk hurts at both sizes; star is neutral at both: it is the structure, not the size
- base − no links: fully_connected 6 agents −10.8 [−17.5, −5.0] (the main experiment again: −9.4), 3 agents −7.5
  [−15.0, 0.0]; star 3 agents +4.2 [−3.3, +11.7], 6 agents +0.8 [−6.7, +8.3].
- Same direction for each model in fully_connected (−10 to −12 at 6 agents, −3 to −12 at 3); star +5/+5/+3 at 3 agents.
- Resolves F22: the gap between fully_connected and star is the structure (everyone reads everyone vs a hub).

### F25. Talking erases the gain from a bigger team
- Without links, 6 agents beat 3: fully_connected 6 − 3 = +5.8 [+2.5, +10.0], star 6 − 3 = +4.2 [+0.8, +8.3] (more
  independent attempts).
- With links, size makes no difference: fully_connected 6 − 3 = +2.5 [−3.3, +8.3], star 6 − 3 = +0.8 [−5.8, +7.5].
- In fully_connected the extra agents' attempts are lost to herding (F26); in star the hub reads 5 spokes instead of 2
  but writes as few messages (2.5 per run), and copy events double (0.6 → 1.35).

### F26. Herding comes through both channels, through messages more
- fully_connected (6 agents) base − no links: sharing only results −4.2 [−10.0, +1.7], only messages −6.7 [−13.3,
  −0.8], both −10.8 [−17.5, −5.0]: roughly additive.
- Different mechanisms: shared results are copied (2.6 copy events per run, the most of any protocol) but agents repeat
  less (repeat rate 0.27); messages make agents retry the same suggestions (repeat rate 0.37, the highest; adoption
  0.47); with both, copying 2.3, repeats 0.33, blind adoption 0.22.
- Sharing only results hurts only Llama (−12; Qwen and Gemma 0); messages hurt all three (−5 to −10).
- Star avoids both: spokes send results to the hub only, and the hub's few messages are rarely followed blindly (blind
  adoption 0.04–0.05 vs 0.16–0.22 in fully_connected).
- Revised (2026-11-22, F64): copy events and blind adoption count only what an agent received, so they differ between
  protocols partly by construction (fewer senders, fewer counted copies); compare them against a silenced baseline.

### F27. A temperature sweep centred on the base temperature changes nothing
- (0.7, 1.0, 1.3) − all at 1.0, no links: fully_connected 6 −0.8 [−4.2, +2.5], 3 −2.5 [−5.8, +0.8], star 3 0.0
  [−4.2, +5.0], star 6 0.0 [−3.3, +3.3].
- With F21 (a sweep averaging 0.85 hurt by 3.7): varying the temperature adds no useful variety; lowering it costs a
  little. Supersedes F6's "baseline to beat".

### F28. Showing the token-matched agent its budget changes nothing; F19 holds
- Paired with the main experiment (same targets), the agent told its budget instead of 240 rounds: Gemma (bfloat16 in
  both) −2.5 [−15.0, +7.5] (fully_connected budget) and −2.5 [−12.5, +7.5] (star); Qwen and Llama 0.0 and −1.3; steps
  per run about the same (Gemma 13.8 → 14.6). Closes F15.
- F19 again: token-matched − team with talk +6.7 [−0.8, +14.2] (fully_connected 6), −13.3 [−20.8, −5.8] (star 3);
  − team without talk −4.2 [−9.2, +0.8] and −9.2 [−15.8, −2.5].

### F29. Cost per solved run: the 3-agent star is the cheapest team
- Tokens per solved run (team with talk / without): star 3 9.2k / 9.2k, fully_connected 3 12.0k / 8.2k, star 6
  17.8k / 16.4k, fully_connected 6 26.9k / 14.8k; fully_connected 6 sharing only results 17.8k, only messages 23.5k.
  One agent: about 3.3k (F20).
- Talk is nearly free in star (+7% tokens per run) and doubles the cost of a solve in fully_connected 6.

---

## Calibration against random agents (2026-11-03, no GPU)

Simulated random agents on the main grid's 40 targets (2 settings × 20 replicates; the follow-up uses the same ones),
2,000 games per target, with the real recipe book and environment rules: each round an agent picks a pair of its
inventory uniformly, either never repeating its own pairs ("no-repeat") or with replacement. Compared with the LLM
runs of the main experiment (all 4 models, 80 runs per cell, shared runs counted once). Script:
`run_main/random_baseline.py` (local, git-ignored).

### F30. Random teams match the LLM teams at depth 1 and beat every LLM condition at depth 2
- Depth 1, 3 distractors (5 items, 15 pairs): one random agent 26% (no-repeat) / 24% (with replacement) vs one LLM
  agent 65%; 6 random agents 82% / 80% vs 6 independent LLM agents 82%, with talk 74% (fully_connected); 3 random
  agents 60% vs the 3-agent star 81% (with or without talk).
- Depth 2, 0 distractors (about 3 items, 6 pairs): one random agent 24% / 19% vs one LLM 30%; 6 random agents 63% /
  55% vs 6 independent LLM agents 41%, with talk 31%; 6 random agents that skip pairs any teammate found invalid 82%.
  One random agent with 17 rounds (what the token-matched agent plays, F19) 79% vs the token-matched LLM 42%.
- Why: the LLMs' knowledge picks a good first pair (depth 1, one agent: 65% vs 26%) but they explore badly: 41% of
  their depth-2 rounds repeat a pair they already tried (20% at depth 1), against the rules' instruction, and agents
  of one model try the same pairs (F6). The outcome is mostly fixed by the target: the 6-agent and 3-agent
  independent teams have the same outcome on 148 of 160 targets.
- Consequences: "teams help through more attempts" (F5, F19, F25) is really "extra agents add the variety a single
  model lacks", and random agents add more. The search spaces are so small that blind enumeration is a strong
  baseline: every result so far must be read against it. Talk can at best recover what herding loses (the random
  team with shared failures shows the head-room: +9 at depth 1, +19 at depth 2). And since all agents see the same
  inventory and target, there is nothing for talk to carry except who tries what. **Acted on**: random agents in the
  framework (`framework/agents/backends/mock.py`, models `mock` and `mock_norepeat`), confirmed on the cluster (F31); a
  task where agents hold different information (`hints`, F33–F36). Part of the depth-2 success comes from targets
  with a shortcut (F32), but random teams still win without them (F31).

---

## Random agents on the cluster: `runs/random_baseline` (2026-11-04, job 74155)

Grid `configs/experiments/random_baseline.yaml`: random agents `mock` (picks two items with replacement) and
`mock_norepeat` (never repeats its own pairs, and skips pairs a teammate reported invalid when it sees them) × 5
protocols (fully_connected, star, fully_connected3, star6, fully_connected_results) × the main grid's 2 settings × 200
replicates (0–19 are the main targets) × base, all_independent, one_agent, one_agent_scaled_steps. 16,000 rows, 9,600
distinct, 0 failed, code `0f59dfd` clean, rtx2080. A random agent plays each target once (its seeds are fixed by the
replicate), so per-target comparisons are noisy. Source: `run_random_baseline/random_baseline/runs.csv` (complete; only
1,092 of the 9,600 run folders were copied).

### F31. The real pipeline confirms F30: random teams match the LLM teams at depth 1 and beat them at depth 2
- 200 targets, with replacement / no-repeat: depth 1, 6 agents 85.0% / 83.5%, 3 agents 57.5 / 53.5, one agent 25.0 /
  25.0; depth 2, 6 agents 67.0 / 64.0, 3 agents 49.5 / 47.5, one agent 25.5 / 27.5. The simulation of F30 gave 82 and
  63 for 6 agents.
- Check: `mock` ignores what it receives, and its base equals its all_independent exactly in every protocol, so the
  pipeline adds nothing of its own.
- Sharing helps random teams: `mock_norepeat` in fully_connected (it skips teammates' failures) vs no links: depth 1
  86.0 vs 83.5, depth 2 **80.5 vs 64.0**; star 63.0 vs 53.5 (depth 1), 46.5 vs 47.5 (depth 2).
- Paired with the LLMs on the main targets (4 models × 20 targets, bootstrap by target), LLM − random: depth 1, 6
  independent agents +2.5 [−16.2, +23.8], 3-agent star +37.5 [+11.2, +61.3], one agent +55.0 [+33.8, +72.5]; depth 2,
  6 independent agents −33.8 [−57.5, −8.8], 6 talking agents −43.8 [−65.0, −21.2], 3-agent star −18.8 [−41.2, +3.8],
  one agent −5.0 [−25.0, +15.0].
- Without the shortcut targets of F32, random teams of 6 still solve 53–56% at depth 2, the LLM teams 31%.
- So the models' knowledge pays off for one agent and for small teams at depth 1; once a team has 6 agents, or the
  task needs two steps, blind trial and error does as well or better.

### F32. A quarter of the depth-2 targets can be made in one step from the starting items
- `sample_targeted` (`framework/tasks/wordcraft/tasks.py`) picks one recipe of the target (and, at depth 2, one of an
  ingredient) but does not check the target's other recipes against the starting items. Over 200 targets: depth 2 with
  0 distractors 51 have a direct recipe, depth 2 with 6 distractors 54; depth 1 with 3 distractors 13 have a second
  direct recipe.
- In the targets used: main depth 2 3 of 20 (replicate 0 'tank' = 'car' + 'metal', 11 'solar system' = 'planet' +
  'planet', 16 'pollen' = 'plant' + 'wind'), hints 4 of 20 (the same three and 10 'spaceship' = 'airplane' + 'space').
  In the hints run of replicate 0, five of six agents made 'tank' from 'car' and 'metal' in round one.
- They carry much of the depth-2 success. Main, 4 models, shortcut targets vs the rest: one agent 91.7% vs 19.1%, 6
  independent agents 100% vs 30.9%, 6 talking agents 75.0% vs 23.5%. Hints without notes: 58–67% vs 0–10%.
- The paired results hold without them: F16 (fully_connected, talk − no links) −6.6 [−11.0, −2.2] on 136 pairs (−9.4
  with them); F18 (star) +1.5 [−4.4, +8.1].
- Consequences: depth-2 success rates overstate how often agents solve two-step tasks; the paired differences stand.
  **Acted on**: `task.allow_shortcuts: false` draws again any task where the target or the intermediate has a recipe
  made only of starting items besides the path's own (`other_route` in `tasks.py`; at depth 1 this also rejects a
  second direct recipe); 0 of 200 drawn tasks have one. The default stays true, so the earlier grids keep their
  targets (checked: 60 of 60 stored tasks reproduced). Used by `hints2`. Earlier depth-2 results should be reported
  without shortcut targets too.

---

## Hints: agents that hold different information, `runs/hints` (2026-11-04 → 2026-11-05)

Grid `configs/experiments/hints.yaml`: qwen3-4b, gemma3-4b, llama3.2-3b and random agents (`mock_norepeat`) × 5
protocols (fully_connected, star, fully_connected sharing only results / only messages / only failures) × depth 2 with
6 distractors (9 items, 45 pairs) × notes split / all / none × 20 replicates × base, all_independent, one_agent. Each
agent has 2 private notes, true recipes shown only to it. With notes split, the two recipes of the target's path go to
two different agents (in star, 2 of 3) and every other note is a recipe off the path (a decoy); with all, every agent
holds both; with none, nobody has notes. A single agent always gets both recipes. 3,600 rows, 1,920 distinct, all
ended on their own, code `0f59dfd` clean. Gates 74158 (rtx2080) and 74161 (L40); full jobs 74162 (Qwen, Llama, random:
rtx2080, float16) and 74163 (Gemma: L40, bfloat16). Every setting, protocol and model of a replicate has the same
target, so comparisons are paired across all of them: 60 pairs per protocol (3 models × 20). Intervals are 95%
bootstraps resampled by target. 4 of the 20 targets have a shortcut (F32); numbers exclude them (48 pairs) unless they
say "all 20". Sources: `run_hints/hints/runs.csv` and the runs' `events.jsonl`.

### F33. Talk does not pool what only some agents know
- Success without shortcut targets (LLMs pooled, 48 runs per cell):
  - no notes: one agent 2%, 6 independent agents 10%, teams with talk 0–8%; random teams 0%;
  - notes split: 6 independent agents 23%, 3 independent agents 23%; with talk fully_connected 27%, results only 29%,
    messages only 17%, failures only 25%, star 29%; **one agent holding both recipes 60%**;
  - every agent holds both: independent teams 90%, with talk 81–88%; one agent 62%.
- Notes split, talk − no links: fully_connected +4.2 [−6.2, +14.6], results only +6.2 [−4.2, +16.7], messages only
  −6.2 [−14.6, +2.1], failures only +2.1 [0.0, +6.2], star +6.2 [−2.1, +14.6]. All 20 targets, the 5 protocols
  pooled: −1.0 [−9.0, +5.3].
- The information is in the team and unused: every agent holding both − notes split (no links) +66.7 [+50.0, +81.2];
  notes split − none +12.5 [0.0, +25.0]. One agent holding both − 6 talking agents with the notes split +33.3 [+14.6,
  +50.0] (fully_connected), +31.2 [+14.6, +50.0] (star).
- Checks: one agent with notes all − with notes split (the same information) +1.7 [−5.0, +10.0]; 6 independent agents
  holding both − one agent holding both +23.3 [+13.3, +33.3] (all 20).
- So when the two halves of the recipe sit with two agents a team solves about a quarter of the tasks, when one agent
  holds both 60%, and talk recovers almost none of the gap. This is the study's first test where talk had something
  to carry, and it carried almost nothing.
- Revised (2026-11-20): with real names the silenced baseline guesses the missing recipe (F52). With made-up names
  silenced teams solve 0% and talk adds +7.5 to +45 points (F61): talk pools, and the leak hid it.

### F34. Why: holders seldom pass their notes on or even use them, and the others seldom act on them
- From the logs (notes split, with talk, without shortcut targets, 48 runs per protocol):
  - holders of the intermediate's recipe try it in 44–54% of runs (at once in 23–31%);
  - holders name their path note in a message rarely: the intermediate's recipe in 6–11% of their messages (in 12–26%
    of runs at least once), the target's recipe in 9–32% (23–50% of runs; most in star, where the hub hears it);
  - the others try a recipe that only a teammate holds in 3–18% (intermediate) and 2–14% (target) of cases, against
    4–5% and 2–5% without links (guessing); star is highest (18% and 14%);
  - the target is mostly made by the holder of the target's recipe once it found the intermediate itself (it made the
    intermediate in 17–33% of runs with links, 15–19% without).
- Decoys distract: 51–57% of agents try one of their off-path notes and 27–40% of all rounds go to them, although the
  target is shown.
- Even one agent holding both recipes never tries the intermediate's recipe in 11 of 48 runs, and in 10 more never
  tries the target's.
- Notes bring premature attempts: with every agent holding both (qwen3-4b and gemma3-4b, no links), 275 of 276 refused
  answers try the target's recipe before the intermediate exists; parse failure rate 0.07 → 0.18 (Qwen) and 0.02 →
  0.18 (Gemma) from no notes to all.
- Consequence: it fails at both ends. Holders do not tell (the message slot asks for "what you want to tell the other
  players"; nothing mentions notes) and do not reason "my note makes X, and the target needs X"; receivers rarely act
  on what they hear. **Acted on**: `hints2` (notes without decoys) and `hints2_share` (holders told to tell the others
  what their notes say, `task.share_notes`) separate "do not think of telling" from "cannot use what is told".

### F35. Sharing failures does not help LLM agents: they retry pairs a teammate reported failing
- fully_connected sharing only failures − no links: notes split +2.1 [0.0, +6.2], none −4.2 [−10.4, 0.0] (48 pairs),
  all −3.3 [−8.3, 0.0] (all 20). Random agents gain 16.5 points from the same information (F31, depth 2).
- With a teammate's failure in the inbox, 20% of LLM actions repeat a pair a teammate reported failing (blind adoption
  0.198, all hint settings); repeat rate 0.36 vs 0.35 without links, redundancy 0.62 in both.
- So the head-room of "avoid what failed" (F30, F31) is not reached: the models do not use the failure list. Closes the
  last herding remedy proposed after F26.
- Revised (2026-12-05, F74): scored on main's turns, a text line "we already tried X, try a different combination"
  lowers the mass on teammates' pairs as much as a repel vector for Qwen and Gemma3-4B (−32 to −38 points); Llama
  ignores it (+0.4) and only the vector moves it (−41.5).

### F36. On the 9-item task, talk without notes still hurts, and with full notes it does not help
- All 20 targets, talk − no links: no notes fully_connected −10.0 [−20.0, −1.7], results / messages / failures only
  −3.3 each, star −5.0 [−10.0, 0.0]; everyone holds both: fully_connected −5.0 [−15.0, +5.0], results only −5.0
  [−11.7, +1.7], messages only 0.0, failures only −3.3 [−8.3, 0.0], star −5.0 [−13.3, +3.3].
- Herding as in F17: fully_connected with talk blind adoption 0.16, 2.4 copy events per run; tokens per run 20.1k vs
  13.6k without links; star the cheapest team, 8.9k.
- No setting in this grid has talk significantly helping. With 20 targets the intervals are ±10–15 points: effects
  smaller than that cannot be seen.

---

## Hints 2: why the notes are not pooled, `runs/hints2` and `runs/hints2_share` (2026-11-05)

Grid `configs/experiments/hints2.yaml`: qwen3-4b, gemma3-4b, llama3.2-3b and random agents × fully_connected and star ×
depth 2 with 6 distractors × notes split with decoys, split without decoys (only the two holders have notes, one recipe
each) and all × 40 targets drawn without shortcuts (`allow_shortcuts: false`; checked: 0 of 40 have another route) ×
base, all_independent, one_agent. 2,880 rows, 2,400 distinct. `configs/experiments/hints2_share.yaml`: the split fully
connected teams again (base only), each holder told "The other players do not know your notes: use your message to
tell them what your notes say." (`task.share_notes`); 240 runs with the same tasks and notes as hints2 (checked: 40 of
40). All ended on their own, 0 failed. Gates 74189 (rtx2080) and 74192 (L40); full jobs 74193 (Qwen, Llama, random:
rtx2080, float16), 74194 (Gemma: L40, bfloat16), 74195 and 74196 (share). Code `07adf9f`, recorded as dirty (F41).
Comparisons are paired by target: 120 pairs (3 models × 40), 95% bootstraps resampled by target. Sources:
`run_hints2/hints2/runs.csv`, `run_hints2_share/hints2_share/runs.csv` and the runs' `events.jsonl`.

### F37. On 40 targets without shortcuts, talk still does not pool split notes (F33 confirmed)
- Success, LLMs pooled (120 runs each), notes split with decoys: 6 silenced agents 21.7%, 3 silenced 21.7%, fully
  connected with talk 21.7%, star with talk 25.0%; one agent holding both recipes 70.0%; every agent holding both:
  silenced 90.8% (fully_connected) and 88.3% (star). Random teams 0–2.5% in every setting.
- Talk − silenced, notes split: fully_connected 0.0 [−7.5, +7.5], star +3.3 [−4.2, +10.8]; without decoys −0.8
  [−10.8, +9.2] and 0.0 [−9.2, +9.2].
- Every agent holding both − notes split (silenced): +69.2 [+60.0, +77.5] (fully_connected), +66.7 [+58.3, +75.0]
  (star). One agent holding both − talking team with the notes split: +48.3 [+36.7, +60.0] (fully_connected), +45.0
  [+34.2, +55.8] (star).
- Checks: one agent with notes all vs split (the same information) −0.8 [−2.5, 0.0]; with and without decoys its runs
  are identical (a single agent gets both recipes and no decoys either way).

### F38. Told to share, holders do tell; their teammates still rarely use it
- The instruction raises success: share − talk without it +15.0 [+9.2, +21.7] with decoys (21.7% → 36.7%; Qwen +22,
  Gemma +12, Llama +10) and +13.3 [+4.2, +22.5] without (31.7% → 45.0%); share − silenced +15.0 [+7.5, +22.5] and
  +12.5 [+2.5, +22.5]. It closes about a fifth of the gap: share − every agent holding both −54.2 [−63.3, −45.0]
  (decoys) and −45.8 [−55.8, −35.8]; share − one agent holding both −33.3 [−44.2, −21.7] and −25.0 [−35.8, −14.2].
- From the logs (fully_connected, notes split; talk without the instruction → with it; with decoys / without):
  - the holder of the intermediate's recipe names it in its first message 13% → 63% / 17% → 82% (at least once 24% →
    85% / 28% → 90%); the holder of the target's recipe 13% → 49% / 23% → 65% (at least once 28% → 65% / 38% → 78%);
  - a teammate tries the intermediate's recipe 20% → 20% / 28% → 39% (silenced: 9% / 17%), the target's recipe 7% →
    10% / 10% → 14% (silenced: 4% / 7%);
  - without decoys, a receiver with the intermediate's recipe in its inbox in round 1 plays it in 72 of 457 answers
    (16%);
  - agents that make the target per run 0.57 → 0.68 / 0.73 → 0.97 (of 6); refused answers that try the target's
    recipe before the intermediate exists 3.0 → 5.1 / 2.6 → 3.0 per run.
- In the examples, receivers either ignore a teammate's true note or follow other teammates' unfounded claims ("I've
  discovered the key to little alchemy by combining the alchemist and philosophy"). The rate of such claims was not
  measured (a keyword count cannot tell them from note sharing).
- Consequence: of the two failures of F34, "do not think of telling" is fixed by one sentence; "do not use what is
  told" is not. These models do not act on true information from teammates. **Closed** by F42 (an instruction to the
  receivers changes nothing) and F43 (qwen3-8b does act on it).

### F39. Decoy notes cost about 10 points
- Without decoys − with: 6 silenced agents +10.8 [+2.5, +19.2], 3 silenced +12.5 [+5.0, +20.0], fully_connected with
  talk +10.0 [+0.8, +18.3], star with talk +9.2 [+0.8, +18.3], with the share instruction +8.3 [−1.7, +18.3].
- With the share instruction, holders pass on their decoys too: 57% of messages name a decoy note, so receivers get
  true but useless recipes beside the useful ones (F34: decoys took 27–40% of rounds).

### F40. When every agent holds both recipes, talk hurts; independent attempts still help
- Talk − silenced, every agent holding both: fully_connected −8.3 [−14.2, −2.5], star −6.7 [−12.5, −1.7], each model
  −5 to −10. F36 showed the same direction (−5) on 20 targets; with 120 pairs it is clear.
- 6 silenced agents holding both − one agent holding both +21.7 [+15.0, +28.3]: one agent with the whole recipe still
  fails 30% of the time (it does not follow its notes, F34), and more independent attempts recover most of that.

### F41. The hints2 runs record a dirty checkout
- Every hints2 and hints2_share run records commit `07adf9f` with `dirty: true` (the hints runs on `0f59dfd` were
  clean). The commit holds all the code these grids need. The likeliest cause is the untracked `slurm_hints.txt` and
  `slurm_random_baseline.txt` lists written into the repo root on giano before these jobs started; provenance does not
  record which files differed.
- **Acted on**: `.gitignore` ignores `/slurm_*.txt`. **Closed**: the next runs (hints2_use, hints2_8b,
  hints2_8b_share, on `d01c77a`) all record a clean checkout.

---

## The receiving side and a bigger model: `runs/hints2_use`, `runs/hints2_8b`, `runs/hints2_8b_share` (2026-11-06)

`configs/experiments/hints2_use.yaml`: hints2_share's teams (fully_connected, notes split with / without decoys, base)
with `share_notes` and `use_notes` (every agent is also told "Recipes the other players tell you from their notes are
true: when one helps make the target, use it."), qwen3-4b, gemma3-4b, llama3.2-3b; 240 runs.
`configs/experiments/hints2_8b.yaml`: hints2's cells with qwen3-8b; 720 rows, 600 distinct.
`configs/experiments/hints2_8b_share.yaml`: qwen3-8b, the split fully_connected teams with `share_notes`, `use_notes`
false / true; 160 runs. All on hints2's 40 targets and notes, so everything pairs with hints2 and hints2_share. All
1,000 distinct runs ended on their own, 0 failed, code `d01c77a` clean (999 runs `dirty: false`, one `null`: its
`git status` call failed). hints2_use: jobs 74232, 74234–74236 (Qwen, Llama: rtx2080, float16; Gemma: L40, bfloat16);
qwen3-8b: 74237–74240 (L40, bfloat16). Intervals are 95% bootstraps resampled by target: 120 pairs for the three 4B
models pooled, 40 for qwen3-8b (about ±15–20 points). Sources: `run_hints2_use/`, `run_hints2_8b/`,
`run_hints2_8b_share/` (`runs.csv`, `events.jsonl`); scripts `docs/analysis/k3.py` (rates, contrasts) and `k4.py`
(logs; it reproduces F38's numbers for hints2 and hints2_share).

### F42. Telling receivers to use their teammates' notes changes nothing
- Success, three 4B models pooled, fully_connected, notes split (with decoys / without): talk 21.7 / 31.7%, told to
  share 36.7 / 45.0%, told to share and to use 31.7 / 40.8%. Use − share only: −5.0 [−12.5, +3.3] / −4.2 [−10.8,
  +3.3]; per model −5 to −12 except qwen3-4b without decoys (+8). Use − talk with no instruction +10.0 [+0.8, +19.2] /
  +9.2 [0.0, +19.2] (that is the share instruction's gain, F38). Still far below the same information in one head: −38.3
  [−48.3, −28.3] / −29.2 vs one agent holding both, −59.2 / −50.0 vs every agent holding both.
- From the logs (share → share and use, with decoys / without): a receiver that has just been told the intermediate's
  recipe by its holder plays it at its next action 9% → 10% / 16% → 14%; the target's recipe (when it can) 35% → 35% /
  23% → 17%; non-holders that ever try the intermediate's recipe 20% → 21% / 39% → 36%. Holders tell a little less
  (intermediate's recipe in the first message 63% → 57% / 82% → 79%).
- qwen3-8b: use − share −5.0 [−20.0, +10.0] with and without decoys.
- So the receiving failure of F38 is not a matter of trust: told outright that the recipes are true and to use them,
  the 4B models still play a teammate's recipe about one time in ten. Closes the open part of F38 for these models.

### F43. Qwen3-8B pools split notes through talk: the first setting where talk helps
- qwen3-8b, notes split, talk − silenced: fully_connected +27.5 [+12.5, +45.0] with decoys (20.0% → 47.5%), +15.0
  [0.0, +32.5] without; star +25.0 [+7.5, +42.5] and +27.5 [+10.0, +45.0]. For the 4B models these were 0.0 to +3.3
  (F37).
- With the share instruction it solves as often as one agent holding both recipes: 72.5% (decoys) and 65.0% vs 67.5%;
  share − talk +25.0 [+12.5, +37.5] and +27.5 [+12.5, +42.5]; share and use − one agent holding both 0.0 [−17.5,
  +17.5] and −7.5. Still below every agent holding both (87.5% silenced): −20.0 [−35.0, −2.5] and −27.5.
- Same targets, qwen3-8b − qwen3-4b: one agent holding both −7.5 [−25.0, +10.0], silenced team −2.5 [−17.5, +12.5],
  but talk +17.5 [+2.5, +32.5], talk with the share instruction +20.0 [0.0, +40.0] and +22.5 [+5.0, +40.0]. The bigger
  model does not play better alone; it gains only through communication.
- Why, from the logs (fully_connected, decoys / no decoys; the 4B models in brackets): without any instruction its
  holders name the target's recipe in their first message 57% / 60% [13% / 23%], the intermediate's 25% / 38% [13% /
  17%]; a receiver just told the intermediate's recipe plays it at its next action 40% / 51% [15% / 21%], the target's
  53% / 28% [37% / 20%]; non-holders try the target's recipe in 24% / 30% of cases [7% / 10%]; agents that make the
  target 1.65 / 1.90 of 6 [0.57 / 0.73]. Told to share, its holders always tell (100% of first messages) and 2.5–2.7
  agents per run make the target.
- Decoys: without − with, qwen3-8b, between −10.0 and +7.5, no interval excludes 0 (the 4B models lose ~10, F39).
- Caveats: one model and 40 targets; qwen3-8b ran in bfloat16 on L40 and qwen3-4b in float16 on rtx2080 (outcomes do
  not change with the precision, F23). Size or this model: **closed** by F46 (telling unprompted is Qwen's; a bigger
  Gemma pools once told to share) and confirmed on 80 targets by F47.
- Revised (2026-11-20): without the instruction the gain comes through the broadcast results, not the messages
  (results only +22.5, messages only +2.5, F59); with made-up names Qwen3-4B's talk pools nearly as much (+35 vs +45,
  F61), so the size effect is in using told recipes (share +35.0), much less in unprompted talk.

### F44. Agents remake an intermediate they already hold, and fully connected talk locks the team into it
- qwen3-8b, every agent holding both recipes: fully_connected talk − silenced −25.0 [−40.0, −10.0] (87.5% → 62.5%);
  star +10.0 [−2.5, +22.5] (95.0%, the best cell of the study). Repeat rate 0.34 → 0.51, copy events 0 → 2.2.
- In all 11 targets that talk lost, the team's 264 actions are all the intermediate's recipe, 198 of them repeats:
  every agent makes it in round 1, then remakes it for three rounds while the messages say "Let's make explosion
  first!". The prompt lists the intermediate in the agent's inventory (checked, rep 2 round 2); the answer still
  reasons "we need to create 'explosion' first".
- Actions that remake the intermediate after the agent already made it (every agent holding both, silenced → fully
  connected talk): qwen3-8b 60% → 80%, qwen3-4b 29% → 43%, gemma3-4b 17% → 48%, llama3.2-3b 51% → 52%; star 64% → 34%
  (qwen3-8b). With notes split and talk 28–69%.
- So the agents lose track of their own progress and re-execute the first step of the plan in their notes; talk that
  restates the plan ("first make X") makes it worse, while the star's hub moves its spokes on. This explains much of F40
  (talk hurts when everyone holds the notes) and of F34 (one agent holding both fails 30%).
- **Acted on**: `task.mark_made` lists the items an agent made apart from its inventory. It removes most of the loop
  for Qwen (qwen3-8b fully connected talk 62.5% → 92.5%), not for Gemma or Llama: **closed** by F48.

---

## Per-model breakdown of the pooled results (2026-11-08, no new runs)

Recomputed per model from the existing `runs.csv` files (main, followup, pilot, hints, hints2*) and `k4.py`'s log
counts, to replace pooled numbers in the report to the supervisor. 40 paired targets per model in main and followup,
95% bootstraps by target. Script: the session's scratchpad `permodel.py` (not kept; it only filters `runs.csv` by model
and uses `lib.boot`).

### F45. Several pooled results hide opposite or one-model effects
- **Team size is a Llama effect** (refines F25): silenced 6 − 3 agents, fully_connected: llama3.2-3b +15.0 [+5.0,
  +27.5], gemma3-4b +2.5, qwen3-4b 0.0 (same outcome on all 40 targets); star6 − star: +10.0, +2.5, 0.0. With talk
  llama keeps it in fully_connected (+17.5 [+7.5, +30.0]) and loses most in star (+5.0); qwen3-4b −7.5, gemma3-4b
  −2.5. So "talk erases the gain from a bigger team" holds for Qwen and Gemma, which have almost no gain to erase,
  and only in star for Llama.
- **Star talk is not neutral per model** (refines F18): main, talk − silenced: qwen3-4b +10.0 [+2.5, +20.0],
  gemma3-4b +5.0, qwen3-8b 0.0, llama3.2-3b −10.0 [−22.5, 0.0]; the pooled +1.2 averages opposite effects.
- **Herding is a Qwen trait** (refines F17): main, fully_connected with talk, blind adoption qwen3-4b 0.42, qwen3-8b
  0.45, gemma3-4b 0.15, llama3.2-3b 0.12; distinct paths silenced → talk gemma 0.72 → 0.55, qwen3-4b 0.53 → 0.40,
  qwen3-8b 0.53 → 0.45, llama 0.80 → 0.78. Yet the success loss is similar (−12.5, −12.5, −7.5, −5.0).
  Revised (2026-11-22, F64): silenced Qwen agents already repeat a teammate's failed pair as often (qwen3-8b 0.43,
  qwen3-4b 0.31): talk adds +3.7 and +10.9 (neither excludes 0). The blind adoption gap is Qwen agents agreeing
  (F55), not following; the distinct-paths drop stands.
- **Channels hurt different models** (refines F26): results only −12.5 llama, 0 qwen and gemma; messages only −10
  gemma, −5 qwen and llama.
- **The cold temperature sweep hurts only Llama** (refines F21): −12.5 [−22.5, −2.5]; others −2.5 to +2.5.
- **Against random agents** (refines F31), main, 6 silenced agents, depth 2: gemma3-4b 60%, llama3.2-3b 50%, qwen3-8b
  30%, qwen3-4b 25% (random 67%); depth 1: llama 100%, qwen3-4b 80%, gemma and qwen3-8b 75% (random 85%). One agent's
  repeat rate at depth 2: qwen 0.48–0.49, llama 0.46, gemma 0.21 (F30's 41% is their mean).
- **Telling and receiving differ by model** (refines F38, F42): share instruction, decoys, holder names the
  intermediate's recipe in its first message qwen3-4b 97%, gemma3-4b 62%, llama3.2-3b 30% (no decoys 97 / 100 / 47%);
  a receiver just told the intermediate's recipe plays it next 12% / 4% / 8% (no decoys 21 / 4 / 27%). Gemma tells
  but almost never uses what it hears. Decoys cost gemma +18 and llama +12 points silenced, qwen +2.
- Status: **closed** (descriptive). Report per-model numbers alongside pooled ones from now on; the pooled 4B
  averages are not a good summary of any single model.

## The 2026-11-07 grids: a second bigger model, 80 Qwen3-8B targets, the made line, mixed teams (2026-11-11)

Grids `hints2_12b` (600 distinct runs), `hints2_12b_share` (160), `hints2_8b` and `hints2_8b_share` extended to
targets 40–79 (+600, +160), `hints2_made` (1,600), `mixed` (160), `mixed_hints` (320), queued 2026-11-07 (gates
74395–74397, full jobs 74398–74405). All ended on their own: `unfinished.json` empty, every Slurm `.out` with
`0 failed runs`, `events.jsonl` = distinct `run_dir`, code `bd60792` clean (the first 40 Qwen3-8B targets: `d01c77a`,
one run with `dirty` unrecorded). Pairing checked: `hints2_made` has the same task and notes as hints2 / hints2_8b
in 1,600 of 1,600 runs, `mixed_hints` as hints2 in 320 of 320, `mixed` the same targets as main (its `meta.json`
only adds the `path` key). Gemma3-12B, Qwen3-8B and the mixed teams ran on L40 in bfloat16; `hints2_made` ran Qwen3-4B
and Llama on rtx2080 in float16 (F23). 95% bootstraps by target. Scripts: `docs/analysis/k5.py` (rates, contrasts),
`k6.py` (who tells, who uses, from the logs), `k7.py` (made line), `k8.py`, `k9.py` (mixed teams).

### F46. Gemma3-12B does not tell its notes unprompted, but told to share it pools them fully: F43 is partly size, partly Qwen
- gemma3-12b, notes split, talk − silenced: fully_connected +2.5 [−12.5, +20.0] with decoys (50.0% → 52.5%), +5.0
  [−5.0, +17.5] without (75.0% → 80.0%); star +5.0 and 0.0. Like the 4B models (F37), unlike qwen3-8b (F47).
- From the logs: without instruction its holders name a path recipe in their first message 0% (decoys) and 0–3% (no
  decoys) [qwen3-8b 29–64%]; 21–23 messages per run all the same.
- With the share instruction: holders name the intermediate's recipe first 97–100%, the target's 82–88%; a receiver
  just told the target's recipe plays it at its next action 92% / 73% (decoys / none; n = 83 / 113) [same targets
  and instruction: gemma3-4b 40% / 45% (n = 15 / 42), qwen3-4b 57% / 21%, llama3.2-3b 7% / 9%, qwen3-8b 69% / 30%],
  the intermediate's only 17% / 23% [gemma3-4b 4%, qwen3-8b 32–39%]. Success with decoys 52.5% →
  92.5%: share − talk **+40.0 [+25.0, +55.0]**, share − one agent holding both 0.0 [−12.5, +12.5] (87.5%); without
  decoys 80.0% → 82.5% (+2.5). The use instruction adds nothing (−5.0, +7.5).
- Better without talk too: same 40 targets, silenced split fully_connected with decoys gemma3-12b − gemma3-4b +20.0
  [+2.5, +37.5], − qwen3-8b +30.0 [+17.5, +45.0]; one agent holding both 87.5% vs 77.5% and 67.5%. With the share
  instruction − qwen3-8b +20.0 [+7.5, +35.0].
- Every agent holding both: talk − silenced fully_connected −10.0 [−20.0, −2.5] (100% → 90%), star −22.5 [−37.5,
  −10.0] (97.5% → 75.0%). It remakes the intermediate more than any model: 63% / 66% of actions (fully_connected
  silenced / talk), star 44% / 52%, one agent 61%. In the 9 star targets talk lost, the hub (which holds both) writes
  "Let's focus on getting 'explosion' next!" every round and the spokes remake it four times (rep 2).
- So F43's gain has two parts: *telling* unprompted is Qwen's (Gemma 4B and 12B do not); *using* what one is told
  is better in the bigger Gemma for the target's recipe (73–92% vs 40–45%), not for the intermediate's (17–23%),
  and its team still reaches one agent holding both. A bigger model pools once
  someone tells it to share. Caveat: one model per size and family, 40 targets.
- Status: **closes** F43's open question (size or Qwen: both, for different halves).

### F47. On 80 targets Qwen3-8B's gain from talk holds and is larger; so is its loss when everyone holds both
- Targets 40–79 alone, talk − silenced: split fully_connected +37.5 [+22.5, +52.5] (decoys), +35.0 [+17.5, +52.5]
  (none); star +15.0 [+2.5, +27.5], +15.0 [0.0, +30.0]; every agent holding both fully_connected **−52.5 [−67.5,
  −37.5]** (87.5% → 35.0%), star +17.5 [+5.0, +30.0] (80.0% → 97.5%).
- All 80: split fully_connected +32.5 [+22.5, +43.8] (22.5% → 55.0%) and +25.0 [+13.8, +36.2]; star +20.0 [+10.0,
  +31.2] and +21.2 [+10.0, +32.5]. With the share instruction 75.0% / 73.8% (share − talk +20.0 [+11.2, +28.7], +25.0
  [+15.0, +35.0]), one agent holding both 66.2%: share and use − one agent +6.2 [−6.2, +18.8], +2.5. Everyone holding
  both: fully_connected −38.8 [−50.0, −27.5] (87.5% → 48.8%), star +13.8 [+5.0, +22.5] (82.5% → 96.2%).
- Logs, 80 targets, without instruction: holders name the target's recipe first 54% / 64%, the intermediate's 29% /
  35%; told to share 94–100%.
- Status: **confirms** F43 and F44 with intervals about 30% narrower; the report's 40-target numbers stand.

### F48. Marking the items an agent made breaks the remake loop for Qwen, not for Gemma or Llama
- `task.mark_made` (an "Items you made (already in your inventory): ..." line), every agent holding both, made − not
  made, same targets: qwen3-8b fully_connected talk **+30.0 [+17.5, +45.0]** (62.5% → 92.5%; remake share 80% →
  41%), silenced +12.5 [+2.5, +25.0] (87.5% → 100%), star silenced +12.5, star talk +2.5 (95.0% → 97.5%), one agent
  +15.0 [+5.0, +27.5] (67.5% → 82.5%; remakes 57% → 33%). qwen3-4b fully_connected talk +10.0 [+2.5, +20.0] (remakes
  43% → 12%), other cells +0 to +2.5.
- gemma3-4b: remakes 48% → 37% (fully_connected talk), 29% → 37% (star talk); success unchanged (0 to +2.5).
  llama3.2-3b: remakes 51–55% → 44–49%; success −7.5 to +7.5, no interval excludes 0. The three 4B pooled: +0.8 to
  +3.3, none excludes 0.
- Talk − silenced with the line (everyone holds both): qwen3-8b fully_connected −7.5 [−15.0, 0.0] (was −25.0),
  qwen3-4b 0.0 (was −7.5), gemma3-4b −10.0 (was −10.0), llama3.2-3b −15.0 [−30.0, −2.5] (was −7.5).
- Notes split: no change (−7.5 to +5.0 for teams; one agent holding both +12.5 for qwen3-8b, +0 to +5 for the rest):
  there the problem is pooling, not the loop.
- So for Qwen the loop is an observation problem: told what they made, they move on, and most of F40's gap closes for
  qwen3-8b. Gemma and Llama keep remaking with the line in the prompt: for them it is not losing track of the
  inventory (Llama repeats any pair often, F45).
- Status: **closes** F44's open question. The line changes the task's observation; keep it off in comparisons with
  the earlier grids, and decide whether later grids use it.

### F49. Mixing model families adds no variety beyond the best family, but a mixed team herds less when it talks
- Silenced mixed teams (mix-qgl: two agents of each family in fully_connected, one each in star) solve what drawing
  independent agents from the single-model runs predicts: fully_connected depth 1 90.0% vs 97.0% expected, depth 2
  60.0% vs 58.4%; star 90.0% vs 93.3%, 50.0% vs 60.0%; notes split 27.5% vs 23.6%. And no more than the best single
  family: silenced fully_connected, both main settings, mixed − qwen3-4b +22.5 [+7.5, +37.5], − gemma3-4b +7.5
  [−5.0, +20.0], − llama3.2-3b 0.0 [−12.5, +15.0]; star +12.5, +2.5, 0.0. Variety *between* families does not beat
  Llama's variety within the family (F6's hypothesis: **not supported**).
- With talk, fully_connected (main settings pooled): mixed talk − silenced −2.5 [−12.5, +7.5] vs −12.5 (qwen3-4b,
  gemma3-4b) and −5.0 (llama); difference in differences +10 [−2, +22], +10 [−5, +28], +2: suggestive, no interval
  excludes 0. Herding measures with talk: blind adoption 0.20 (qwen3-4b 0.42, gemma 0.15, llama 0.12), distinct paths
  0.78 (0.40, 0.55, 0.78; mixed silenced 0.88), repeat rate 0.28 (0.44, 0.27, 0.32). Revised (2026-11-22, F64): with
  a silenced baseline the mixed team's blind adoption is 0.25 silenced → 0.20 talk (Qwen3-4B 0.31 → 0.42): the
  blind adoption gap is mostly how alike the agents are; distinct paths and repeats stand. A talking mixed team beats talking
  Qwen +32.5 [+17.5, +47.5] and Gemma +17.5 [+2.5, +32.5], ties Llama +2.5.
- Notes (mixed_hints vs hints2, decoys): every agent holding both, fully_connected talk − silenced 0.0 [−7.5, +7.5]
  (97.5% both; single models −7.5 to −10) although it remakes as often (35% → 43%); star −7.5. Notes split: fully
  connected +5.0 [−10.0, +20.0]; **star +17.5 [+7.5, +30.0]** (22.5% → 40.0%; single 4B models +10, 0, 0), with
  qwen3-4b always the hub. By which family holds the path recipes the cells have 8–20 runs: in fully_connected with
  talk 60% when Qwen holds the target's recipe vs 14% when Gemma does (n = 10, 14), in line with F46 (Gemma does not
  tell); too few to separate the star's gain by holder.
- Caveats: 20 targets per main setting, 40 for notes; one mix (no 8B or 12B member); the star's hub is always Qwen.
- Status: **open** for the talk effects (a larger run, or mixes with the hub rotated); **closed** for silenced teams.

---

## Review of 2026-11-11 (no new runs): corrections and new readings of the hints2 logs

From the critical review in `docs/REVIEW_2026-11-11.md`. Recomputed from `runs.csv` and `events.jsonl` of main,
followup, hints2, hints2_share, hints2_8b(_share) and hints2_12b(_share); every earlier headline number reproduced.
Fully connected, notes split, unless stated; "with / without decoys". Scripts were in the session's scratchpad (not
kept): they reuse `lib.boot` and `k4.py`'s `mentions` / holder logic, add an exact sign test on discordant pairs, and
read `llm_call` (every attempt), `msg_delivered` and `env_step`.

### F50. (review) The engine drops an agent's message when its action is refused, mostly the target-recipe holder's
- `engine.run_agent` sets `turn.message` only when an attempt parsed; `apply` returns on a no-op before publishing.
  The holder of the target's recipe often plays it before the intermediate exists ("not in your inventory"), fails
  its attempts, and the message written in those answers is never sent.
- Turns of that holder with no valid action whose discarded message named its recipe, against its published
  messages naming it. Share instruction: qwen3-4b 37 vs 89 / 24 vs 116 (29% / 17% dropped), gemma3-4b 31 vs 27 / 18
  vs 49 (53% / 27%), llama3.2-3b 4 vs 44 / 3 vs 45, qwen3-8b 35 vs 220 / 22 vs 237 (14% / 8%), gemma3-12b 1 vs 124 /
  3 vs 127. Without the instruction: qwen3-4b 16 vs 35 / 8 vs 47, qwen3-8b 13 vs 116 / 10 vs 118.
- Changes: F38's and F45's tell rates count published messages only, so they overstate what reached teammates for
  the 4B models; the loss is larger for smaller models, so it inflates the size contrast of F43 and F46.
- Status: **acted on**: `engine.publish_on_no_op`, `hints2_share_pub`; the drop costs little success (F58).

### F51. (review) The intermediate's recipe reaches teammates mostly through auto-shared results, and even those go unused by Gemma3-4B
- In fully connected teams every success is broadcast ("Other players' valid combinations"). Holder of the target's
  recipe when it first plays the intermediate's recipe, by what it had received (talk, no instruction, with decoys):
  qwen3-8b result only 14, result and message 17, message only 1, nothing 10; gemma3-12b result only 12, nothing 3
  (no message ever named it); qwen3-4b 7 / 5 / 0 / 1.
- Of target holders that received the intermediate's recipe by either channel, those that ever played it (both decoy
  settings): gemma3-4b 4 of 61 (7%), llama3.2-3b 22 of 59 (37%), qwen3-4b 22 of 48 (46%), gemma3-12b 24 of 51 (47%),
  qwen3-8b 61 of 94 (65%). Silenced, they guess it in 5–20% of runs (gemma3-12b without decoys 35%). Not corrected for recipes received in the last
  round.
- Changes: F43's "holders tell" explains the target's recipe, not the intermediate's; `k2.py`, `k4.py` and `k6.py`
  ignore the result channel. The use failure of F38/F42 holds for ground-truth results too, so it is not about
  trusting teammates. With the share instruction the solver is mostly the intermediate's holder (qwen3-4b 15 of 21,
  gemma3-12b 26 of 37 with decoys): the told target recipe is the one that gets used (as in F46).
- Status: **acted on**: `hints2_channels(_share)`; Qwen3-8B's unprompted gain is the results channel (F59).

### F52. (review) The split manipulation leaks: silenced teams solve through the intermediate's holder guessing the target's recipe
- Solver in silenced split teams (target's holder / intermediate's holder / non-holder), with decoys and without:
  gemma3-12b 3 / 14 / 3 of 20 and 7 / 20 / 3 of 30 (50% and 75% solved, silenced); gemma3-4b 1 / 9 / 2 and 2 / 14 /
  3; qwen3-4b 1 / 7 / 1 and 1 / 7 / 2; qwen3-8b 10 / 6 / 2 and 11 / 6 / 2 (of 80); llama3.2-3b 4 / 1 / 0 and 4 / 3 / 3.
- The intermediate's holder makes it from its note and finds the target's recipe without being told: the second
  note is partly in the models' knowledge of the game, more in the bigger Gemma. Random agents solve 0–2.5% (F37).
- Changes: gemma3-12b without decoys has no head-room (75% → 80% → 82.5%); in F43 and F46 size, family and recall of
  Little Alchemy 2 are confounded. Earlier numbers stand.
- Status: **acted on**: `renamed(_share)`; silenced split teams solve 0%, talk and share pool (F61).

### F53. (review) The remake loop echoes the prompt's example
- The prompt is rebuilt each turn without the agent's previous answer; the v2 example's answer is "I make 'robot'
  now and combine it with 'human' in the next round" (step 1 of a two-step plan). One qwen3-8b agent holding both
  recipes (hints2_8b, 80 targets): 92 of its 143 turns after it holds the intermediate remake it; 48 of those answers
  say "next round", 63 "first" / "need to create" (e.g. rep 35: the same combination and reasoning in rounds 2–4).
- Also seen in the prompts: the notes line says "only you were told them" when every agent holds both (false there);
  messages are listed without round numbers and results without deduplication (rep 2, round 3: the same valid
  combination ten times, round-1 messages still listed).
- Changes: F44, F47's −38.8 and F48 may be properties of this prompt. Not tested: no run varies the example.
- Status: **mostly rejected** by `hints2_ex2` (F60): the loop barely moves with the example; stamped / deduplicated
  lists (C5) not tested.

### F54. (review) Statistical notes on F16–F49
- Followup is not an independent replication of main: same 40 targets, 566 of 600 shared fully connected cells with
  the same outcome. F16 pooled is 1 vs 16 discordant pairs (exact p = 0.0003) on 16 distinct targets; per model 1/6,
  0/2, 0/5, 0/3 (p = 0.13, 0.50, 0.06, 0.25).
- Percentile bootstrap intervals that exclude 0 with few discordant pairs fail an exact sign test: qwen3-4b star
  +10.0 [+2.5, +20.0] is 4/0 (p = 0.13, F18/F45); llama share +10.0 [+2.5, +20.0] 4/0 (F38); gemma3-12b everyone
  holds both, fully connected −10.0 [−20.0, −2.5] 0/4 (F46). F40 per model: 2/5, 2/6, 0/3. The large effects hold:
  qwen3-8b +32.5 is 27/1, −38.8 is 1/32, star +13.8 is 13/2 (p = 0.007); gemma3-12b share +40.0 is 16/0, star −22.5
  is 0/9 (p = 0.004); qwen3-4b share +22.5 is 9/0.
- Silenced fully_connected3 is the first three agents of silenced fully_connected (same seeds and prompts: 0 targets
  where 3 solve and 6 do not, 7 the other way), so F25's "6 − 3" is ≥ 0 by construction.
- Star: only the hub has a message slot (1 writer per run), spokes cannot tell their notes; the hub holds a path
  recipe in 32 of 40 targets (53 of 80 for qwen3-8b). Star and fully connected also differ in personas and schedule.
- Share − everyone holding both, silenced (the team's ceiling): qwen3-8b −12.5 [−23.8, −1.2] / −13.8 [−26.2, −1.2];
  gemma3-12b −7.5 / −17.5 [−30.0, −7.5].
- Status: **closed** (descriptive). Report exact tests beside the bootstrap for per-model contrasts; treat F45, F49's
  talk effects and the per-model rows of F39/F40 as exploratory.

---

## Confidence and team size (2026-11-12, no new runs; the tutor's hypothesis)

The tutor's idea: a model that gives the right answer one time in three gains from a bigger team, because one of
six agents finds it; a model that is right or wrong "with confidence" gains little, whether it has 3, 6 or 12
agents. The six agents of a silenced team all get the same first-round prompt, so their six first answers sample
the model's answer distribution, with no confidence logging needed. Source: fully_connected all_independent of
followup (qwen3-4b, gemma3-4b, llama3.2-3b) and main (qwen3-8b), 20 targets per setting. Script:
`docs/analysis/k10.py` (part 1).

### F55. Agents of Qwen and Gemma answer alike (right or wrong together); Llama's agents disagree, which is why only Llama gains from a bigger team
- Depth 1, 3 distractors, first answers of the six agents: share of agents playing the most common pair qwen3-4b
  0.86, gemma3-4b 0.90, qwen3-8b 0.91, llama3.2-3b **0.56**; distinct pairs among six 1.4, 1.4, 1.2, **3.0**. Targets
  where all six are right / all six wrong / mixed: qwen3-4b 7 / 7 / 6, gemma3-4b 2 / 14 / 4, qwen3-8b 10 / 7 / 3,
  llama3.2-3b 1 / 2 / **16** (of 19; one target has fewer than six first actions).
- So the per-agent solve rate varies within a target only for Llama. All four models solve about the same share
  per agent (0.67–0.70), but the team: llama3.2-3b **1.00**, qwen3-4b 0.80, gemma3-4b 0.75, qwen3-8b 0.75. The
  per-target rates predict for 1 / 3 / 6 / 12 independent agents: llama 0.67 / 0.90 / 0.97 / 0.99, qwen3-4b 0.69 /
  0.75 / 0.78 / 0.79, gemma3-4b 0.68 / 0.73 / 0.75 / 0.75, qwen3-8b 0.70 / 0.74 / 0.75 / 0.75.
- Depth 2, 0 distractors: modal share qwen3-4b 0.98, qwen3-8b 0.95, gemma3-4b 0.83, llama3.2-3b 0.80; team − agent
  rate +1, +5, +12, **+28** points.
- This explains F45's "team size is a Llama effect" (6 − 3 silenced agents: llama +15.0, gemma +2.5, qwen 0.0) and
  F6/F30 (Qwen agents are near-copies). It is agreement between samples, a behavioural measure of confidence; a
  model's token probabilities are the direct one (`engine.log_confidence`, `scripts/rescore.py`, 2026-11-12). The
  per-target rate comes from the same six agents, so the "predicted" column only restates the heterogeneity; the
  12-agent grid (`size12`) tests it out of sample.
- Status: **closed** by F57: 6 → 12 adds 0 to +5 points; token probability tracks agreement, not correctness.
- Extended (2026-12-13, F87): on logic puzzles too: Gemma's agents disagree there and its silenced team gains as the
  per-puzzle rates predict (gap seen / predicted 41.7 / 35.3, 22.1 / 21.6); the agreeing Qwens gain 0–5 points.

---

## The review's and the tutor's grids: `runs/hints2_share_pub`, `hints2_channels(_share)`, `hints2_ex2`, `renamed(_share)`, `chain`, `chain_hints`, `size12`, `confidence_check`, `runs_confidence` (run 2026-11-12 →, analysed 2026-11-20)

All ten grids complete: events = distinct runs = rows of `runs.csv` (240, 160, 80, 480, 960, 160, 320, 320, 120, 4),
`unfinished.json` `[]`, every shard log `0 failed runs`. Runs record a clean checkout: `076fb11` for everything
submitted or started after the pull, `e7ff8e3` for the review grids' rtx2080 blocks (80 + 120 + 240 + 40 runs; only
`engine.log_confidence` differs, off there). Rescore (`scripts/rescore.py`, jobs 74712–74715, test 74700):
qwen3-4b 1,440, llama3.2-3b 1,440, gemma3-4b 1,440, qwen3-8b 1,560 runs of followup, main, hints2 and hints2_8b,
downloaded to `run_confidence/`. All on hints2's targets 0–39 or main's 40 targets, so every contrast is paired by
target. Scripts: `docs/analysis/k10.py` (parts 4–5 added), `k11.py`, `k12.py` (new). "x/y" after a contrast is the
exact sign test's discordant pairs (F54).

### F56. Logging confidence changes nothing that is sampled, and the rescored probabilities match the sampled ones
- `confidence_check` (gemma3-4b, fully connected, depth 1, replicates 0–1, base and all_independent): every answer
  text, environment step and message identical to main's and followup's runs (4 of 4 runs, 54 calls).
- Those same runs were rescored from followup: P(combination) sampled vs rescored r = 0.996, mean |difference| 0.013
  (largest 0.08; the answer is retokenized). The rescore can stand in for logging on the earlier grids.
- Status: **closed**.

### F57. A 12-agent team adds nothing over 6 for Qwen and Gemma; token confidence tracks agreement, not correctness
- `size12` (12 silenced agents, main's 40 targets). Agents 1–6 replay followup's six agents exactly (Qwen and Gemma
  240 of 240 action sequences, Llama 219 of 240), so 12 − 6 is what agents 7–12 add (≥ 0 almost by construction).
  12 − 6: qwen3-4b +0.0 (52.5% both, 0/0), gemma3-4b +2.5 [+0.0, +7.5] (1/0), llama3.2-3b +5.0 [+0.0, +12.5] (2/0).
  12 − 3: qwen3-4b 0.0, gemma3-4b +5.0 (2/0), llama3.2-3b **+20.0 [+7.5, +32.5]** (8/0, p = 0.008).
- F55's prediction from the first six agents' per-target rates holds out of sample: 12 agents predicted / seen,
  depth 1: qwen3-4b 0.79 / 0.80, gemma3-4b 0.75 / 0.80, llama 0.99 / 1.00; depth 2: 0.21 / 0.25, 0.59 / 0.60,
  0.50 / 0.60.
- Token probability of the first combination (12 agents' first answers, logged): right vs wrong qwen3-4b 0.78 / 0.84
  (AUROC 0.44), gemma3-4b 0.79 / 0.76 (0.53), llama3.2-3b 0.47 / 0.34 (0.64). The same on the rescored followup / main
  first answers (qwen3-8b 0.64 / 0.69). The models are as sure, or surer, when wrong: confidence does not say whether
  the pair is right.
- But per target it tracks how much the agents agree (Spearman, P vs modal share of the 12 first pairs): qwen3-4b
  +0.49, gemma3-4b +0.85, llama3.2-3b +0.85; P vs share of agents right −0.08, +0.11, +0.33.
- And the targets where the model is unsure are the ones a big team helps (12 agents − one agent, by median P):
  gemma3-4b unsure +20.0 / sure +5.0 points, llama3.2-3b +50.0 / +31.6, qwen3-4b +0.0 / +5.0 (its "unsure" half still
  has modal share 0.86). n = 18–20 targets per half: descriptive.
- Changes: confirms the tutor's hypothesis in its behavioural form (F55): a team gains in proportion to how much
  its agents disagree, and the model's own token probability measures that disagreement (low P → varied samples →
  gain from more agents), not its accuracy. More agents cannot help a model that is confidently wrong. Closes F55.
- Status: **closed**.
- Extended (2026-12-13, F92): on 120 targets token confidence again separates nothing (AUROC 0.43 qwen3-4b, 0.55
  llama, 0.51 qwen3-8b), and stability under random steering adds nothing to agreement.

### F58. Publishing the messages of refused turns lets the target's recipe reach everyone, but adds little success
- `hints2_share_pub` (share instruction + `engine.publish_on_no_op`) − `hints2_share` / `hints2_8b_share` (targets
  0–39), with / without decoys: qwen3-4b +2.5 (2/1) / 0.0, gemma3-4b **+7.5 [+0.0, +17.5]** (3/0, p = 0.25) / +2.5
  (1/0), qwen3-8b +2.5 (1/0) / 0.0.
- From the logs, holder of the target's recipe names it in a published message (share of runs) and receivers told
  (of 5), with decoys: qwen3-4b 0.80 → 0.97, 3.98 → 4.88; gemma3-4b 0.45 → 0.65, 2.10 → 3.20; qwen3-8b 0.97 → 1.00,
  4.88 → 5.00. A told receiver that can play the recipe plays it next: qwen3-4b 0.55 → 0.49, gemma3-4b 0.22 → 0.33,
  qwen3-8b 0.65 → 0.64.
- Changes: F50's dropped messages were real, but the 4B models' gap is in using what is told, not in telling: F38 and
  F42 stand, and F43 / F46's size contrast is not an artefact of the drop. Share + pub stays far below everyone
  holding both, silenced: qwen3-4b −35.0 (1/15), gemma3-4b −50.0 (2/22), qwen3-8b −12.5 (3/8).
- Status: **closed** (F50 acted on).

### F59. Qwen3-8B's unprompted gain from talk comes through the shared results, not the messages
- `hints2_channels` (split, decoys, targets 0–39) against hints2_8b / hints2_12b's silenced (all_independent) and
  fully connected (both channels) runs. Success: silenced / results only / messages only / both:
  qwen3-8b 20.0 / **42.5** / 22.5 / 47.5; gemma3-12b 50.0 / 60.0 / 50.0 / 52.5.
- qwen3-8b: results only − silenced **+22.5 [+7.5, +37.5]** (10/1, p = 0.012), messages only − silenced +2.5 (6/5),
  both − results only +5.0 (5/3), both − messages only +25.0 (10/0, p = 0.002). gemma3-12b: results only +10.0
  (7/3, p = 0.34), messages only 0.0.
- How: with results only, the solver is the target's holder in 16 of 17 runs: the intermediate's holder makes it,
  the result is broadcast ("Other players' valid combinations"), the target's holder plays its note. With messages
  only, qwen3-8b holders name the target recipe in 65% of runs and reach 3.1 of 5 receivers, but a told receiver plays
  it next only 10% of the time (it lacks the intermediate); gemma3-12b holders name it in 7% of runs.
- With the share instruction, messages alone carry most of it (`hints2_channels_share`): messages only + share −
  messages only: qwen3-8b +37.5 (17/2), gemma3-12b +35.0 (15/1); against both channels + share −12.5 (3/8) and −7.5
  (2/5). The solver is then mostly the intermediate's holder (qwen3-8b 11 of 24, gemma3-12b 23 of 34).
- Changes: F43's "pools split notes through talk" is, without the instruction, pooling through the broadcast of
  results: the target's holder acts on a teammate's made intermediate. Messages pool only when agents are told to
  share (F38, F46). F51's reading confirmed and quantified.
- Status: **closed** (F51 acted on).

### F60. An example that plays step 2 helps Qwen3-8B's talking team, but the remake loop stays: it is not the example
- `hints2_ex2` (prompts v3), everyone holds both, v3 − v2 (paired by target): qwen3-8b talk **+17.5 [+5.0, +32.5]**
  (8/1, p = 0.04), silenced +7.5 (3/0), one agent +10.0 (4/0); gemma3-4b +5.0 / +2.5 / +7.5; llama3.2-3b +2.5 /
  −5.0 / −2.5; gemma3-12b +5.0 / −2.5 / **−12.5** (0/5, p = 0.06).
- qwen3-8b talk − silenced: v2 −25.0 (1/11), v3 −15.0 (1/7, p = 0.07): smaller but still a loss.
- Remake share (actions remaking an intermediate already held, k7.py) v2 → v3: qwen3-8b talk 80% → 75%, silenced
  60% → 55%, one agent 57% → 54%; gemma3-12b 66% → 62%, 63% → 72%, 61% → 72%; llama 52% → 47%; only gemma3-4b's
  silenced and single agents drop (17% → 2%, 17% → 0%), where its success was already 92.5%.
- Changes: F53's hypothesis is mostly rejected: the loop barely moves with the example, while the "Items you made"
  line halves it (F48: 80% → 41%). The agents do not see that they hold the intermediate; it is state tracking, not
  copying the example. F62 points the same way.
- Status: **closed**. `mark_made` (F48) is the fix; use it in new grids.

### F61. With made-up names the leak is gone, and talk pools split notes: Qwen most, Gemma3-4B not at all
- `renamed` / `renamed_share` (made-up names, prompts v2r, publish_on_no_op; hints2's targets and notes). Silenced
  split teams solve **0 of 40 for every model** (with real names 20–50%, F52), as random agents do (F37).
- Split, success: talk / share instruction / one agent holding both / everyone holds both, silenced:
  qwen3-4b 35.0 / 57.5 / 42.5 / 60.0; gemma3-4b 7.5 / 7.5 / 57.5 / 92.5; qwen3-8b 45.0 / **92.5** / 37.5 / 60.0;
  gemma3-12b 17.5 / **87.5** / 75.0 / 97.5.
- Talk − silenced: qwen3-4b **+35.0** (14/0), qwen3-8b **+45.0** (18/0), gemma3-12b +17.5 (7/0, p = 0.016),
  gemma3-4b +7.5 (3/0). Share − talk: qwen3-4b +22.5 (12/3), qwen3-8b +47.5 (19/0), gemma3-12b +70.0 (28/0),
  gemma3-4b 0.0. qwen3-8b's shared split team beats one agent holding both (+55.0, 22/0) and everyone holding both,
  silenced (+32.5, 16/3).
- Against real names, paired by target: talk qwen3-4b +5.0, qwen3-8b −2.5, gemma3-4b −15.0, gemma3-12b **−35.0**
  (1/15); share qwen3-4b +5.0, qwen3-8b +20.0 (10/2), gemma3-4b −27.5 (2/13), gemma3-12b −5.0. So Qwen's talk solves
  with real names were pooling (they survive renaming), and its talk gain was hidden by the silenced teams' guessing;
  Gemma3-12B's were mostly guesses (its talking team falls with its silenced one).
- Who solves: talk, the target's holder (qwen3-4b 13 of 14, qwen3-8b 17 of 18, gemma3-12b 7 of 7: it got the
  intermediate through the results, F59); share, the intermediate's holder (qwen3-8b 20 of 37, gemma3-12b 31 of 35).
  Holders name the target recipe unprompted in 38% (qwen3-4b), 57% (qwen3-8b), 3% (gemma3-12b), 0% (gemma3-4b) of
  runs; with the instruction 97–100%, except gemma3-4b 30%, whose told receivers play it 17% of the time (gemma3-12b
  79%, qwen3-8b 62%).
- Size within a family, renamed: qwen3-8b − qwen3-4b talk +10.0 (11/7, p = 0.48), share **+35.0** (15/1);
  gemma3-12b − gemma3-4b talk +10.0 (7/3), share **+80.0** (32/0). With real names the Qwen talk gap was +17.5.
- Changes: the cleanest result of the project: when the knowledge cannot be guessed, communication is the only way to
  solve, and it works: unprompted through results and Qwen's messages, fully once agents are told to share, given a
  big enough model. F33's "talk does not pool" was the 4B models with real names, where guessing hid it; F43's
  size effect holds for using told recipes (share), much less for unprompted talk (Qwen 4B pools too).
- Status: **open**: renamed with `mark_made` (F62; done, F65, F66), and gemma3-4b's failure to tell under the
  instruction (F67). Being tested (2026-11-22): `renamed_made` / `renamed_made_share` add the made line and one agent holding both notes with
  the team's token budget (is qwen3-8b's 92.5% vs 37.5% more than compute?); `scripts/counterfactual.py` scores
  whether a told recipe moves the receiver (gemma3-4b's use failure).

### F62. Without real names Qwen's remake loop gets much worse: it does not recognise the item it made
- One agent holding both recipes, split notes, renamed − real names: qwen3-4b −32.5 (5/18), qwen3-8b −30.0 (4/16),
  gemma3-4b −20.0, gemma3-12b −12.5. Everyone holds both, silenced: qwen3-4b −30.0 (2/14), qwen3-8b −27.5 (4/15);
  talking qwen3-8b **−47.5** (2/21), 15.0% (talk − silenced −45.0, 0/18).
- What the single agent plays (share of its actions, renamed / real names): qwen3-8b remakes the intermediate 59% /
  32%, plays the target recipe 11% / 25%; qwen3-4b 47% / 12%, 14% / 30%. Its first action is the intermediate's
  recipe in 39 of 40 runs: it starts right and then cannot move on. Everyone-holds-both talk, qwen3-8b: 96% of
  actions after holding the intermediate remake it.
- In k7.py's measure (actions after the agent holds the intermediate), one agent, real → made-up names: qwen3-8b
  56% → 85%, qwen3-4b 29% → 77%, gemma3-12b 61% → 57%, gemma3-4b 16% → 19%. The loop worsens for Qwen only; Gemma's
  one-agent loss with renaming comes from elsewhere.
- Changes: with "small" in the inventory a Qwen agent can see that "alchemist + small" is now playable; "zonut"
  carries no such cue. The loop is a failure to match the made item to the next note (F44, F60), which names partly hide. The
  renamed grids' everyone-holds-both and one-agent cells are a lower bound on what the notes allow.
- Status: **closed** (2026-11-26, F65): with `mark_made` on the renamed grid Qwen's single agents gain 15–27.5 points
  and qwen3-8b's everyone-holds-both talking team 75.

### F63. A relay chain beats the parallel fully connected team only by talking less; sequential turns do not help
- `chain` (main's 40 targets, base) against followup / main's fully connected parallel team and its silenced twin.
  chain6 (each agent hears only the one before it) − parallel: gemma3-4b +15.0 (6/0, p = 0.03), qwen3-4b +12.5 (5/0),
  qwen3-8b +10.0 (4/0), llama +7.5 (5/2); pooled **+11.2 [+5.0, +18.1]** (20/2, p = 0.0001). chain6 − silenced:
  pooled +1.2 (8/6): the chain only gives back what fully connected talk costs (F16).
- It herds less (copy events per run 1.0 vs 2.2 gemma3-4b, 0.3 vs 1.3 qwen3-4b; blind adoption 0.27 vs 0.40 qwen3-4b)
  and spends 20–30% fewer tokens. **Revised (2026-11-22, F64)**: the logged copies count only items the one agent a
  chain agent hears found first; against every teammate, chain6 copies as much as parallel talk or more (gemma3-4b
  2.77 vs 2.25, llama 2.50 vs 3.48, qwen3-4b 0.93 vs 1.30, qwen3-8b 0.60 vs 0.82; silenced 1.40, 2.33, 0.93, 0.70).
  "Herds less" is not shown by these measures; the success and token results stand.
- Sequential (fully connected, agent k sees agents 0..k−1 of the same round) − parallel: pooled +2.5 (11/7); −
  silenced: pooled **−7.5 [−13.8, −1.9]** (4/16, p = 0.012). Qwen's agents already play the same first pair in parallel
  (agents 1–5 playing agent_00's: 0.88–0.89 parallel, 0.93–0.95 sequential); Gemma's drop (0.75 → 0.47); solve rate by
  turn position is flat (later agents do not solve more).
- Hints2 cells, sequential − parallel: split pooled −0.6 (17/18; llama +15.0, 6/0; qwen3-8b −17.5, 3/10, p = 0.09);
  everyone holds both pooled −4.4, qwen3-8b **−22.5** (0/9) and − silenced −47.5 (0/19): seeing this round's
  "first make X" amplifies the remake lock (F44; repeat rate 0.64 vs 0.51).
- Changes: the order of turns does not create a useful cascade: these agents mostly agree already (F55), and seeing
  more of the others makes them herd. Less contact (chain, star F18) is what avoids the loss; nothing here beats
  silenced agents on the main task.
- Status: **closed**.

---

## Literature check (2026-11-22, no new runs)

The 17 papers the deep-research review (`docs/Communication in LLM-Based Multi-Agent Systems_ ...md`) left unverified
were read (`docs/downloaded_papers/`, notes in `docs/LITERATURE_2026-11-22.md`). Two of them (ICR, arXiv 2610.01042;
"Not All Flips Are Conformity", 2606.00820) measure peer influence against a matched no-message control, because
agents change and agree without peers too. Applied to our herding measures, that check gives F64.

### F64. Most of what the adoption and copy measures counted as herding happens without talk
- `adoption_rate_result`, `blind_adoption_rate` and `copy_events` (`framework/tasks/wordcraft/metrics.py`) count only
  what an agent received, so a silenced team has none by construction, and every comparison so far set talk against 0.
  Baseline: give the silenced team the inbox fully connected would have delivered (each teammate's action of the
  previous round) and count copies against every teammate. On talking runs this reproduces the logged values exactly
  (main and followup, every model), so talk − silenced is what talk adds. Script: `docs/analysis/k13.py`.
- main, fully connected, silenced → talk (bootstrap by target): result adoption pooled 65.2% → 81.6%, **+16.4
  [+10.8, +21.9]** (gemma3-4b +25.4, qwen3-4b +18.1, qwen3-8b +15.6, llama3.2-3b +7.0); blind adoption 26.3% → 27.1%,
  **+0.8 [−2.6, +4.4]** (qwen3-4b +10.9 [−0.8, +24.6], qwen3-8b +3.7, gemma3-4b +2.3, llama3.2-3b **−10.6 [−18.4,
  −3.8]**); copy events 1.31 → 1.77, **+0.46 [+0.14, +0.81]** (llama +1.15, gemma +0.85, qwen3-8b +0.12, qwen3-4b
  −0.28). followup the same (Gemma's runs are main's, F23): result adoption +17.0, blind +1.9, copies +0.79.
- mixed teams (F49): blind adoption 25.0% silenced → 20.2% talk (−4.8 [−12.2, +3.2]); result adoption +22.6.
- By channel (followup, pooled over the three 4B models; "blind" = playing a pair a teammate played and failed in
  the previous round): results only, copies **+1.07 [+0.68, +1.45]** (llama +1.35, gemma +1.38, qwen3-4b +0.50),
  blind −4.9 [−9.3, −0.9] (seeing the failures, agents avoid them); messages only, blind **+9.1 [+4.3, +14.4]**
  (qwen3-4b +16.7 [+5.4, +29.5], gemma +8.3, llama +3.8), copies −0.07. So the two channels act in opposite
  ways: shared results make agents make what teammates made, messages make them retry teammates' suggestions even
  when those failed (F26's repeat rate), and with both channels the failures shown cancel the second effect in
  this measure. Llama's loss with results only (F26, F45) comes with copying, but Gemma copies as much without
  losing.
- chain6 (F63): its logged copies count only what the one agent it hears found first. Against every teammate it
  copies as much as the parallel talking team or more: gemma3-4b 2.77 vs 2.25, llama 2.50 vs 3.48, qwen3-4b 0.93 vs
  1.30, qwen3-8b 0.60 vs 0.82 (silenced 1.40, 2.33, 0.93, 0.70).
- So "blind adoption" (repeating a pair a teammate reported failing) is mostly agents that would play it anyway: Qwen's
  agents are near-copies (F55), so they hit the same failed pairs without being told. Talk does make agents play
  teammates' results (+16) and find items after teammates (+0.5 per run), Gemma and Llama most.
- What stands: F16 (the success loss), and the measures recorded in both conditions (distinct paths, divergence,
  repeat rate, F17, F45, F49). What changes: F45's "herding is a Qwen trait" by blind adoption (a Qwen trait of
  agreeing, not following), F49's "mixed teams follow blindly less" (their agents agree less), F63's "the chain herds
  less" (copies cannot show it), and the report's "Seguiti alla cieca" column and text (report_v2.typ: the table of
  section "Esperimento principale" and its bullet, line 128; "Squadre miste", line 316; "Turni in sequenza e catena",
  line 420).
- Status: **open**. Report talk − silenced with the would-be inbox from now on; a fix in `metrics.py` (log the
  baseline for silenced runs) would make it standard. Whether the herding comes from the messages' content or their
  presence was scored on main's logs: content (F67, 2026-11-26). The report v2 is corrected (2026-11-22: its main table's
  last column, the passages above, a new section with the table by model and channel, `make_data_v2.py` key
  `adopt`).

---

## Renamed items with the made line and a token-matched agent: `runs/renamed_made`, `runs/renamed_made_share`; counterfactual scoring: `runs_counterfactual` (run 2026-11-22 →, analysed 2026-11-26)

Both grids complete: events = distinct runs = rows of `runs.csv` (1,280, 320), `unfinished.json` `[]`, every shard
log `0 failed runs`, every run on a clean `e8693bc`. The team runs have renamed's / renamed_share's task, notes and
made-up names run by run (1,120 of 1,120 checked), so every contrast is paired by target with F61 / F62.
`one_vs_multi_token` is one agent holding both path notes with the token budget the team's run spent (the talk team
in renamed_made, the share team in renamed_made_share), shown the tokens left. Counterfactual scores (jobs
76545–76551, `run_counterfactual/`): main fully connected (qwen3-4b, llama3.2-3b, gemma3-4b, qwen3-8b), renamed and
renamed_share fully connected (qwen3-4b, gemma3-4b, qwen3-8b, gemma3-12b), followup depth 1 for llama, base only.
Scripts: `docs/analysis/k14.py` (the grids), `k15.py` (the scores).

### F65. With the made line, renamed teams where everyone holds both recover; the talk loss there was the loop
- Made − not made, renamed items, everyone holds both: qwen3-8b talk 15.0 → 90.0, **+75.0 [+60.0, +87.5]** (30/0),
  silenced 60.0 → 97.5 (+37.5, 15/0), one agent 27.5 → 50.0 (+22.5, 9/0); qwen3-4b talk 72.5 → 100 (+27.5, 11/0),
  silenced 60.0 → 95.0 (+35.0, 14/0), one agent +27.5 (12/1); gemma3-12b one agent 70.0 → 95.0 (+25.0, 12/2), teams
  already 95–97.5%; gemma3-4b −7.5 to +5.0 (no change).
- Remake share (k12.py's measure), everyone holds both, talk: qwen3-8b 96% → 57%, qwen3-4b 76% → 24%, gemma3-12b
  46% → 22%; gemma3-4b 43% → 34%, its silenced and single agents remake more (24% → 34%, 18% → 32%).
- Everyone holds both, talk − silenced with the line: qwen3-8b −7.5 (1/4; without it −45.0, 0/18), qwen3-4b +5.0,
  gemma3-4b −5.0, gemma3-12b 0. With made-up names the fully connected talk loss when everyone holds the notes (F44,
  F62) was almost all the loop.
- One agent holding both, split notes: qwen3-4b 42.5 → 65.0 (+22.5, 11/2), qwen3-8b 37.5 → 52.5 (+15.0, 6/0),
  gemma3-12b 75.0 → 92.5 (+17.5, 8/1), gemma3-4b 57.5 → 50.0. Unlike real names (F48), Gemma3-12B's single agent
  gains too; Qwen's single agent stays at 50–65%: the line halves its loop but does not end it (F66).
- Split teams: silenced 0–2.5% still (no leak); talk qwen3-8b 45.0 → 45.0 (4/4), gemma3-12b 17.5 → 12.5, gemma3-4b
  7.5 → 2.5, qwen3-4b **35.0 → 17.5 (0/7, p = 0.016)**. Qwen3-4B's drop is not the loop: in 5 of the 7 lost runs the
  target's holder never makes the intermediate (15 → 10 runs where it does); round 0 is identical, and agents almost
  never play the off-path items the line lists (0% of actions). Unexplained; one of ~24 contrasts here, so it may be
  chance. Logs (2026-12-05): it is not the loop. After a teammate's result shows the intermediate, the target's
  holder copies its recipe a little less (12 vs 15 plays in 40 runs) and plays the target recipe less (7 vs 13), and
  spends far more actions on off-path pairs of starting items (41 vs 23). A description, not a cause.
- Changes: F62 confirmed: the renamed collapse of Qwen's single agents and of the everyone-holds-both teams was the
  remake loop, and the line fixes most of it. The cleanest picture of communication is now renamed + made line:
  split teams silenced 0%, talk 2.5–45%, share 2.5–97.5%, everyone holds both 87.5–100%.
- Status: **closed**. Use `rename` + `mark_made` as the defaults of new grids (they cost nothing and remove the two
  confounds, guessing and the loop).

### F66. Qwen3-8B's pooled team is not compute: a single agent with the team's tokens loops on the intermediate
- Split notes, share instruction, with the made line (renamed_made_share): qwen3-8b **97.5%**, qwen3-4b 85.0%,
  gemma3-12b 85.0%, gemma3-4b 2.5%. Against renamed_share (no line): qwen3-8b +5.0 (2/0), qwen3-4b **+27.5
  [+15.0, +42.5]** (11/0), gemma3-12b −2.5, gemma3-4b −5.0. Told receivers play the told target recipe: qwen3-8b
  62% → 96%, qwen3-4b 35% → 55%, gemma3-12b 79% → 81%, gemma3-4b 17% → 5% (19 chances); holders name it 97.5–100%,
  gemma3-4b 30% → 45%.
- The token-matched single agent (both notes, the share team's tokens): qwen3-8b 55.0, qwen3-4b 60.0, gemma3-12b
  92.5, gemma3-4b 70.0. Share team − token-matched agent: qwen3-8b **+42.5 [+27.5, +60.0]** (18/1, p = 0.0001),
  qwen3-4b +25.0 [+7.5, +42.5] (13/3), gemma3-12b −7.5 (3/6), gemma3-4b −67.5 (0/27). Share team − one agent with 4
  steps: qwen3-8b +45.0 (18/0), qwen3-4b +20.0 (12/4), gemma3-12b −7.5. Share team − everyone holds both, silenced:
  qwen3-8b 0 (1/1), qwen3-4b −10.0, gemma3-12b −15.0 (0/6).
- Token-matched − one agent: qwen3-8b +2.5, qwen3-4b −5.0, gemma3-12b 0, gemma3-4b **+20.0** (8/0). Why the budget
  adds nothing for Qwen: all its solves come by step 4 (median step 2), and every unsolved run plays the
  intermediate's recipe for the rest of the budget (1.0 distinct pairs over 43–66 steps, qwen3-8b 18 of 18 runs,
  qwen3-4b 15 of 16), with the made line saying it holds the item ("Since 'zonut' is already in the inventory,
  combining 'vidob' and 'defeseg' is a direct way to ensure we have the necessary intermediate item"). A lone agent's
  prompt does not change when it repeats (only the token count), so the loop is a fixed point; Gemma3-4B varies more
  (2.6 distinct pairs) and gains from the extra steps. The token-matched agent spends 14–45% of the team's tokens:
  it ends by solving early or loops until the budget runs out.
- Changes: F61's main result stands at equal compute: Qwen3-8B's team that pools split notes beats one agent holding
  all of them with the same tokens by 42.5 points, and matches a silenced team where everyone holds them. Part of
  that is the team breaking a single agent's loop (teammates' messages change the prompt), not only the pooling.
  Gemma3-12B, whose single agent does not loop once told what it made, gains nothing from a team.
- Status: **open**: gemma3-4b's failure to tell and to use (F67), and whether a single agent with a varied prompt
  (e.g. shuffled inventory) escapes the loop as a team does.
- Extended (2026-12-13, F89, F90): Qwen3-8B's pooling does not carry to logic puzzles: with the share instruction
  it solves 32.5% (Qwen3-4B 95%), keeps a told clue in 46% of its answers and calls its own clue "the only clue" in
  56% of its later turns.

### F67. A told recipe moves the receiver that can use it, and messages pull through their content, not presence
- Scores: log P of answering "Combination: 'a' and 'b'" (both orders) for candidate pairs, under the logged prompt
  and edited ones (no messages, one message dropped, another target's messages, no results). Validation against
  rescore.py's `combo_logprob` for the same calls (F56): gemma3-4b median 0.00 (IQR −0.00, +0.02), qwen3-4b −0.00
  (−0.12, +0.10), **llama3.2-3b −6.60** (−7.20, −6.00), **qwen3-8b −0.07 (−1.50, 0.00)**. The cut at the closing
  quote is right when the model writes "'  \n" (quote token, then spaces): qwen3-4b 87–95% of answers; Llama always
  writes "'\n", one token, and Qwen3-8B does in 43–66% of answers, so their scores miss that ending. Llama and Qwen3-8B
  are left out below until rescored. The fix in `0df47e7` (always score "'\n") would have broken Qwen3-4B;
  `answers()` now sums both endings where they tokenize apart (2026-11-26). A second check: with the share
  instruction gemma3-12b's average P of the told target recipe is 82.6% and it plays it in 80.5% of those turns.
- Renamed + share, split: the target recipe named in a message to an agent holding the intermediate. P with the
  message / without that message / without any message: gemma3-12b **82.6 / 52.2 / 28.4%** (77 turns; played
  80.5%), qwen3-4b 26.8 / 17.1 / 8.4% (82; played 36.6%), gemma3-4b 26.5 / 20.5 / 10.0% (**10 turns** in 40 runs;
  played 30%). The intermediate's recipe named to the target recipe's holder moves no model: gemma3-4b 2.0 / 2.0 /
  1.9% (49), gemma3-12b 6.9 / 11.4 / 6.2% (93), qwen3-4b 2.4 / 1.9 / 1.5% (111). So the pooling that works runs one
  way: the agent that already made the intermediate plays the target recipe it is told, and the one that would need
  two steps does not start them.
- Gemma3-4B's use failure (F45, F61) is upstream of reading: when one of its agents could play a told target recipe,
  the message moves it as much as Qwen3-4B's (+16.5 points vs no messages), but that happens in 10 turns, since its
  holders tell the recipe in a third of the runs and its receivers seldom hold the intermediate then.
- main, fully connected (no notes), P of the pairs teammates played in the previous round with the messages / with
  another target's messages / without messages: qwen3-4b **65.8 / 39.6 / 46.3%**, gemma3-4b 38.2 / 33.8 / 30.1%;
  the pair the agent played: qwen3-4b 77.4 / 43.8 / 52.4%, gemma3-4b 85.8 / 67.7 / 61.4%. Messages of another target
  do not reproduce the pull (for Qwen3-4B they push further away than none): it is the content. Messages also lower
  Qwen3-4B's P of the target recipe (3.7% with, 9.0% without, +5.3 [+0.9, +10.8] points): the herding of F16 at
  the level of a single choice. Removing the shared results raises Qwen3-4B's P of teammates' pairs by 10.7 points
  (seeing them done keeps agents off them, F64's results channel).
- Qwen3-8B, pending rescoring, points the same way (teammates' pairs 47.0 / 28.6 / 16.8%). **Superseded by the
  rescore (2026-12-03, below)**: it does not.
- **Rescored 2026-12-03** (llama3.2-3b jobs 77684, 77685; qwen3-8b 77686; `answers()` of `ad06cea`). Validation
  median against rescore.py: llama3.2-3b **+0.19** (IQR +0.05, +0.61), qwen3-8b **+0.20** (+0.08, +0.58), slightly
  above 0 as expected from summing both endings. Qwen3-4B's 76907 rescore ran the superseded `0df47e7` (always "'\n",
  median −1.74) and is not used: its cut-at-quote scores stand (median −0.00).
  - Renamed + share, split, the target recipe told to an agent holding the intermediate: qwen3-8b **64.9 / 48.4 /
    43.0%** (160 turns; played 65.0%; with − without that message +16.5 [+10.3, +23.4]), between qwen3-4b and
    gemma3-12b. The intermediate's recipe told to the target holder: 20.1 / 22.0 / 4.9% (103; − drop −1.9 [−7.0,
    +3.1]). The one-way pooling holds for Qwen3-8B too.
  - main, fully connected: Qwen3-8B is nearly deterministic (P of the pair it played 99.7%, without messages
    94.9%): messages move it little (teammates' pairs 90.8 / 84.0 / 86.9%, real / another target's / none). Llama
    is not pulled by messages either (teammates' pairs 34.2 / 32.4 / 37.4%; the told pair 34.0 / 26.0 / 32.8%:
    another target's messages lower it, removing all messages does not); results move it more (the pair played
    −8.7 [−11.7, −6.0] without them). So the pull of real messages is Qwen3-4B's (and less Gemma3-4B's), not general.
- Changes: the placebo-message arm (HANDOFF section 7, step 3) is not needed: random messages do not act as real
  ones. The receiver-side arms should target the agent that needs two steps (told the intermediate's recipe, it does
  not make it), and Gemma3-4B's telling, not its reading.
- Status: **closed** (2026-12-03): parts 1–2 cover all five models.
- Extended (2026-12-05, F72, F73): a pair's steering vector does move the agent that needs two steps (qwen3-4b
  1.4% → 45.4%, text 8.5%), but any pair's vector does, decoys included; a teammate's internal state moves nothing.
  The rescored Llama and Qwen3-8B files were copied into `run_counterfactual/` on 2026-12-05 (the old ones kept in
  `run_counterfactual_oldending/`; the qwen3-4b files of `run_counterfactual_new/`, from the superseded 76907, were
  not copied): k15.py part 0 gives +0.19 (llama) and +0.20 (qwen3-8b), as above.
- Extended (2026-12-09, F78, F83): the intermediate's recipe does move the target's holder when it comes as a plan or
  an instruction (offline plan message +51 / +60 points for Qwen, live "Try one of these combinations" 80–95% of runs),
  not when stated as a fact (+2 / +11). The one-way pooling is about phrasing.

## Induced diversity, a shuffled single agent, the puzzle calibration: `runs/diversity_screen`, `runs/diversity`, `runs/renamed_made_shuffle`, `runs/puzzle_calibration` (run 2026-12-01 → 12-03 on `776e84b`, analysed 2026-12-03)

All four grids: 960 + 960 + 240 + 320 runs, 0 unfinished, 0 failed, clean `776e84b`. Scripts `docs/analysis/k16.py`
(diversity), `k17.py` (shuffle); the calibration numbers below were computed inline.

### F68. Varying the prompt per agent makes Qwen and Gemma agents disagree, and their silenced teams gain as F55 predicts; temperature does little, and Llama gains nothing
- `diversity_screen` (12 silenced agents, first action only, main's 40 targets). Raising the temperature from 0.7 to
  2.0 lowers the share of agents on the modal pair slowly and leaves accuracy flat: depth 1 qwen3-4b 0.93 → 0.83
  (right 0.45 → 0.49), gemma3-4b 0.92 → 0.75 (0.20 → 0.21). A per-agent inventory order or strategy persona lowers it
  more than any temperature and raises accuracy too: qwen3-4b shuffle 0.78 (right 0.57), personas + shuffle 0.79
  (0.61); gemma3-4b shuffle **0.61**, personas + shuffle 0.58 (0.23–0.28). The gain of 6 independent agents over one
  that the per-target rates predict (F55): qwen3-4b +12.3 (t1.0) → +22 to +26 with shuffle / personas, gemma3-4b +9.5
  → **+33**. At depth 2 Qwen stays agreed (modal 0.83–0.97 in every variant). Llama stops answering at high
  temperature: 35% of agents give a parseable answer at t1.6, none at t2.0 (the tutor's worry, for Llama only).
- `diversity` (6 agents, 4 rounds, silenced), variant − plain, both depths pooled: qwen3-4b + gemma3-4b t1.5 +6.2
  [+1.2, +11.2] (5/0), shuffle **+8.8 [+3.8, +15.0]** (7/0, p = 0.016), personas **+11.2 [+5.0, +18.8]** (9/0, p =
  0.004); no induced variant lost a target plain solved. Biggest cells: gemma3-4b shuffle depth 1 75 → 95% (team −
  agent gap +7.5 → +38.3, while its agents solve less: −10.8 [−25.0, +5.0]); qwen3-4b personas 80 → 95% (depth 1),
  25 → 40% (depth 2). The seen gaps track F55's prediction from the same runs' per-agent rates (e.g. +38.3 seen, +29.9
  predicted). llama3.2-3b, whose agents already disagree (modal 0.55), gains nothing: t1.5 −2.5, shuffle −2.5,
  personas −5.0; t1.5 lowers its agents' solve rate (−13.3 [−21.7, −5.0] at depth 1).
- So H1 holds on WordCraft: a silenced team's gain over one agent is disagreement times accuracy, and it can be put
  there on purpose for the models whose agents agree. Varying what each agent sees beats varying how it samples.
- Status: **open**: the same test on puzzles (H1, `puzzle_main` clues all).
- Extended (2026-12-13, F87): on 4×2 puzzles with all clues H1 holds for Gemma, whose agents disagree there (modal
  0.48 / 0.70): silenced team − one agent +40.0 (gemma3-4b) and +15.0 (gemma3-12b), gaps as F55 predicts; both Qwens
  are at ceiling (95–100% alone). Open only for Qwen on puzzles (harder 2-category puzzles).
- Extended (2026-12-09, F84): noise per agent at alpha 0.8 raises Qwen3-4B's silenced gap +22.1 as F55 predicts,
  while its agents solve less (−9.6); Gemma's noise at alpha 0.032 spreads first answers like shuffling (F79).
- Extended (2026-12-05, F75): a random steering direction per agent spreads Qwen3-4B's first answers (alpha 0.8:
  modal −23 points) but costs accuracy (−9); shuffling raises both. Gemma's noise cells are invalid (scale).

### F69. Talk still costs success with induced diversity, and pulls the agents back together
- `diversity`, talk − silenced, paired by target: all 480 pairs **−7.9 [−11.7, −4.4]** (14/52, p < 0.0001): F16
  again, on new runs. qwen3-4b + gemma3-4b: plain −11.2 [−20.0, −3.8] (2/11), t1.5 −15.0 [−22.5, −8.8] (0/12),
  personas −10.0 [−18.8, −1.2] (2/10), shuffle **−5.0 [−12.5, +1.2]** (2/6); llama3.2-3b −5.0 / −12.5 / 0.0 / +5.0.
- Induced diversity lifts talk teams too (qwen3-4b + gemma3-4b, variant − plain: shuffle **+15.0 [+5.0, +25.0]**,
  15/3; personas +12.5 [+3.8, +22.5], 12/2; t1.5 +2.5), but not past the silenced team of the same variant.
- Talk makes the six agents' actions converge after round 0, where silenced agents drift apart: qwen3-4b depth 1
  plain, share on the modal pair by round, talk 0.88 / 0.97 / 1.00 / 0.95, silenced 0.86 / 0.77 / 0.85 / 0.79;
  gemma3-4b t1.5 talk 0.77 → 0.94 by round 3, silenced 0.79 → 0.76. Personas resist it at depth 1 for Qwen (talk
  0.85 / 0.75 / 0.77 / 0.77).
- So H2 holds: talk erases induced diversity as it erased the natural one. Shuffle is the variant where talk costs
  least, on 20 targets per cell: not yet a finding.
- Check: plain replays followup's (qwen3-4b) and main's (gemma3-4b) runs exactly (80/80 each, F23). Llama's do not
  (0/80 identical; first completions share a median 133 characters, then drift: float16, as in F23) but the
  outcomes agree: silenced −2.5 [−7.5, 0.0], talk +2.5 [−10.0, +15.0] points against followup.
- Status: **open** (puzzles, H2).
- Extended (2026-12-13, F88): on puzzles with all clues talk converges the agents (Gemma3-12B modal +13.3) but toward
  the right answer (agents right +10.0) and costs nothing by any agent (−2.5 to +5.0): the cost part of H2 is
  WordCraft's, the convergence part general. Qwen at ceiling, untested.
- Extended (2026-12-09): talk also pulls noise-steered agents back together (F84, talk − silenced −10.0); a text line
  saying what teammates already tried, instead of talk, beats the silenced team (F81: Qwen +17.5 / +25.0).

### F70. Shuffling the inventory every round frees Qwen3-4B's token-matched single agent from the loop, not Qwen3-8B's; Qwen3-8B's pooling stands
- `renamed_made_shuffle` against renamed_made / renamed_made_share (same targets, notes, made-up names), shuffled −
  not shuffled: the token-matched single agent (both notes, the team's tokens) qwen3-4b 60.0 → **87.5%** (+27.5
  [+15.0, +42.5], 11/0, p = 0.001), qwen3-8b 55.0 → 65.0% (+10.0 [+2.5, +20.0], 4/0); one agent with 4 rounds
  qwen3-4b +12.5 (9/4), qwen3-8b +2.5; the share team qwen3-4b 85.0 → 70.0% (−15.0 [−30.0, 0.0], 2/8, p = 0.11),
  qwen3-8b 97.5 → 92.5%.
- The loop is weakened, not broken: the token-matched agent's runs that stay unsolved still play ~1 distinct pair
  (qwen3-4b 1.2, qwen3-8b 1.0), remakes stay at 92–97% of its steps, and most solves still come by step 4 (qwen3-4b
  28 of 35, qwen3-8b 20 of 26). Shuffling rescues a few runs late and helps the first steps a little.
- F66 revisited: share team − token-matched agent, both shuffled, qwen3-8b **+27.5 [+10.0, +45.0]** (13/2, p =
  0.007): Qwen3-8B's pooling is not the loop breaking. Qwen3-4B's is gone: −17.5 [−35.0, 0.0] (3/10); its unshuffled
  team (85%) only ties the shuffled agent (87.5%). So for Qwen3-4B, F66's 85 vs 60 was mostly the single agent's loop.
- Status: **open**: why shuffling costs the qwen3-4b share team (−15, 2/8) is not looked at yet (logs).
- Logs (2026-12-05): no step of the pooling chain changes with shuffling. Holders tell the target recipe in 39 vs 40
  runs, some agent makes the intermediate in 37 vs 35, and once told, the intermediate's holders play the target
  recipe in 59% vs 57% of their later actions. The 8 lost runs differ only in the end (no target play). With p = 0.11
  and no mechanism this is most likely chance: **closed** for this part.

### F71. Puzzle calibration: the 768-token cap cuts the 3-category puzzles, Qwen solves the rest, and no size fits all four models
- `puzzle_calibration` (6 silenced agents holding every clue, first answer, 20 puzzles per size). First answers cut
  by `max_tokens` 768 before "Answer:" (`finish_reason: length`, a no-op turn; not counted by `truncation_events`,
  which counts prompts cut to fit): 3×2 4–18%, 3×3 17–30%, 4×2 8–25%, **4×3 34–85%** (both Qwens 83–85%). Llama also
  writes no "Answer:" in 7–15% of its uncut turns.
- Share of agents right (no answer = wrong) / right among those that answered, 3×2, 3×3, 4×2, 4×3:
  qwen3-4b 99/99, 69/91, 95/95, 24/61; qwen3-8b 97/97, 72/89, 82/82, 18/51; gemma3-4b 39/39, 17/29, 20/24, 2/8;
  llama3.2-3b 18/20, 1/3, 5/5, 0/0 (chance 2.8%, 0.5%, 0.2%, 0.01%).
- Agreement (share on the modal answer): Qwen 0.84–0.99 at every size, Gemma 0.46–0.58, Llama 0.27–0.31 at two
  categories, as in WordCraft (F55).
- So no size puts all four models at 30–60%: the two Qwens are at ceiling up to 4×2 and are cut at 4×3; Gemma and
  Llama are below it everywhere but 3×2. The 3-category sizes must be measured again with a larger `max_tokens`
  before choosing (the answered accuracy is biased: the cut turns are probably the harder ones). A single call at
  4×3 takes 50–110 s on the rtx2080 for qwen3-4b, so `puzzle_main`'s `budget.wall_clock_s: 3600` would stop 3-round
  runs at 4×3 with longer answers.
- Status: **closed** (2026-12-09, F80): at 1536 tokens the cut is gone; `puzzle_main` at 4×3 with qwen3-4b,
  qwen3-8b, gemma3-12b (one agent right 28–58%); the format line loses 20–27% of Qwen's 3-category answers.

## Activation steering instead of text: scores of logged turns (S0-S3) and the noise screen (S5) (run 2026-12-04 → 12-05 on `3b39d2b`, analysed 2026-12-05)

`scripts/steer_score.py` (jobs 77834 gate, 77835, 77836 rtx2080; 77845-77847 L40, resubmitted after slurmng-n1's ECC
fault killed 77837-77839) on main FC (5 models but gemma3-12b), renamed / renamed_share split; `steer_noise_screen`
(77840, 77841, 77848; 480 runs, 0 unfinished). Plan and design: `docs/STEERING_2026-12-04.md`. Scripts `k18.py`,
`k19.py`; the log-space and per-subset breakdowns below were computed inline from `run_steer/`. A vector's strength
is alpha x the residual's norm at the prompt's last token; k18 picks (layer, alpha) on even replicates, reports on odd.

### F72. A pair's own vector pushes the agent toward that pair, whatever the pair: injection delivers content, it does not select it
- Qwen3-4B (L23 of 36, alpha 0.5; test turns), P of the told pair: no messages 8.4%, the text 15.2%, the told pair's
  vector 35.7%: vector - text **+20.6 [+14.5, +26.9]**; Qwen3-8B (L23, 0.5) 17.1 / 25.8 / 36.0%, +10.2 [+2.8, +17.5].
  A random direction of the same norm leaves it (8.0%, 16.3%); format P stays >= 99%.
- But in log-probability a random inventory pair's vector raises that pair as much (median Δ log P, qwen3-4b L23 a0.5:
  told +9.1, swap +8.6 nats; qwen3-8b +6.6 / +6.5): F72's "told - swap" in P points is mostly that told pairs start
  likelier. Decoy recipes told in messages rise like path recipes (qwen3-4b 7.8% → 29.4%, qwen3-8b 7.7% → 36.0%).
- The two-step case (S2: the intermediate's recipe told to the target's holder, which text leaves unmoved, F67):
  qwen3-4b 1.4% → 45.4% (text 8.5%), qwen3-8b 8.7% → 49.7% (text 18.7%). The one-step case where text works (the
  target recipe told to the agent holding the intermediate) is not moved: qwen3-4b 4.2 → 6.3% (text 30.6%), qwen3-8b
  29.6 → 27.4% (text 54.1%); unexplained.
- So a steering vector is a forceful "play X": it moves agents text does not move, toward any pair, decoys included.
  It bypasses the receiver's choice, and with it the choice not to follow decoys (F39). Llama (main only, 104 turns):
  no consistent push at any strength.
- Status: **closed** (2026-12-09): live, the told vector costs success (F82: −17.5 / −22.5 against text, its extra
  uptake goes to decoys) and notes by vector carry nothing (F83: the vector moves single items, not pairs; the offline
  S2 gain does not carry to live play). The one-step case is explained by F76. Gemma3-12B shows the same pattern,
  smaller (F77).

### F73. A teammate's internal state carries nothing the receiver uses (S1: null)
- P of the target recipe for an agent holding the intermediate, with the holder's last-token state (round before,
  minus the team mean) added, against a teammate holding no path note: qwen3-4b +2.0 [+0.1, +5.0] (no messages 9.2%,
  holder 11.0%, text 24.7%), qwen3-8b −0.4 (holder, mate, another replicate's holder all −5 to −6 against no
  messages: generic disruption), gemma3-4b +1.4, gemma3-12b +0.2. In place of the receiver's last token (Ramesh & Li's
  replacement): every model within ±0.4 points of no messages, holder = mate = swap.
- The last prompt token is the chat template's, nearly the same state for every agent: what an agent knows is not
  there, or not where a receiver reads it. Agrees with the latent-communication audits (2607.26773, 2608.04893,
  2612.03355): no content-specific effect.
- Status: **closed** (negative). No live state-transfer arm.
- Gemma re-scored with valid alphas (2026-12-09, F77): holder − mate 0.0 for gemma3-4b and gemma3-12b, added or
  replaced.

### F74. Repelling teammates' pairs works for Qwen and Llama; a text "try something different" does as much for Qwen
- main FC, P mass on the pairs teammates played in the round before (no inbox → repel vector), test turns:
  qwen3-4b 64.2 → 36.7% (repel − random −23.9 [−49.1, −4.4]), qwen3-8b 85.4 → 48.3% (−28.1 [−44.5, −11.3]),
  llama3.2-3b 61.5 → 20.5% (−33.4 [−42.7, −23.6]), gemma3-4b 52.2 → 14.4% (−11.0, crosses 0). The failed pairs too
  (qwen3-8b 90.1 → 51.3%). The text inbox raises the mass (qwen3-4b +34.5: herding, F17, F67).
- Against a text line listing the pairs and asking for another (avoid_text): Qwen3-4B −31.8, Qwen3-8B −33.9,
  Gemma3-4B −38.1, equal to the vector; Llama3.2-3B +0.4, it ignores the text (F35) and only the vector moves it.
- Cost on the path recipes: Qwen within ±4 points (n.s.); Llama −6.5 [−12.9, −0.7] at alpha 1, where attract lowers
  teammates' pairs too (−52): at that strength Llama's push is not directional.
- Status: **open**: `steer_repel` live; it needs a text "avoid" arm (not a live option yet) to credit the vector.
  Since 2026-12-05 the text arm is `steering.via: text` (the same pairs on the same turns as one prompt line):
  `steer_repel` (Qwen, layer 0.67, alpha 0.5) and `steer_repel_llama` (layer 0.5, alpha 1: at layer 0.67 Llama's
  vector is not directional, attract lowers teammates' pairs as much as repel) both have a `repel_text` variant.
- Live (2026-12-09, F81): the text line beats the silenced team (Qwen +17.5 / +25.0, 17/0) and the vector does part
  of it (+10 / +12.5); Llama's play moves only under the vector (−43 points on teammates' pairs), its success does not.
  Gemma's vector at its safe alpha barely repels (F77: −2.2 against random).

### F75. A random direction per agent spreads Qwen's first answers less well than shuffling; Gemma's vectors were scaled on an attention-sink token
- `steer_noise_screen` (12 silenced agents, first round), depth 1, modal share / right, noise − t1.0 by target:
  qwen3-4b alpha 0.4 −7.5 [−13.8, −2.9] / −3.8, alpha 0.8 **−23.2 [−29.9, −16.8]** / −9.2 [−20.4, +0.8]; shuffle
  −11.3 / +10.4, personas −8.3 / +2.5. Depth 2 alpha 0.8 −18.6 / −3.8 (shuffle −8.1 / −2.1). Llama3.2-3B moves only at
  0.8 (−10.6 / −7.1) but keeps answering (0.99; t1.6 0.35).
- Predicted 6-agent success (agent rate + F55's gain), qwen3-4b depth 1: t1.0 59%, noise 0.8 72%, shuffle 79%,
  personas 73%; depth 2: 40%, 50%, 40%, 43%.
- Gemma: the residual at the prompt's last token has norm 19k-67k (Qwen 31-155, Llama 7-13): a massive-activation
  token. Scaled on it, alpha 0.1 makes Gemma3-4B answer 44% of first turns, 0.2+ nothing; in the scores alpha >= 0.25
  collapses every answer (−40 to −230 nats) and the random control at 0.125 halves the format (gemma3-12b 50.9%), so
  k18's Gemma "told − random" contrasts are not valid. Gemma needs alphas ~50-100x smaller (or another reference norm).
- Also: cached vs full forward, max |difference| 4.3 nats (gemma3-4b, steered, bf16); medians 0.02 (qwen3-4b) to 0.31
  (gemma3-4b): averages only, as F67.
- Status: **closed** (2026-12-09): Gemma re-scored (F77: valid, weak, a cliff before 0.125) and re-screened (F79:
  alpha 0.032 spreads answers like shuffling and keeps them); `steer_noise` at 0.8 (F84).

### F76. A vector adds a roughly fixed number of nats; text moves the agent that can use it by far more, so a pair the receiver finds unthinkable stays unlikely under a vector
- Offline, on F72's scores (`run_steer/attract`, renamed / renamed_share split, layer 23, alpha 0.5; `k20.py` part 1).
  The case F72 left unexplained, the target recipe told to an agent holding the intermediate (text moves it, the
  vector does not), splits in two. (1) Already chosen: P > 0.5 without messages in 12% (qwen3-4b) / **41%**
  (qwen3-8b) of those turns, so nothing can rise. (2) The rest start far deeper than any other told pair: median log
  P without messages **−34.1 / −25.9 nats** (other subsets −19 to −25). There the text adds **+25.2 / +18.5 nats**
  (mean P 0.4 → 26.6%, 2.6 → 38.9%), the vector +12.7 / +7.4 (→ 2.4%, 5.5%).
- Everywhere else the vector adds about the same, +9 to +15 nats (two-step case +14.7 / +10.7, pairs off the path
  +9.8 / +10.7), and the text +1 to +7: in log space the vector's push is near constant, the text's depends on whether
  the receiver can use the pair now. By how unlikely a pair starts (all told pairs, qwen3-4b): below −20 nats text
  +5.4 / vector +12.7, −20 to −10 +2.3 / +10.6, −10 to −3 +0.0 / +5.9.
- Every pair of the one-step case contains the intermediate, an item the agent made (100%, against 0-2% elsewhere).
  With made-up names and no made line Qwen does not recognise it holds that item (F62), which is why the pair starts
  "unthinkable"; a message naming it is what makes it thinkable.
- So F72's "delivery, not selection" has a size: a vector moves what the model already half-considers (−20 to −3
  nats) a long way, and leaves out what it rules out. Text reaches the agent that can play the told pair now even
  from −34 nats, and barely moves the others.
- Changes: the live `steer_attract` runs with the made line, which should put the target recipe within the vector's
  reach for the intermediate's holder; `steer_score.py`'s new `plan` experiment asks whether a cleaner message
  (the recipe alone, or the whole plan) moves the two-step agent as the vector does.
- Status: **closed** (2026-12-09): offline, the whole plan as a message moves the two-step agent more than the vector
  (F78: +51 / +60 points for Qwen, the recipe stated as a fact +2 / +11); live, the made line did not help the told
  vector (F82: told path uptake +0 to +7 points at round 1, success −17.5 / −22.5).

## Steering, second round: Gemma's scores with small alphas, the plan message, the live steering grids, the puzzle recal: `run_steer_gemma`, `run_steer_plan`, `runs/steer_repel(_llama)`, `steer_attract`, `steer_notes`, `steer_noise`, `steer_noise_screen_gemma`, `puzzle_recal` (run 2026-12-05 → 12-07, analysed 2026-12-09)

Checks (2026-12-09): every grid has events.jsonl = distinct runs = `run_dir`s in runs.csv (puzzle_recal 160,
steer_attract 160, steer_notes 640, steer_repel 480, steer_repel_llama 240, steer_noise 160,
steer_noise_screen_gemma 200), `unfinished.json` `[]`, every block's .out ends with `0 failed runs`. Commits: every
run of steer_noise and steer_noise_screen_gemma on a clean `51ebd72` (jobs 77922–77924; their resubmissions 77972–77974
skipped every run, all done), every other grid on a clean `c93ac75` (77959–77970, 77975, 77976). Steering scores:
gemma3-4b 77925 (repel) + 77955 (attract, state, plan), gemma3-12b 77926 (state) + 77956 (attract, plan), qwen3-4b
77957, qwen3-8b 77958 (plan); each ended with its cache check (largest |difference| 0.75–2.98 nats, the bf16 range of
F67 / F75). Live checks (k23, k24): round 0 of every steered arm equals its silenced / text twin's round 0 run by run
(the vector starts at round 1: 40/40, Llama 39–40/40, float16), the pairs the engine steered with equal the pairs
rebuilt from the log (all 5,000+ turns), the silenced runs replay main's (qwen3-8b completions 40/40, qwen3-4b
outcomes 40/40) and renamed_made's (round 0 40/40). Scripts: `k18.py` (Gemma scores), `k20.py` part 3 (plan, new),
`k19.py` (Gemma screen), `k22.py` (puzzle_recal, new), `k23.py` (steer_repel, new), `k24.py` (steer_attract,
steer_notes, new), `k25.py` (steer_noise, new).

### F77. Gemma's vectors are valid at alphas 0.002–0.032, but weak: linear in alpha, +1.4 to +2.9 nats at 0.032, and a cliff before 0.125
- `run_steer_gemma` (k18; strength chosen on even replicates, reported on odd): at every alpha 0.002–0.032 the format
  P stays at 99.9–100% and the random vector stays on the baseline (median Δ log P of the told pair 0.00 to −0.17
  nats), so told − random is valid this time. k18 chooses the largest alpha (0.032) everywhere: the grid stopped below
  the useful range.
- Dose (all turns, `run_steer_gemma/attract`): Δ log P of the told pair doubles with alpha (gemma3-4b L22: +0.22,
  +0.37, +0.74, +1.41, +2.91 nats; gemma3-12b L24: +0.08 … +1.41), and the swap pair under its own vector rises as
  much (+2.26 / +1.37): delivery, not selection, as F72. Qwen's vector adds +9 nats at alpha 0.5 (F76). At the first
  layer (L11 / L16) the sign flips (told −0.5 to −0.6).
- Test turns at the chosen strength (told / random / no messages / text): gemma3-12b all told pairs 9.3 / 4.7 / 4.7 /
  13.0% (told − random +4.6 [+2.5, +6.9]); the two-step case (S2) **26.8 / 8.6 / 8.4 / 10.0%** (+18.2 [+4.5, +34.5]),
  the one-step case 3.9 / 3.8 / 3.8 / **80.2%** (text only). gemma3-4b all pairs 6.2 / 3.0 / 3.0 / 2.8% (+3.2), S2
  +5.2 [+0.0, +12.2]. So Gemma3-12B shows Qwen's pattern (a vector starts the two-step agent, text moves the one-step
  one), smaller.
- Repel (gemma3-4b, L22 a0.032): mass on teammates' pairs 49.5 vs random 51.7 (−2.2 [−7.9, +2.9]); the text "avoid"
  line −38.1 [−58.8, −15.7] (F74). On all turns L16 a0.032 is directional (repel 42.1, attract 58.9, random 51.1, no
  inbox 54.7). State (S1): 0.0 for both models (F73 holds for Gemma).
- The window is narrow: the old scores (`run_steer`) at alpha 0.125 already collapse the random control (gemma3-4b L16
  −37.9 nats, format 64.8%; gemma3-12b L24 −49.1, 53.3%) while told adds +3 to +4.7. A random direction breaks Gemma
  at about 4× the norm at which a told one adds 3 nats.
- Changes: Gemma's live steering is limited to what +3 nats can do; its live vector grids (attract, notes) are not
  worth running (F82, F83 show they fail for Qwen at +9). Its noise (F79) and the text "avoid" line (F74) are.
- Status: **closed** for the scores (an alpha grid 0.045–0.09 would only find the edge of the cliff).

### F78. A message with the whole plan moves the agent that needs two steps more than the vector; the recipe stated as a fact does not
- `run_steer_plan` (Qwen, L23, alphas 0.25 / 0.5) and `run_steer_gemma/plan`, on told path recipes of renamed,
  renamed_share, renamed_made, renamed_made_share (split, all four pooled; k20 part 3, P points, 95% by run). The
  intermediate's recipe for the target's holder (the two-step agent, F67), plan_text ("first make 'X' with 'a' and
  'b', then combine 'X' and 'Y' to make 'T'.", from the same sender) − no messages: qwen3-4b **+51.4 [+44.5, +58.5]**
  (306 turns), qwen3-8b **+59.8 [+52.9, +66.0]** (195), gemma3-12b +16.6 [+11.6, +22.5] (190), gemma3-4b −0.4.
  recipe_text ("'a' and 'b' make 'X'.") − no messages: +1.9, +11.4, −4.8, −0.9. plan_text − the told vector (alpha 0.5
  / 0.032): qwen3-4b **+13.5 [+5.3, +22.2]**, qwen3-8b **+24.9 [+16.3, +33.6]**, gemma3-12b +2.7 [−3.3, +9.1].
  Means, e.g. qwen3-4b renamed: no messages 8.8%, recipe 11.3%, logged text 15.1%, vector 65.4%, plan **82.9%**.
- The plan's cost is the agent that already made the intermediate (one-step case): the plan sends it back to the
  first step. The other path recipe (the intermediate's) rises +12.7 [+5.1, +21.0] (qwen3-4b), +16.9 (qwen3-8b), +9.4
  (gemma3-12b), and the target recipe rises less than with the recipe alone (plan − recipe −19.8 / −4.9 / −35.4):
  a remake push (F44). Gemma3-4B, on 22 one-step turns, plays the target recipe after the plan (+85.5) and after
  nothing else.
- So the two-step agent is not stuck because it cannot read: a told recipe stated as a fact leaves it, a told plan
  moves it 50–60 points (Qwen), more than injection does and through the receiver's own reading. F67's one-way pooling
  is a property of how holders phrase what they tell. Live, a one-line instruction does the same (F83).
- Changes: the receiver-side arm "tell the whole plan" (HANDOFF, earlier Next 2) is the most promising one; it must
  be sent only to agents that lack the intermediate, or worded so that a holder of it skips step one.
- Status: **open** (live test: a plan-sharing instruction for the holders; not implemented).

### F79. Gemma's noise at alpha 0.032 spreads its first answers as much as shuffling, without breaking them
- `steer_noise_screen_gemma` (gemma3-4b, 12 silenced agents, first round; k19), noise − t1.0 by target, depth 1 /
  depth 2: modal share alpha 0.008 −3.7 / +0.4, 0.016 −9.6 / −9.2, **0.032 −19.5 [−25.6, −13.8] / −17.5 [−22.9,
  −12.1]**; right +3.8 [−4.2, +11.7] / +1.3; answered 0.98 / 1.00 (alpha 0.1 in the first screen: 0.44 / 0.51).
  Shuffle −25.0 / −10.8, personas −15.8 / −7.5. Predicted gain of 6 independent agents (F55): t1.0 +9.5 / +4.5,
  noise 0.032 **+31.7 / +18.9**, shuffle +33.2 / +19.4. The logged scale is 877 (alpha 0.032 × the sink norm, F75).
- So for Gemma3-4B noise at 0.032 is a diversity source as good as shuffling and better than personas or temperature,
  where Qwen's noise costs accuracy (F75). Only alpha 0.032 was tried at the top; 0.064 may still answer.
- Changes: a Gemma `steer_noise` grid at alpha 0.032 (pairs with diversity's gemma3-4b cells: H1, H2).
- Status: **open** (live grid).

### F80. With 1,536 tokens the 3-category puzzles are no longer cut; 4×3 puts Qwen and Gemma3-12B in range, and the answer format, not the cap, is now the loss
- `puzzle_recal` against `puzzle_calibration` (k22; same 20 puzzles per size, 6 silenced agents, first round). First
  answer cut by max_tokens (F71's measure), 768 → 1536: 3×3 qwen3-4b 21.7 → 1.7%, qwen3-8b 30.0 → 1.7%, gemma3-4b 16.7 →
  0%; 4×3 qwen3-4b **85.0 → 11.7%**, qwen3-8b 83.3 → 5.8%, gemma3-4b 34.2 → 0.8%; gemma3-12b 0.8% / 1.7%.
- Agents right (no answer = wrong) / right among answers / some agent of 6 right / vote, at 1536: 3×3 qwen3-4b 80.0 /
  93.2 / 100 / 100, qwen3-8b 76.7 / 86.8 / 100 / 100, gemma3-12b 49.2 / 51.5 / 85 / 65.8, gemma3-4b 16.7 / 24.6 / 50 /
  33.8; 4×3 qwen3-4b **56.7** / 78.8 / 90 / 87.5, qwen3-8b **58.3** / 76.8 / 95 / 88.8, gemma3-12b **27.5** / 30.2 /
  65 / 44.7, gemma3-4b 3.3 / 5.6 / 10 / 10. 1536 − 768 paired by puzzle, agents right: 4×3 qwen3-4b +32.5 [+22.5,
  +42.5], qwen3-8b +40.0 [+30.8, +49.2]; 3×3 qwen3-4b +10.8, qwen3-8b +4.2, gemma3-4b 0.
- Most turns still without an answer are format failures, not cuts: after 3 tries the "Answer:" line gives two items
  a person in a 3-category puzzle (4×3: qwen3-4b 26.7%, qwen3-8b 20.0%, gemma3-12b 8.3%, gemma3-4b **59.2%**; 3×3
  12.5 / 11.7 / 4.2 / 48.3%). The prompt's format line ("name: item, item; ...") and its example both have two
  categories: the example copying of F8 / F12.
- Agreement (modal share) at 4×3: qwen3-4b 0.89, qwen3-8b 0.79, gemma3-12b 0.41, gemma3-4b 0.59. Cost: median s per
  call at 4×3 qwen3-4b 88.5 (p90 150) on rtx2080, qwen3-8b 32.4, gemma3-12b 42.2 on L40; a 3-round run of 6 agents
  makes 18+ calls in sequence: 27–45 min for qwen3-4b on rtx2080 before retries and longer talk prompts, against
  `budget.wall_clock_s: 3600`.
- So 4×3 is the size where one agent is right 28–58% (qwen3-4b, qwen3-8b, gemma3-12b) and 6 agents 65–95%: room for
  H1 (silenced gain) and H2 (talk's cost). Gemma3-4B (3%) and Llama (F71: 0%) cannot be tested at 3 categories.
- Changes: `puzzle_main` at 4×3, clues all, with qwen3-4b, qwen3-8b, gemma3-12b, max_tokens 1536, qwen3-4b on L40 or
  a longer wall clock; before it, a three-category example and format line (a prompt version p2) to recover the 20–27%
  of Qwen's turns lost to the format, checked on a small recal.
- Status: **open** (puzzle_main to prepare; F71 **closed** by this).
- Superseded in part (2026-12-10 / 12-13): the main puzzle task is 4×2 (the user's choice, HANDOFF "Tutor exchange");
  there Qwen solves 95–100% alone with all clues (F87), so H1 / H2 are testable on Gemma only, and the split arms
  carry the comparison (F89, F90). The 4×3 `puzzle_main` and p2 are not planned.

### F81. A text "others already tried these, try something different" line is the first message that beats the silenced team on shared information; the repel vector does part of it for Qwen, and changes Llama's play without adding success
- `steer_repel`, `steer_repel_llama` (k23): six isolated agents on main's 40 targets, from round 1 steered away from
  the pairs teammates played the round before; silenced = the grid's all_independent; talk = main's fully_connected.
  solved_any, both depths (silenced / talk / repel / repel_failed / attract / random / repel_text): qwen3-4b 52.5 /
  40.0 / 65.0 / 52.5 / 47.5 / 62.5 / **77.5**; qwen3-8b 52.5 / 45.0 / 62.5 / 55.0 / 47.5 / 50.0 / **70.0**;
  llama3.2-3b 72.5 / 70.0 / 77.5 / 75.0 / 65.0 / 75.0 / 67.5.
- Paired by target: repel_text − silenced qwen3-4b **+25.0 [+12.5, +37.5]** (10/0, p = 0.002), qwen3-8b **+17.5
  [+7.5, +30.0]** (7/0, p = 0.016), both Qwens 17/0 (p = 1.5e-5); depth 2 +35.0 (7/0) and +25.0 (5/0). repel_text −
  talk +37.5 (15/0) and +25.0 (10/0). The repel vector − silenced +12.5 [0.0, +27.5] (7/2) and +10.0 [0.0, +22.5]
  (5/1), pooled 12/3 (p = 0.035); repel − random +2.5 (4/3) and +12.5 (5/0); repel − repel_text −12.5 (2/7), −7.5
  (3/6). The random vector itself +10.0 (4/0) for qwen3-4b, −2.5 for qwen3-8b. attract − random −15.0 (0/6, p = 0.03)
  for qwen3-4b. Llama: repel − silenced +5.0 (5/3), repel_text −5.0 (1/3), repel − repel_text +10.0 (5/1): n.s.
- What agents play from round 1 (share of actions on a pair a teammate played the round before / repeats of the
  agent's own earlier pair / pairs new to the team; silenced → arm): qwen3-4b silenced 76.7 / 63.0 / 17.6, repel 43.8
  / 40.4 / 43.8, repel_text **20.5 / 28.1 / 56.0**, talk 93.7 / 75.5 / 6.1; qwen3-8b silenced 81.1 / 71.0 / 15.6,
  repel 49.3 / 57.4 / 35.2, repel_text 39.2 / 39.6 / 46.2; llama silenced 70.4 / 55.5 / 18.7, repel **27.6** / 33.4 /
  42.5, repel_text 71.8 / 53.3 / 17.6 (unchanged: F35's text blindness). repel − random on teammates' pairs −26.3,
  −28.0, −36.2 points. So F74's offline −24 to −33 points hold live, and the text line moves Qwen more than the vector.
- Qwen agents in isolation mostly replay their own failed pair (F44's loop without a made item: own repeats 63–71%
  of actions); the line breaks that loop and the team explores (distinct pairs per run 1.8 → 3.2 / 2.6). Talk does the
  opposite (93.7–96.9% on teammates' pairs, F16, F17).
- So on shared information, a channel that only says what was already tried, and to do something else, turns talk's
  −7.5 to −12.5 into +17.5 to +25 for Qwen. It is a text message: the vector adds nothing beyond it. For Llama only
  the vector changes play, and its silenced agents already disagree (F55), so there is little to gain.
- Changes: F74 holds live; the useful channel is the text line. Next: the same line inside a talking team (does it
  undo the herding?), Gemma (offline its text line works, F74), puzzles.
- Status: **open**. 2026-12-11: the "shared information" reading is not supported (F86): in 65% of the line's turns it
  lists only pairs the agent itself already played, and it cuts own replays as much with new pairs as without.

### F82. Steering receivers toward what they were told costs success: the vector raises uptake of told decoys, not of the path
- `steer_attract` (k24): renamed_made_share's split teams (made-up names, made line, share instruction) with each
  receiver steered toward the pairs named in the messages it just received (told), or a random direction (told_random);
  text arm = renamed_made_share base. solved_any: qwen3-4b told 62.5, told_random 80.0, text 85.0; qwen3-8b 80.0 /
  95.0 / 97.5. told − text **−22.5 [−37.5, −7.5]** (1/10, p = 0.012) and **−17.5 [−30.0, −7.5]** (0/7, p = 0.016);
  told − told_random −17.5 (2/9) and −15.0 (0/6, p = 0.03); told_random − text −5.0, −2.5 (n.s.): the vector's
  content costs, not the perturbation.
- Round 1 (same inbox in both arms: round 0 is identical, 40/40 runs), share of receivers playing a told pair, told vs
  text: qwen3-4b 66.4 vs 50.9% (+15.5 [+9.9, +21.3]), of which path recipes 7.7 vs 7.7% (+0.0), decoys 58.8 vs 43.8%
  (+15.0); qwen3-8b 76.2 vs 53.3% (+22.9), path 33.5 vs 26.6% (+6.9 [−0.5, +14.4]), decoys 47.6 vs 31.3% (+16.3).
  Over all rounds: told decoy uptake +16.1 / +13.2, told path uptake +2.5 / −3.5, the two-step agent plays the
  intermediate's recipe in 30.0 vs 20.5% (qwen3-4b, +10.3 [−10.3, +30.8]) and 77.5 vs 80.0% of runs (qwen3-8b).
- So F72's "delivery, not selection" holds live and has a price: holders name decoys as often as path recipes
  (they tell their whole note), the vector pushes the receiver toward whatever was named, and the receiver's own
  filtering (F39) is what text kept. The two-step case the vector moved offline (F72) barely moves live.
- Status: **closed** (negative): no live attract vector on teams with decoys.

### F83. Notes delivered as vectors carry nothing usable: the vector moves single items, not pairs; the same pairs as a one-line instruction solve every target
- `steer_notes` (k24): renamed_made's split teams with no text channel, each agent steered toward its teammates'
  notes it can play now; *_nodecoys deal only the two path notes. solved_any (silenced / notes / notes_random /
  notes_text): with decoys qwen3-4b 0 / 0 / 0 / 5.0, qwen3-8b 0 / 0 / 2.5 / 15.0; without decoys qwen3-4b 0 / 5.0 /
  0 / **100**, qwen3-8b 0 / 2.5 / 0 / **100**. notes_nodecoys_text − silenced +100 (40/0, both models), − notes_nodecoys
  +95.0 / +97.5 (38/0, 39/0); against the share team (text from holders, decoys) +15.0 [+5.0, +27.5] (6/0, qwen3-4b)
  and +2.5 (qwen3-8b). notes − silenced 0 (0/0); notes_text − silenced +5.0 / +15.0 (6/0, p = 0.03 for qwen3-8b).
- Why the vector fails: of the turns steered toward the path recipe(s) (no decoys), the agent plays a steered pair in
  3.2% (qwen3-4b) / 1.8% (qwen3-8b), and a pair holding exactly one of its items in **56.5% / 47.7%** (random vector
  30.4 / 29.1%, text 0.7 / 1.3%): steered toward 'berok' + 'kunis' it plays 'berok' and 'berok', then 'fefudeb' and
  'kunis'. It also garbles made-up names ('ferok', 'pufeg', 'vupok'): no-op turns 52 / 52 (random 12 / 16, text 0 /
  7). The two-step agent plays the intermediate's recipe in 5.3 / 0% of runs (text 95.0 / 79.5%).
- With decoys the text line lists ~6 pairs and agents play decoys (93.9 / 90.8% of all actions on decoy notes):
  the instruction is as unselective as the vector, but it keeps the pair together.
- F72's offline S2 result (the two-step agent's P of the told pair 1.4% → 45%) does not carry to live play: the
  offline score counts only whole candidate lines, and live the vector's extra mass goes to pairs holding one steered
  item. What a steering vector carries is items (concepts), not the binding of two of them, as the plan of 2026-12-04
  feared ("vectors carry dispositions and concepts better than bound facts"). Text from nobody ("Try one of these
  combinations") moves the two-step agent as the plan message does offline (F78): an instruction works, a fact does not.
- Status: **closed** (negative for the vector channel); the instruction result feeds F78's live test.

### F84. A random direction per agent: H1 holds again for Qwen (the gap rises as F55 predicts, agents get worse), and talk pulls the steered agents back together (H2)
- `steer_noise` (k25; 6 agents, 4 rounds, main's 40 targets, layer 0.5 alpha 0.8) against diversity's cells,
  silenced, both depths pooled, noise − plain: qwen3-4b team +12.5 [0.0, +25.0] (6/1), team − agent gap **+22.1
  [+11.7, +32.9]**, agent solve rate −9.6 [−17.1, −2.5]; noise − shuffle team +10.0 (5/1), − personas −2.5 (1/2). Seen
  gaps follow F55's prediction (depth 1 +35.8 seen / +30.6 predicted, depth 2 +20.0 / +14.8). llama3.2-3b +5.0 (4/2),
  gap +7.9 n.s.: its agents already disagree.
- Talk − silenced: qwen3-4b noise −10.0 [−22.5, 0.0] (1/5) as plain −10.0, llama −12.5 (1/6). The talk team's modal
  share by round rises from the steered first round (qwen3-4b depth 1: 0.65 → 0.86 / 0.83 / 0.89; silenced 0.70 →
  0.56 / 0.66 / 0.68): talk erases a vector's diversity as it erased the prompt's (F69). Talk with noise − talk plain
  +12.5 (6/1): the diversity of round 0 still helps the talking team once.
- So noise is one more way to make Qwen agents disagree; it trades agent accuracy for disagreement and lands where
  personas do, below shuffling at depth 1 in the screen (F75) but not here. No-op turns stay at 0.1–0.3 per run.
- Status: **open** (Gemma at alpha 0.032, F79).

## Answer stability under random steering as an uncertainty signal, offline (2026-12-10, no new runs)

`docs/analysis/k26.py` part 1 on main's 40 targets: diversity_screen t1.0 (reference: the modal first pair of 12
unsteered agents), steer_noise_screen(_gemma) (each agent its own direction: direction and sampling mixed), size12
(token confidence; its first answers equal diversity_screen's t1.0 agents, same seeds: 480/480 qwen3-4b and
gemma3-4b, 428/480 llama), diversity plain (silenced 6-agent teams). AUROC for "reference pair right" [95% by
target]; stability = share of steered agents on the reference pair. The tutor's question (2026-12-10): does random
steering separate epistemic from aleatoric uncertainty, as papers using it claim?

### F85. On the existing screens, an answer that survives random steering is no more often right: stability separates nothing that agreement or confidence do not
- Confidently wrong targets are common, not rare: qwen3-4b agrees (>= 11 of 12 agents on one pair) on 32 of 40
  targets, and the agreed pair is wrong on 19 of them; gemma3-4b 26 agreeing, 19 wrong; llama only 7 agreeing.
- qwen3-4b, AUROC all targets / agreeing targets: confidence 0.43 / 0.45, agreement 0.48 / 0.51, stability alpha
  0.1 0.46 / 0.49, 0.2 0.45 / 0.48, 0.4 0.44 [0.26, 0.62] / 0.48, 0.8 0.42 [0.23, 0.62] / 0.47. Mean stability of right
  / wrong references at 0.8: 0.66 / 0.72: the vector moves right answers at least as much as wrong ones.
  gemma3-4b (alphas 0.002–0.032): stability 0.48–0.56 / 0.47–0.61; confidence 0.51 / 0.55. llama3.2-3b: 0.48–0.55
  (agreeing: 7 targets). Every interval holds 0.5. Paired flips (an agent's steered answer against its own
  unsteered one, same sampling seed) give the same.
- By depth (20 targets each, no intervals) the measures point in opposite directions: qwen3-4b agreement 0.66 at
  depth 1, 0.31 at depth 2 (at depth 2 the pair all agents agree on is more often the wrong one); stability follows
  agreement (0.58 / 0.32 at 0.4). Pooled AUROCs near 0.5 partly average the two.
- Team gain (diversity plain, silenced team − mean agent, Spearman over 40 targets): instability tracks it where
  disagreement does, and not more: llama disagreement +0.40, instability +0.31 to +0.45; gemma3-4b +0.37 vs +0.35 to
  +0.49 (rising with alpha); qwen3-4b +0.06 vs −0.09 to +0.01.
- Limits: 40 targets; one direction per agent, so stability mixes the vector with sampling at t1.0; confidence from
  separate (same-seed) runs. So no decomposition yet, only the indication that perturbation stability is not a
  correctness signal here: the vector is a diversity source (F79, F84), not a measure.
- Changes: the clean test is `steer_uncertainty` / `steer_uncertainty_gemma` (prepared 2026-12-10, not run): 8 fixed
  team-wide directions × 12 samples per alpha on 120 targets with confidence logged, so the pooled answers' entropy
  splits into within-direction (sampling) and between-direction (perturbation) parts; k26 part 2 reads them.
- Status: **closed** (2026-12-13, F92): on steer_uncertainty's 120 targets × 8 fixed directions, stability, paired
  flips and the between-direction entropy add nothing to agreement (AUROC differences −0.05 to +0.06, no interval
  excludes 0); the estimator was fixed first (F91).

## Critical review of the steering line (2026-12-11, no new runs)

### F86. The repel text line mostly repeats the agent's own tried pairs: F81's gain is a reminder, not shared information
- `steer_repel` (k27.py), turns from round 1 with a steering line: the line lists only pairs the agent itself already
  played in **65%** of repel_text turns (qwen3-4b 409 turns, qwen3-8b 390); for the vector arm 74% / 59%. Silenced Qwen
  agents agree (F55), so "what teammates tried" is mostly "what you tried", which the prompt already lists under
  "Task invalid combinations".
- Own replays after the line: qwen3-4b 33% when the line has only own pairs, 31% when it names new ones (silenced
  74%); qwen3-8b 44% / 51% (silenced 80%). The drop does not depend on new content.
- So F81's +17.5 / +25 is what a salient "do not repeat, try something else" does to Qwen's own-failure loop (F44,
  F81's 63–71% own repeats); it is not evidence of communication. Missing arm: the same line built from the agent's
  own previous pairs ("You already tried 'a' and 'b'. Try a different combination."), and a content-free one ("Try a
  combination you have not tried yet."). Only repel_text − own-line > 0 would credit teammates' information. The same
  control is needed before reading `steer_avoid_talk`.
- Status: **open** (the control arms are not implemented). Prepared 2026-12-14: steering sources `own_actions` ("You
  already tried ...") and `reminder` ("Try a combination you have not tried yet."), in `steer_text_controls` (Qwen,
  isolated and fully connected, with repel_text rerun as the paired arm) and `steer_repel_gemma` (HANDOFF section 7).

---

## Logic puzzles 4×2 (the main puzzle task) and the clean stability test: `runs/puzzle_pool`, `runs/puzzle_pool_share`, `runs/steer_uncertainty` (run 2026-12-07 → 12-13, analysed 2026-12-13)

puzzle_pool 960 runs (qwen3-4b, qwen3-8b, gemma3-4b, gemma3-12b × clues all / split × base (talk), all_independent
(silenced), one_agent × 40 puzzles; 6 agents fully connected, 3 rounds, max_tokens 1536), puzzle_pool_share 160 (split
talk + `share_clues`), steer_uncertainty 6,120 (qwen3-4b, llama3.2-3b, qwen3-8b; 120 targets × plain + 8 team-wide
directions × alphas 0.4 / 0.8; first round, 12 silenced agents). 0 unfinished, 0 failed; the "dirty" checkouts are
untracked files and purged files the runs do not use (HANDOFF, state 2026-12-13). Not run: steer_uncertainty_gemma
(only the gate's 2 runs), steer_avoid_talk, steer_repel_gemma, steer_noise_gemma. Scripts: `docs/analysis/k21.py`
(rates and contrasts), new `k28.py` (checks against the logs, H1 with F55's prediction, H2 by round, clue uptake),
`k26.py` part 2 (estimator fixed, see F91). Puzzles: 5–7 clues (5: 11, 6: 27, 7: 2), dealt one per agent in split
(with 5 clues one agent holds none); chance 1/576.

Checks (k28 part 0): solved_any and first_solved_mean recomputed from `env_step` answers against the solution agree
with runs.csv in 1,120 / 1,120 runs; split talk, split silenced and share have the same puzzle and deal in 160 / 160
replicates, split and all the same puzzle in 160 / 160; one_agent split and one_agent all are separate runs with the
same seed (identical outcomes: the single agent holds every clue in both). k21's "clues stated" is a word test (every
name and item of the clue in one message by its holder): it also counts answers written into messages (qwen3-4b
split talk 54% by words, 33% quoted verbatim); k28 uses the verbatim reading.

### F87. H1 holds on puzzles where agents disagree: Gemma's silenced team beats one agent by +15 to +40, as F55 predicts; Qwen is at ceiling at 4×2
- Clues all, first round: share on the modal answer qwen3-4b 0.97, qwen3-8b 0.93, gemma3-12b 0.70, gemma3-4b **0.48**
  (on WordCraft Gemma3-4B agreed at 0.90, F55: on puzzles it is the model whose agents disagree). Agents right 96.7 /
  92.5 / 65.8 / 30.0%.
- Silenced team (any agent right at the end) − one agent holding every clue, paired by puzzle: gemma3-4b 80.0 vs 40.0,
  **+40.0 [+22.5, +57.5]** (18/2, p = 0.0004); gemma3-12b 100 vs 85.0, **+15.0 [+5.0, +27.5]** (6/0, p = 0.031);
  qwen3-8b +5.0 (2/0); qwen3-4b 0 (both 100%). The one agent solves what a silenced agent does (40.0 vs 38.3, 85.0 vs
  77.9, 95.0 vs 94.6): the gain is the number of tries, not a better agent.
- F55's prediction 1 − (1 − p)^6 from the same agents' per-puzzle rate, gap team − mean agent at the end, seen /
  predicted: gemma3-4b 41.7 / 35.3, gemma3-12b 22.1 / 21.6, qwen3-8b 5.4 / 5.3, qwen3-4b 2.1 / 2.1. Out of sample
  (agents 0–2's first-round rate predicts whether any of agents 3–5 is right, and the reverse): gemma3-4b 55.0 seen /
  46.4 predicted, gemma3-12b 93.8 / 85.9 (a 3-agent rate makes the prediction low by Jensen, so seen ≥ predicted is
  expected; no sign of correlated errors beyond the per-puzzle rate).
- By the team's vote the gain mostly goes: gemma3-4b vote − one agent +8.8 [−10.0, +26.2] (13/8), gemma3-12b +12.5
  [+2.5, +23.8] (6/1, p = 0.125). As H1 said, disagreement pays with an oracle (any), not with a vote.
- So H1 carries to a second task: the silenced gain is disagreement times accuracy. At 4×2 with all clues it can be
  tested on Gemma only: both Qwens solve 95–100% alone.
- Status: **open** (Qwen needs harder 2-category puzzles, e.g. `direct: false`, no "X lives in ..." clues; HANDOFF
  section 7). Calibration prepared 2026-12-14 (`puzzle_hard_calibration`: minimal sets of 9–10 clues instead of 5–7).

### F88. H2 half holds on puzzles: talk pulls agents together, but toward the right answer, and costs nothing
- Clues all, talk − silenced by puzzle, any agent at the end: gemma3-4b +5.0 [−7.5, +17.5] (5/3), gemma3-12b −2.5
  (0/1), qwen3-8b 0, qwen3-4b 0 (ceiling). Vote +2.9 [−12.9, +19.6] / −2.5 [−11.2, +5.0].
- Talk converges (modal share at the end, talk − silenced: gemma3-12b **+13.3 [+8.3, +18.3]**, 26/5; gemma3-4b +8.3
  [0.0, +15.8], 24/11) and the agents end more often right: gemma3-12b **+10.0 [+2.5, +16.7]** (25/7), gemma3-4b +7.1
  [−2.9, +17.1] (18/13). By round, agents right talk / silenced: gemma3-12b 65.0 / 82.1 / 87.9 vs 65.8 / 77.1 / 77.9;
  gemma3-4b 31.2 / 40.4 / 45.4 vs 30.0 / 32.5 / 38.3. Changes per run wrong → right / right → wrong: gemma3-12b
  1.50 / 0.17, gemma3-4b 1.82 / 1.10; 64–92% of changes copy a teammate's answer.
- So the convergence part of H2 holds (F69 again) but its cost does not: on WordCraft talk cost −7.9 points (F69), here
  0 to +5. A guess, not tested: every agent can check a teammate's puzzle answer against the clues it holds, while a
  WordCraft pair cannot be checked without playing it, so copying here selects right answers. The oracle gain stays
  with the silenced team for gemma3-4b (any 80 vs 85 talk: no loss either).
- Status: **open** (Qwen untestable at 4×2 with all clues; F69's "puzzles, H2" part is answered for Gemma).

### F89. Split clues: talk pools nothing, the share instruction pools for Qwen3-4B and Gemma3-12B (90–95%), barely for Qwen3-8B (32.5%), not for Gemma3-4B
- Split silenced solves 0–2.5% (qwen3-4b 0, qwen3-8b 2.5, gemma3-4b 0, gemma3-12b 2.5), at or below an ideal guessing
  team that picks uniformly among the solutions its own clues leave (3.5%): H4 holds, nothing is recalled.
- Split talk − split silenced: 0, −2.5, +2.5, −2.5 (at most one puzzle each way). H3 fails without the instruction:
  talk alone pools nothing on puzzles, for any model (on WordCraft with made-up names, talk gave +17.5 to +45, F61).
- Share − split talk, any agent: qwen3-4b **+95.0 [+87.5, +100]** (38/0), gemma3-12b **+90.0 [+80.0, +97.5]** (36/0),
  qwen3-8b +32.5 [+17.5, +47.5] (13/0, p = 0.0002), gemma3-4b −2.5 (0/1, it solves 0%). Vote +68.8 / +63.7 / +14.6 / 0.
- Against one agent holding every clue: share − one agent, any: qwen3-4b −5.0 [−12.5, 0.0] (0/2), gemma3-12b +5.0
  [−7.5, +20.0] (5/3), qwen3-8b **−62.5** (0/25), gemma3-4b −40.0 (0/16); by vote −31.2 (0/14), −21.2 (4/14), −80.4,
  −40.0. Pooled teams reach the single holder by any agent only for Qwen3-4B and Gemma3-12B, and lose by vote (the
  team does not converge: modal share at the end 0.63 / 0.58).
- So H3's "if holders tell": telling has to be asked for; and its "growing with model size" fails within Qwen
  (Qwen3-8B, the best pooler on WordCraft, F43 / F66 / F70, is far behind Qwen3-4B here). F90 has why.
- Status: **open**.

### F90. Why pooling fails on puzzles: receivers ignore told clues unless asked to share, and Qwen3-8B treats its own clue as the only one
- From the logs (k28 part 3; a clue is told when its sentence is quoted in a message of rounds 1–2; uptake = the
  agent's last answer satisfies a teammate's clue). Without the instruction holders quote 33.4% of clues (qwen3-4b),
  16.0% (qwen3-8b), 3.4% (gemma3-4b), 0.4% (gemma3-12b); most messages say "I've deduced the solution based on the
  given clue". The clues that are told are not used: kept in the receivers' last answers 40.8% vs 41.3% for untold
  clues (qwen3-4b), 36.1% vs 36.8% (qwen3-8b): told = untold.
- With `share_clues` every clue is quoted (gemma3-4b 41%) and receivers keep a told clue: qwen3-4b **86.9%**,
  gemma3-12b **87.6%**, qwen3-8b **46.2%**, gemma3-4b 39.2%. Paired by puzzle against the same (agent, clue) in split
  silenced, where nobody tells it (33% by chance): +54.0 [+48.0, +59.7], +54.2 [+49.6, +58.9], **+12.9 [+7.2, +18.8]**,
  +14.4 [+8.5, +20.9]. Agents keep their own clue 91–100% (gemma3-4b 83%).
- Qwen3-8B: in **56%** of its round 2–3 completions in share the reasoning calls its clue the only one (qwen3-4b 5%,
  gemma 0–1%), e.g. round 3, after all five clues were posted twice: "The only clue provided is that 'Carla lives in
  the red house.'" (share qwen3-8b rep 0, agent_01, the same answer in all three rounds). It reads "Your clues" as all
  it knows and messages as opinions; Qwen3-4B lists the teammates' clues in its reasoning (94% of them echoed in round 3).
- Prompts: split talk's receivers read "the other players were told other clues"; share adds only a sender line
  ("use your message to tell them what your clues say"). No line tells receivers that clues in messages are true and
  binding (the puzzle twin of `use_notes`, which changed nothing on WordCraft, F42).
- So F67's limit carries over in a new form: on WordCraft a told recipe moved only the receiver that could play it in
  one step; on puzzles a told clue is used only once the share line frames messages as clues, and Qwen3-8B does not
  take it even then. Pooling here is a receiver problem first.
- Changes: a receiver line for split puzzles ("Clues in other players' messages are true: combine them with yours"),
  share + that line on qwen3-8b and gemma3-4b first (F42 predicts nothing; Qwen3-8B's "only clue" is the test).
- Status: **open** (the receiver line `task.use_clues` is prepared in `puzzle_use_clues`, 2026-12-14).

### F91. steer_uncertainty: the design checks out; the first estimator was biased by the shared seeds, the plug-in one is exact at the null
- Checks (k26 part 2): plain replays diversity_screen t1.0 on main's targets, qwen3-4b 480 / 480 agents, llama 453 /
  480 (float16 drift, F69); one steering seed per direction index, the same at both alphas and in all three models;
  each agent's sampling seed equal to its plain twin in 11,520 / 11,520 steered agent-runs per model; every plain run's
  12 round-0 prompts are identical (360 / 360 runs: one distinct prompt). qwen3-8b has 119 targets (rep 23 depth 1:
  no agent gave a valid pair).
- Estimator (the review's point, section 3): with shared seeds a vector that changes nothing gives 8 copies of the same
  12 answers, so the plug-in between-direction entropy is exactly 0, and k26's first version (Miller-Madow on pooled
  n = 96 and within n = 12) subtracted ≈ 7(K−1)/192 nats for K distinct answers. Its bias correlates with K at −0.78 /
  −0.81 (qwen3-4b / llama, a0.4); it halves Llama's between part at a0.4 (0.07 vs 0.14 nats) and is negative on 11 of
  its targets; Qwen, with few distinct answers, is barely affected. k26 now uses plug-in entropies.
- Decomposition (plug-in, nats, total = within + between): a0.4 qwen3-4b 0.39 = 0.23 + 0.15, llama 0.98 = 0.84 + 0.14,
  qwen3-8b 0.39 = 0.23 + 0.16; a0.8 0.74 = 0.31 + 0.43, 1.13 = 0.87 + 0.27, 0.73 = 0.30 + 0.42. At a0.4 the 8
  directions give the same answers on 36 / 120 (qwen3-4b) and 33 / 119 (qwen3-8b) targets. Paired flips (an agent's
  steered answer differs from its own plain one) 0.15 / 0.26 / 0.15 at a0.4, 0.32 / 0.39 / 0.31 at a0.8.
- Doses differ: at a0.8 the per-direction flip rate spans 0.21–0.46 (qwen3-4b), 0.31–0.57 (llama), 0.23–0.46
  (qwen3-8b), so part of "between" is how hard each random direction happens to push (review, section 3).
- Cost: steered − plain agents right at a0.8, by target: qwen3-4b −3.6 [−7.9, +0.7], llama −3.3 [−5.6, −1.2],
  qwen3-8b **−6.6 [−10.4, −2.7]**; at a0.4 −0.8 to −1.3, n.s.
- Not needed but cheaper and exact: since all 12 agents see one identical round-0 prompt, the distribution over pairs
  under each direction can be computed by teacher forcing (`steer_score.py`'s machinery, every inventory pair) with no
  sampling: exact within / between entropies and per-direction doses for 120 targets × 17 conditions in a GPU-hour or
  two. Worth it only if the decomposition itself becomes a result; F92 does not need it.
- Status: **closed** (estimator fixed; the exact computation is optional).

### F92. F85 holds on 120 targets with fixed directions: stability under random steering adds nothing to agreement as a correctness signal
- Confidently wrong is common: agreeing targets (>= 11 / 12 on one pair) with a wrong reference qwen3-4b 52 of 88,
  qwen3-8b 37 of 83, llama 9 of 26.
- AUROC for "plain modal pair right", all targets [95% by target]: qwen3-4b confidence 0.43, agreement 0.47,
  stability 0.48 / 0.45 (a0.4 / a0.8), −flips 0.48 / 0.46, −between 0.47 / 0.50: nothing. llama agreement 0.58
  [0.48, 0.69], stability 0.61 / 0.61, −flips 0.55 / 0.60, −between 0.54 / 0.54. qwen3-8b agreement **0.60 [0.51,
  0.68]**, stability 0.62 / 0.59, −flips **0.64 [0.54, 0.73]** / 0.60, −between 0.61 / 0.62, confidence 0.51.
- What the perturbation adds, AUROC(measure) − AUROC(agreement), paired by target, all / agreeing targets: qwen3-4b
  −0.02 to +0.03 (intervals about ±0.09 / ±0.13); llama −0.05 to +0.03 / −0.09 to −0.04 (agreeing: 26 targets,
  ±0.2); qwen3-8b −0.01 to +0.04 / +0.03 to +0.06 (upper bounds +0.13 / +0.18). No interval excludes 0; gains above
  about +0.15 (all targets) are excluded for the two Qwens.
- Agent level, on targets where some plain agents are right and some wrong: Llama's wrong agents flip more than its
  right ones (a0.4 0.36 vs 0.28, +0.08 [+0.03, +0.14], 51/30 targets, p = 0.026; a0.8 +0.08 [+0.02, +0.13], p = 0.27);
  Qwen none (qwen3-4b −0.01 / −0.03; qwen3-8b −0.03 / −0.10: its right agents flip more). Llama's wrong answers are
  its minority samples, so this is agreement again at the agent level.
- By depth as in F85: qwen3-4b depth 1 0.51–0.61, depth 2 0.34–0.47 for every measure (at depth 2 the pair the agents
  agree on is more often wrong).
- So on three models and 120 targets, with directions fixed and seeds paired, an answer that survives random steering
  is no more often right than one that the agents agree on: the perturbation measures how firmly the model holds an
  answer, the same thing agreement measures, not whether the answer is right. For the tutor's question: random
  activation steering at these strengths does not separate epistemic from aleatoric uncertainty in a way that helps
  here. Gemma not run.
- Status: **closed** (F85 confirmed and closed with it).
