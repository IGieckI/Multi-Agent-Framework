# Analysis scripts

Run from the repo root with the system python (needs numpy; no networkx, no venv), passing this folder:

    python3 docs/analysis/<script>.py docs/analysis

| script | what it computes | findings |
|---|---|---|
| `lib.py` | helpers: `load`, `index` (key a runs.csv by columns), `mean`, `boot` (paired bootstrap, `cluster=` resamples by target), `fmt`, `sign_test` (exact, on discordant pairs) | all |
| `sim_random.py` | simulated random agents on the main targets (run as `python3 docs/analysis/sim_random.py`) | F30 |
| `rb.py`, `rb2.py` | random-baseline grid rates; shortcut targets over 200 reps (writes `short200.json`); LLM − random paired | F31, F32 |
| `short.py`, `m1.py` | shortcut targets in main/hints (writes `shortcuts.json`); F16/F18 without them | F32 |
| `h1.py` – `h5.py` | hints grid: rates, paired contrasts, shortcut split, note use from the logs, decoys, refusals | F33–F36 |
| `k1.py`, `k2.py` | hints2 + hints2_share: rates and contrasts; who tells and who acts, from the logs | F37–F40 |
| `k3.py`, `k4.py` | hints2_use, hints2_8b, hints2_8b_share: rates and contrasts (with hints2 / hints2_share); who tells, what a receiver does once told | F42–F44 |
| `k5.py`, `k6.py` | hints2_12b(_share), hints2_8b(_share) on 80 targets: rates and contrasts; who tells and who uses (`k4.py` keeps the first 40 targets) | F46, F47 |
| `k7.py` | hints2_made vs hints2 / hints2_8b: success and remake share with the made line | F48 |
| `k8.py`, `k9.py` | mixed / mixed_hints vs main / hints2: mixed − each model, expected success of a silenced mix, herding, holders' family | F49 |
| `k10.py` | confidence and team size: agreement of silenced agents' first answers, token confidence (rescored or logged), 12 vs 6 vs 3 agents; rescore check against confidence_check; size12's token confidence vs agreement, correctness and gain | F55–F57 |
| `k11.py` | sequential and chain turns (chain, chain_hints) vs parallel fully connected and silenced; cascade measure | F63 |
| `k12.py` | the review's grids: share + publish_on_no_op, results / messages only, prompts v3, renamed items; contrasts with exact sign tests, who tells / is told / plays, who solves, remake share | F58–F62 |
| `k13.py` | adoption and copy measures against a silenced baseline (would-be inbox: teammates' previous-round actions; copies against every teammate), talk − silenced for main, followup, mixed; chain6 vs parallel copies | F64 |
| `k14.py` | renamed_made(_share) vs renamed(_share): made − not made by model, cell and version, remake share; the token-matched single agent (steps, distinct pairs, when it solves); share − one agent / − token-matched; who tells and plays | F65, F66 |
| `k15.py` | counterfactual scores (`run_counterfactual/`): validation against the rescore and the line ending; a told path recipe, orig / drop / no messages; main: orig vs another target's messages vs none vs no results | F67 |
| `k16.py` | diversity_screen, diversity: first-round agreement and accuracy per variant, silenced gain vs F55, talk − silenced, replay check | F68, F69 |
| `k17.py` | renamed_made_shuffle against renamed_made(_share): success, remakes, the single agents' play | F70 |
| `k18.py` | steering scores (`run_steer/`, scripts/steer_score.py): a told pair's vector vs its controls and the text, a teammate's state added or replacing, repel / attract / random on teammates' pairs; strength chosen on even replicates, reported on odd; Gemma's rescore with `k18.py docs/analysis run_steer_gemma` | F72–F74, F77 |
| `k19.py` | steer_noise_screen (and steer_noise_screen_gemma) vs diversity_screen: first-round right, modal share, answering, predicted gain per noise strength; noise - t1.0 by target | F75, F79 |
| `k20.py` | text against vector on the path's recipes: why the one-step case is out of the vector's reach (log P by subset and starting depth, `run_steer/attract`); the `plan` scores (recipe_text, plan_text, told / path / random vectors); part 3: paired contrasts of the plan scores (`python3 docs/analysis/k20.py docs/analysis run_steer run_steer_plan run_steer_gemma`) | F76, F78 |
| `k21.py` | puzzle_pool, puzzle_pool_share: rates per arm (clues all / split x talk, silenced, one agent; share), an ideal silenced split team from `solutions_left`, paired contrasts by puzzle, answer changes, clues stated by their holder in messages (a word test: also counts answers written into messages) | F87–F89 |
| `k22.py` | puzzle_recal (1536 tokens) vs puzzle_calibration (768): first answers cut, format failures, agents right, right among answers, any of 6, vote, tokens and seconds per call; 1536 − 768 by puzzle | F80 |
| `k23.py` | steer_repel, steer_repel_llama (later steer_repel_gemma, steer_avoid_talk): checks (replay, round 0, steered calls), success per arm and paired contrasts (repel / repel_text / random / attract − silenced, − talk), what agents play from round 1 (teammates' previous pairs, own repeats, new pairs) | F81 |
| `k24.py` | steer_attract, steer_notes vs renamed_made(_share): told / notes uptake rebuilt from the logs (path recipes vs decoys), the two-step agent, round 1 with the same inbox (told vs text), success contrasts | F82, F83 |
| `k25.py` | steer_noise (later steer_noise_gemma) vs diversity: silenced team, agent rate, gap vs F55's prediction (H1), talk − silenced and modal share by round (H2) | F84 |
| `k26.py` | answer stability under random steering as an uncertainty signal: AUROC of confidence, agreement, stability, flips for "modal pair right"; part 1 the existing screens, part 2 steer_uncertainty(_gemma): checks (replay, seeds), plug-in within / between-direction entropy (the Miller-Madow version printed with its bias), per-direction dose, steered − plain accuracy, flips of right vs wrong agents, AUROC − agreement's by target | F85, F91, F92 |
| `k27.py` | steer_repel: how often the steering line lists only pairs the agent itself already played, and own replays after own-only vs new-pair lines | F86 |
| `k28.py` | puzzle_pool(_share) part 2: runs.csv checked against the logs, deals equal across arms; H1 (first-round modal share, F55's prediction in and out of sample, silenced − one agent); H2 (modal share and agents right by round, talk vs silenced); clue uptake (clues quoted in messages, told vs untold teammate clues kept in the last answer, share vs split silenced by puzzle) | F87–F90 |
| `pagedata.py` | chart data for the results page (writes `pagedata.json`) | page |

`short200.json` keys are `"depth,distractors,replicate"` → whether the target has a shortcut (F32); use it to report
depth-2 results of main / followup / random_baseline / hints without shortcut targets.
