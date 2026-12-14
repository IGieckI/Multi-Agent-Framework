# Handoff: state of the project and plan (2026-12-14)

For a new Claude session picking up this work. Read this file, then `FINDINGS.md` (92 numbered findings with their
evidence and status), then `docs/LITERATURE_2026-11-22.md` (the related work checked so far),
`docs/HYPOTHESES_2026-12-01.md` (what the diversity and puzzle grids test) and `docs/STEERING_2026-12-04.md`
(communication by activation steering: assessment, literature, experiments S0–S5).

**State on 2026-12-14: the next five grids are prepared (section 7, "Prepared 2026-12-14"), not run, not
committed.** New code: `task.use_clues` for puzzles (a receiver line under the messages of split-clue agents, F90) and
two steering sources for F86's controls, `own_actions` ("You already tried ...") and `reminder` (a text line with no
pair). Grids: `puzzle_use_clues` (160), `puzzle_hard_calibration` (60, `direct: false`), `steer_text_controls` (480,
Qwen, isolated and talking teams; replaces `steer_avoid_talk.yaml`, deleted), `steer_repel_gemma` (now with the two
controls, 480 distinct runs) and `steer_noise_gemma` (80, unchanged). steer_uncertainty_gemma left out (F92).

**State on 2026-12-13 (later): puzzle_pool, puzzle_pool_share and steer_uncertainty analysed (F87–F92).** Scripts
k21 (checked against the logs: runs.csv's solved_any and first-round accuracy match the `env_step` answers in 1,120 /
1,120 runs, deals equal across arms), new k28 (H1, H2 by round, clue uptake), k26 part 2 with a fixed estimator.
Puzzles 4×2: with all clues both Qwens solve 95–100% alone, so H1 / H2 are testable on Gemma only; there H1 holds
(silenced team − one agent gemma3-4b +40.0, gemma3-12b +15.0, as F55 predicts; F87) and talk converges agents toward
the right answer without cost (F88). Split clues: talk pools nothing (0 for every model); the share instruction gives
qwen3-4b 95%, gemma3-12b 90%, qwen3-8b 32.5%, gemma3-4b 0% (F89), because receivers ignore told clues unless the share
line frames messages as clues, and Qwen3-8B calls its own clue "the only clue" in 56% of later turns (F90).
steer_uncertainty: seeds and replay check out; the Miller-Madow between-direction entropy was biased by the shared
seeds (k26 now plug-in; F91); on 120 targets stability, paired flips and the between part add nothing to agreement as a
correctness signal (AUROC differences −0.05 to +0.06; F85 confirmed and closed; F92). Still in the queue: the three
grids of 2026-12-09 (steer_avoid_talk needs F86's control arms first) and steer_uncertainty_gemma (F92 makes it
optional). Next proposals in section 7 ("Done 2026-12-13"). Not committed.

**State on 2026-12-13: puzzle_pool, puzzle_pool_share and steer_uncertainty finished; the purge struck again.**
Evaluated on giano, 0 unfinished, 0 broken: puzzle_pool 960 (block 7 = 78326_7), puzzle_pool_share 160 (78327_1-3),
steer_uncertainty 6120 (gate 78337 units 0/60, blocks 78338_0-3 rtx2080, 78339_4-5 L40). Downloaded to
`run_puzzle_pool/`, `run_puzzle_pool_share/`, `run_steer_uncertainty/` and checked: events = summaries = distinct
run_dir (960, 160, 6120), unfinished 0, every downloaded .out ends with "0 failed runs". Commits: puzzle_pool c93ac75
clean 271 / dirty 89 (from 2026-12-07), c28ae98 dirty 480, df8d567 dirty 120; share c93ac75 clean 40, df8d567 dirty
120; steer_uncertainty df8d567 dirty 6120. "Dirty" is `git status --porcelain` non-empty: untracked one-off outputs in
the repo root since 2026-12-07 (n3_disk.out, ecc_n1.out: the local `.gitignore` now ignores `/*.out`, not yet pushed)
and files deleted by the purge that these runs do not use (a missing file they used would have crashed them). Same
code; the outputs stand. steer_uncertainty_gemma: gate
78340 passed (2 runs), the full block 78341_0 died at Python import on slurmng-n2 (2026-12-13 02:49). Not submitted:
steer_avoid_talk, steer_repel_gemma, steer_noise_gemma. Cause: the 40-day purge deleted 36 tracked files of the main
checkout (`framework/provenance.py`, `framework/comm/*.py`, configs, prompts v1, ...; imported every run, so only
their `.pyc` was read) and at least one loose object in `.git/objects` (pilot.yaml's blob, so `git restore` failed on
it; the other 35 were restored). Running jobs were unaffected. Repaired the same day: `git fsck` found 18 missing
or broken objects (old pilot-era blobs, trees, commits); `git fetch --refetch origin` (236 MB), `git restore
configs/experiments/pilot.yaml`, `git gc`: fsck 0, status clean, one pack. If it happens again: same three commands.
Done locally (not committed, not on giano yet): `scripts/slurm/keep_files.sh`, sourced by all four sbatch scripts after
the venv: stops the job if a tracked file is gone (`git ls-files --deleted`, in the job's checkout and the main one),
reads framework / scripts / configs / prompts and every `.py` of the venv and the uv Python (resets the purge clock),
then checks `import encodings, torch, framework.engine.engine`. Tested on CPU with a stub python (main checkout,
sparse clone, broken python, deleted file). It only helps while jobs run: after a pause of weeks, check first.

**State on 2026-12-11: critical review of the steering line, `docs/STEERING_REVIEW_2026-12-11.md` (F86, `k27.py`).**
F81's repel line mostly repeats the agent's own tried pairs (65% of turns) and cuts own replays as much without new
content: a reminder, not communication; own-line and content-free control arms are needed (also for
`steer_avoid_talk`). F82/F83's "items, not pairs" follows from the token-mean vector injected at every token; untested:
a vector from the working text line at the last prompt token. `steer_uncertainty`: biased between-direction entropy
(Miller-Madow with shared seeds) and computable exactly by teacher forcing: hold queue item 3. Notes only, nothing
implemented.

**State on 2026-12-10 (later): the stability idea is implemented and its grids prepared (F85).** `k26.py` part 1 on
the existing screens: stability under random steering does not predict whether the agents' modal pair is right (AUROC
0.42–0.56, as agreement and confidence; F85). The clean test (8 fixed team-wide directions × 12 samples, 120 targets,
confidence logged; new run config option `steering.redraw: team` + `direction`) is `steer_uncertainty` and
`steer_uncertainty_gemma`, ~95 GPU-hours, commands in section 7 ("Prepared 2026-12-10"). Checked statically: every
old grid expands as at HEAD, the direction seed is one per index across agents, rounds, replicates and models; k26
part 2 tested on relabelled screen runs. **Committed and pushed** (`origin/main` = `df8d567`: the three grids of
2026-12-09, the steer_uncertainty code, grids and k26, F77–F85 with k21–k25 and this file); not run. Not committed:
the downloaded `run_*/` folders of the second round (the user commits those), `.gitignore`, `docs/downloaded_papers/`,
`framework/mail.txt`, `slurm-guide.md`.

**Queue for giano (2026-12-10), in this order.** Pull only while `squeue -u $USER` is empty (F41). If it is empty
now, pull first and submit all of it: `df8d567` changes nothing the puzzle runs use (only the steering seed for
`redraw: team`), so their provenance changes but not their outputs.
1. puzzle_pool block 7 and puzzle_pool_share blocks 1–3 (section 3, "Resubmission after the rebuild"); when they end,
   evaluate, download, run k21, then delete `$MAS_SCRATCH/{python,venvs/mas,venvs/uv}.purged`.
2. `git pull` if not done (brings `df8d567`), then the small grids of 2026-12-09: `steer_avoid_talk`, `steer_repel_gemma`,
   `steer_noise_gemma` (section 7, "Next (2026-12-09)").
3. `steer_uncertainty` / `steer_uncertainty_gemma` (~95 GPU-hours, section 7, "Prepared 2026-12-10"). F85 was
   negative offline, so the user may cut them to one alpha per model (halves the cost) or send them after 2.
At most 3 jobs run at once; the rest wait in the queue.

**State on 2026-12-10: giano's Python environment was purged and rebuilt.** The 40-day scratch purge deleted the
`.py` sources of the uv Python (`$MAS_SCRATCH/python`), most of the venv and 8 empty `framework/**/__init__.py` of the
main checkout (section 3, "Scratch purge"). The puzzle_pool / puzzle_pool_share resubmission of 2026-12-09 (arrays
78257 = puzzle_pool blocks 3–7, 78259 = puzzle_pool_share blocks 1–3) lost the last four blocks to start: puzzle_pool
block 7 and puzzle_pool_share blocks 1–3 died at Python startup (`No module named 'encodings'`, all on slurmng-n2);
puzzle_pool blocks 3–6 finished with 0 failed runs (78258 n4, 78286 n2, 78287 n4, 78296 n3), with a dirty checkout
recorded in their `meta.json` (the 8 missing `__init__.py`; same code otherwise). Rebuilt the same day with the
recorded versions (Python 3.11.18, torch 2.11.0+cu128, transformers 5.22.0, accelerate 1.15.0, sentence-transformers
6.2.0, numpy 2.4.6, pydantic 2.14.2), `git restore framework/`, `download_models.py` for the five models (small files
and the encoder re-fetched). Next on giano: resubmit puzzle_pool block 7 and puzzle_pool_share blocks 1–3 (commands
in section 3), then delete `$MAS_SCRATCH/{python,venvs/mas,venvs/uv}.purged`. The three grids of 2026-12-09
(`steer_avoid_talk`, `steer_repel_gemma`, `steer_noise_gemma`) were pushed later the same day (`c8307f3`).

**Tutor exchange, 2026-12-10.** The user reported the steering results (F81–F84) to the tutor, who linked random
steering to papers that use it to separate epistemic from aleatoric uncertainty, and noted that decoding-time
methods (temperature) sample the same distribution while prompts and steering change it. The user's reply proposes a
new offline test, answer stability under random steering as an uncertainty signal (section 7, "Prepared
2026-12-10", F85), and asks the tutor for the papers' references. Sent 2026-12-11 (the tutor works on uncertainty now): *TokUR: Token-Level Uncertainty Estimation for Large Language Model Reasoning*, *To Believe or Not to Believe Your LLM*, and, as a metric, *Detecting hallucinations in large language models using semantic entropy* (not yet read). Earlier in the same thread (2026-12-09/10)
the tutor asked to prefer a smaller task on which many conditions can be mapped over a slower, more
interesting one, and the user answered that the **2-category puzzle** will be the main puzzle task (a 3-category run
of Qwen3-4B takes 30–45 min); this replaces the 4×3 `puzzle_main` proposed below (section 7, Next 2026-12-09, item 1).
The tutor sees steering as a "Pandora's box" (any subset of layers) worth keeping as a window on future work.

**State on 2026-12-09: the second steering round and puzzle_recal analysed (F77–F84).** All downloads checked (section
3). In short: Gemma's vectors are valid at alpha 0.032 but weak, +1.4 to +2.9 nats, with a cliff before 0.125 (F77);
offline, the whole plan written as a message moves the agent that needs two steps more than the vector (Qwen +51 / +60
points), the recipe stated as a fact does not (F78); Gemma noise at 0.032 spreads answers like shuffling (F79);
puzzles at 1536 tokens are no longer cut, 4×3 fits qwen3-4b, qwen3-8b, gemma3-12b, and the two-category answer
format now loses 20–27% of Qwen's turns (F80). Live steering: **the text twin of the repel vector ("others already
tried 'a' and 'b'. Try a different combination.") beats the silenced team, Qwen +17.5 / +25.0 (17/0)**, the vector
does less, Llama's play moves only under the vector without gaining (F81); steering receivers toward what they were
told costs −17.5 / −22.5 (it pushes decoys, F82); notes as vectors carry nothing: the vector moves single items, not
pairs, while the same pairs as a one-line instruction solve 100% without decoys (F83); noise per agent: H1 and H2
again (F84). New scripts k22–k25, k20 part 3. Prepared (not submitted, section 7 "Next (2026-12-09)"):
`steer_avoid_talk`, `steer_repel_gemma`, `steer_noise_gemma`. puzzle_pool blocks 3–7 and puzzle_pool_share 1–3 still
run on giano (k21 waits for them). Not committed.

**State on 2026-12-05 (evening): second round prepared, not yet submitted.** The user wants steering tested as a
main line, not a side one. Prepared (section 7, "Next (2026-12-05, second round)"): `steering.via: text` (the
vector's text twin: the same pairs on the same turns as one prompt line); `mates_notes` skips notes whose result the
agent holds; `steer_score.py --experiments plan` (a clean recipe message and the whole plan against the vectors);
live grids with strengths from k18: `steer_repel` (qwen3-4b, qwen3-8b, L0.67 a0.5, + `repel_text`),
`steer_repel_llama` (L0.5 a1: at L0.67 Llama's vector is not directional), `steer_attract`, `steer_notes` (+
`notes_text`, no-decoy arms, silenced); puzzles: `puzzle_recal` (3×3, 4×3, 1536 tokens, Llama out, gemma3-12b in),
`puzzle_pool` / `puzzle_pool_share` (4×2: clues all / split / split + share). New analysis: F76 (`k20.py`: a vector
adds a near-constant +9 to +15 nats, text +18 to +25 only to the agent that can use the pair now, so the one-step
case of F72 is out of the vector's reach), F70 and F65 logs. Corrected Llama / Qwen3-8B counterfactual scores copied
into `run_counterfactual/` (old ones in `run_counterfactual_oldending/`). Report v3 (`docs/report/report_v3.typ`,
23 pages: v2 + sections for F68–F76, `build.py --v3 --pdf`). Checked: every grid expands (old ones unchanged),
via text by calling the engine's `steer_request` / `guarded_prompt` with a mock backend (no run), plan `--dry` on 640
local runs. Not committed, not pushed (commit lines in section 7).

**State on 2026-12-05.** All steering jobs of 2026-12-04 finished and were downloaded: the scores of logged turns to
`run_steer/` (from MAF-tools' `runs_steer/`; attract / state / repel files per model as expected: 120 / 80 / 40 for
qwen3-4b, gemma3-4b, qwen3-8b; 40 / 0 / 40 llama; 80 / 80 / 0 gemma3-12b) and `steer_noise_screen` to
`run_steer_noise_screen/` (480 runs, 0 unfinished). Analysed with `k18.py` (scores) and `k19.py` (screen, new):
**F72–F75**. In short: a pair's vector forces the agent toward that pair, any pair, decoys included (F72); a
teammate's state carries nothing (F73, closed); repelling teammates' pairs works for Qwen and Llama, and a text
"try something different" line does as much for Qwen and Gemma (F74); noise spreads Qwen's answers at some accuracy
cost (F75). **Every Gemma steering number is invalid**: vectors were scaled by the residual's norm at the prompt's
last token, a massive-activation token in Gemma (19k–67k vs 7–155 in Llama / Qwen), so even alpha 0.1 breaks it.
Nothing runs on giano. **Next** (section 7): (a) rescore Gemma with alphas 0.002–0.032; (b) re-screen Gemma noise
with the same small alphas; (c) `steer_noise` for qwen3-4b and llama at alpha 0.8; (d) a text "avoid" task option,
then `steer_repel` with the two Qwens; (e) `steer_notes` (no-decoy arms) and `steer_attract`, Qwen only.
Prepared later on 2026-12-05 (not yet submitted): (a)–(c), see section 7 "Next"; `steer_noise` now has alpha 0.8 and
qwen3-4b, llama3.2-3b only; new grid `steer_noise_screen_gemma`; k18 takes the scores' folder as a second argument,
k19 reads the Gemma screen too.

**State on 2026-12-04.** Prepared (not run): communication by activation steering, `docs/STEERING_2026-12-04.md`.
Scoring of logged turns with vectors (S0–S3: `scripts/steer_score.py`, output `runs_steer/` in MAF-tools, analysis
`docs/analysis/k18.py` on the downloaded `run_steer/`), the run config's `steering` (engine, hf_local,
`framework/agents/backends/steering.py`) and five grids: `steer_noise_screen` (S5, can run now), `steer_repel`,
`steer_attract`, `steer_notes` (S4: set layer and alpha from k18 first), `steer_noise` (set alpha from the screen).
`scripts/counterfactual.py` now imports its log helpers from `scripts/turnlog.py` (dry output identical); `--cells`
takes comma-separated alternatives. The puzzle_main decision (below) is still open.
Submitted 2026-12-04 on `3b39d2b`: scoring gate 77834 (qwen3-4b, `--limit 1`, output `runs_steer_gate/`: passed,
check 0.047 nats), full scoring 77835 (qwen3-4b) and 77836 (llama3.2-3b) on rtx2080; screen gate 77840 (passed) and
blocks 77841_0-1 (rtx2080). The L40 jobs 77837-77839 and 77842 failed at model loading on **slurmng-n1: uncorrectable
ECC error** (a GPU fault, not the code); resubmitted with `--exclude=slurmng-n1.cs.unibo.it` (Slurm needs the full
name): 77845 gemma3-4b, 77846 qwen3-8b, 77847 gemma3-12b (scoring), 77848 (screen block 2). Exclude that node from
L40 jobs until the admins fix it.

**State on 2026-12-03.** The four grids of 2026-12-01 ran on `776e84b` (array jobs, gates first: puzzle_calibration
77687, 77689, 77690; diversity_screen 77691–77693; diversity 77694–77696; renamed_made_shuffle 77697–77699), were
downloaded and analysed: F68–F71 (`k16.py`, `k17.py`). The counterfactual rescore ran
(llama 77684, 77685; qwen3-8b 77686; qwen3-4b 76907 used the superseded `0df47e7` and is not used) and F67 is closed.
The corrected scores are in `run_counterfactual_new/`; `run_counterfactual/` still holds the old Llama and Qwen3-8B
ones until they are copied over. **Next**: choose `puzzle_main`'s size and models (F71: re-measure 3×3 / 4×3 with a
larger `max_tokens` first), then the report sections for F68–F71.

**State on 2026-12-01.** The tutor (reply to the v2 report) agreed to induce diversity as a control (same prompt vs
different prompts per agent, temperatures, watching the output's randomness) and asked for a second task to see
whether the conclusions generalise. Prepared (section 7, "Prepared on 2026-12-01"): per-agent personas, inventory
shuffling, a `variants` axis for grids, a second task (`framework/tasks/puzzle`, logic-grid puzzles with clues dealt
among agents), and the grids `diversity_screen`, `diversity`, `renamed_made_shuffle`, `puzzle_calibration`
(`puzzle_main` waits for the calibration). Checked locally by expanding the grids and mock runs only. The report was
rewritten by the user on 2026-11-29: each section's bullets became a *Risultati* paragraph plus *Da provare*; the
related-work and "Prossimi passi" sections were removed (the latter kept in `docs/report/prossimi_passi_v2.md`); the
PDF is 19 pages, sections 1–22.

**State on 2026-11-26.** Every grid through 2026-11-22 is finished, downloaded and analysed (F1–F67): renamed_made
and renamed_made_share gave F65 (the made line recovers renamed Qwen) and F66 (the share team beats a token-matched
single agent), the counterfactual scores F67 (a told recipe moves the receiver that can use it; messages act by
content). The report's v2 (`docs/report/report_v2.pdf`, 21 pages) covers F1–F67. Nothing runs on giano. **Next**: the
counterfactual scores of llama3.2-3b and qwen3-8b are wrong in level (line ending, F67) and must be rescored with the
corrected `scripts/counterfactual.py` (section 7, Next 1). Not committed: everything since `0df47e7` (k14, k15, F65–F67,
the report, the `answers()` fix) and the downloaded `run_*/` folders since 2026-11-07.

## 1. The project

A framework for running teams of small open LLM agents on **WordCraft** (Little Alchemy 2: combine two inventory items
to make new ones; reach a target item within a few rounds) under different **communication protocols**, and comparing
each team with baselines derived from the same config (no links, a temperature sweep, one agent, one agent with the
team's token budget). The research question: does communication between agents help, and when?

## 2. Repository map

| path | what it is |
|---|---|
| `framework/engine/` | the run engine (`engine.py`), run config (`config.py`), budgets (`budget.py`), token usage |
| `framework/comm/` | protocol compiler (roles, structures, sharing rules, channels), message bus, summaries |
| `framework/agents/` | prompt segments, answer parsing, `backends/hf_local.py` (HF transformers, batch 1; optional steering per call), `backends/steering.py` (steering hook, activation recording, cached chunk scoring), `backends/mock.py` (random agents: grid models `mock`, with replacement, and `mock_norepeat`, which never repeats a tried pair nor one a teammate reported invalid), `backends/team.py` (mixed teams: one backend per agent, `engine.agent_models`) |
| `framework/tasks/wordcraft/` | the task: env, recipes, task generator (`tasks.py`, with `deal_notes` for private notes), prompt builder (`prompt.py`), metrics (incl. `own_note_use`, `others_note_use`) |
| `framework/baselines.py` | the derived versions: all_independent, all_independent_temp_sweep, one_for_all, one_agent, one_agent_scaled_steps, one_vs_multi_token, one_vs_multi_completion_token |
| `framework/experiment.py` | grids: expand into units (one replicate of one cell, all its versions), shard, run, evaluate; runs that are identical across units run once (`run_key`, `Unit.same_as`) |
| `framework/evaluate.py`, `framework/metrics/` | per-run metrics (`metrics.json`) and tables |
| `scripts/sweep.py` | CLI: `plan` / `run --shard i/n` / `evaluate` a grid |
| `scripts/rescore.py`, `counterfactual.py`, `steer_score.py`, `turnlog.py` | logged turns scored again: token confidence (F56), edited prompts (F67), steering vectors in place of messages (F72–F74); `turnlog.py` holds the shared log helpers; each has a `scripts/slurm/*.sbatch` |
| `scripts/download_models.py`, `scripts/fetch_data.py` | weights into the HF cache (pinned revisions), the recipe file into `data/` |
| `scripts/slurm/` | `env.sh` (scratch paths), `setup_giano.sh` (one-time setup), `sweep.sbatch` (job array) |
| `configs/models/models.yaml` | model registry: HF id, pinned revision, sampling policy; `teams:` mixed teams a grid can name as a model (`mix-qgl`: qwen3-4b, gemma3-4b, llama3.2-3b in turn) |
| `configs/protocols/*.yaml` | protocols; used so far: isolated, fully_connected, fully_connected3, fully_connected_results, fully_connected_messages, fully_connected_failures, star2 (= "star", 3 agents), star6 |
| `configs/experiments/*.yaml` | grids: pilot, prompt_v2_check, main, followup, random_baseline, hints, hints2, hints2_share, hints2_use, hints2_8b, hints2_8b_share (both extended to 80 replicates), hints2_12b, hints2_12b_share, hints2_made, mixed, mixed_hints, hints2_share_pub, hints2_channels, hints2_channels_share, hints2_ex2, renamed, renamed_share, chain, chain_hints, size12, confidence_check, renamed_made, renamed_made_share, diversity_screen, diversity, renamed_made_shuffle, puzzle_calibration, puzzle_main (not run), steer_noise_screen, steer_noise_screen_gemma, steer_repel / steer_repel_llama / steer_attract / steer_notes / steer_noise, puzzle_recal, puzzle_pool, puzzle_pool_share, steer_repel_gemma / steer_noise_gemma / steer_text_controls / puzzle_use_clues / puzzle_hard_calibration (prepared 2026-12-14, not run), steer_uncertainty / steer_uncertainty_gemma (not run), smoke_mock, smoke_hf, smoke_models |
| `prompts/v1`, `v2`, `v2r`, `v3` | templates; v2 differs from v1 only in the WordCraft rules (the example framed as another game); v2r: made-up example, no "real-world intuition" (for `task.rename`); v3: v2 plus the example one round later (F60); select with `task.prompts` |
| `FINDINGS.md` | every finding from results, F1–F85 |
| `docs/results.html` | the results web page (git-ignored, see section 6) |
| `docs/analysis/` | the analysis scripts behind F30–F85 (k1–k26) and the page (`README.md` lists them) |
| `docs/STEERING_2026-12-04.md` | the steering plan: assessment of the idea, literature on latent communication, S0–S5, what was implemented |
| `docs/report/` | the Italian report for the supervisor: v1 `report.typ` (user-edited, through F45), v2 `report_v2.typ` (through F67, sent), v3 `report_v3.typ` (v2 + F68–F76, 2026-12-05); see section 6 |
| `docs/REVIEW_2026-11-11.md` | critical review of F1–F49 and the experiments it proposed (C1–C10, D1–D3) |
| `docs/Communication in LLM-Based Multi-Agent Systems_ ...md` | a deep-research review of the field written without knowledge of this project (metrics M1–M12, ideas A1–C6); its §9 updated with what was checked |
| `docs/LITERATURE_2026-11-22.md`, `docs/downloaded_papers/` | notes on the 17 papers that review left unverified (PDFs alongside): what each says, what it changes here |

Grid features worth knowing: `task` is either axes to cross (`depth: [1, 2]`) or a list of settings
(`- {depth: 1, distractors: 3}`); `sampling.sweep_temperatures` sets the temperature sweep of one grid only;
`budget.show_matched_budget` shows the token-matched agent its remaining tokens instead of the 240-round safety cap;
`task.hints` (none / split / all) and `task.notes` give agents private notes (true recipes; split deals the target's
two recipes to two different agents, the other notes are recipes off the path; a single agent gets both);
`task.decoys: false` drops the off-path notes; `task.share_notes` tells agents that can write messages to tell the
others their notes; `task.use_notes` tells agents that receive messages that the recipes others pass on from their
notes are true and to use them; `task.allow_shortcuts: false` rejects targets with a shortcut (F32); `task.mark_made` lists under the inventory the items
the agent made ("Items you made (already in your inventory): ...", F44). A grid's model may be a team of the registry:
its agents take the members in turn (sorted agent ids), all loaded at once, and `meta.json` records `agent_models`.
Every version, protocol and model of a replicate gets the same target (task seed from seed and replicate), so all
comparisons are paired.

## 3. How experiments run: the DISI cluster

The user runs every command on the cluster and pastes the output or a screenshot; Claude cannot ssh there.
**Never run grids or sweeps on the local machine, not even the CPU-only random agents**: give the user the commands.

- Login node `giano.cs.unibo.it`, user `giacomo.antonelli4@studio.unibo.it@giano.cs.unibo.it` (password). Several
  wrong passwords in a row get the IP refused for a while.
- Home quota 400 MB: the repo, venv (`/scratch.hpc/giacomo.antonelli4/venvs/mas`), HF cache (`.../hf`, with the
  HF login token) and caches all live in `/scratch.hpc/giacomo.antonelli4/` (files not accessed for 40 days are
  deleted). Always `source scripts/slurm/env.sh && source "$MAS_VENV/bin/activate"` first.
- Partitions: `l40` (4 nodes, 48 GB, bf16; usually all taken, waits of days) and `rtx2080` (8 nodes, 11 GB, default,
  float16 only, usually idle). Gemma 3 must stay on L40 (overflows in float16); Qwen3 and Llama 3.2 give the same
  results in float16 (F23). 3-day job limit; **at most 3 running jobs per user** (QOS). `sacct` does not work.
- Code reaches giano by git: push from the local repo, then on giano `git pull` (giano's checkout is clean; if a pull
  ever conflicts, `git fetch origin && git reset --hard origin/main` is safe, nothing is edited there). Pull only when
  `squeue -u $USER` is empty: every run calls `git status` (provenance), and a killed one can leave
  `.git/index.lock` behind (2026-11-07: a lock from 6 Nov 10:01 blocked the pull). If a pull reports the lock and no
  job and no git process runs (`ps -u $USER -o pid,lstart,cmd | grep -w git`), `rm .git/index.lock` and pull again.
- Jobs run offline from the cache (`HF_HUB_OFFLINE=1`): download new models on giano first with
  `python scripts/download_models.py <grid>` and check there is no `FAILED` line (gated Llama/Gemma need the licence,
  granted for this account).
- A new grid: `python scripts/sweep.py plan <grid>` (prints distinct runs), then gate the full job on a few units:
  ```bash
  GATE=$(SWEEP_SHARDS=<units> sbatch --parsable --array=<unit indices> --time=00:45:00 scripts/slurm/sweep.sbatch <grid>)
  sbatch --dependency=afterok:$GATE --kill-on-invalid-dep=yes --array=0-1 scripts/slurm/sweep.sbatch <grid>
  ```
  (units are ordered model → protocol → task setting → replicate; `SWEEP_SHARDS=n` with `--array=i` runs block i of n;
  a re-submission skips runs that already ended; `--partition=rtx2080` overrides the script's `l40`.)
- After a job, on giano: `squeue -u $USER` (empty), `python scripts/sweep.py evaluate <grid>` (must say `0 unfinished`),
  then list the grid's Slurm logs:
  ```bash
  for f in $(grep -l "runs/<grid>/" slurm-sweep-*.out); do echo "$f"; echo "${f%.out}.err"; done > slurm_<grid>.txt
  ```
  Then on the local machine, from the repo root (one password for all copies; re-running an rsync resumes it):
  ```bash
  H=giacomo.antonelli4@studio.unibo.it@giano.cs.unibo.it; R=/scratch.hpc/giacomo.antonelli4/Multi-Agent-Framework
  S=~/.ssh/giano.sock; ssh -fNM -S $S $H; mkdir -p run_<grid>
  rsync -av -e "ssh -S $S" $H:$R/runs/<grid>/ run_<grid>/<grid>/
  rsync -av -e "ssh -S $S" --files-from=:$R/slurm_<grid>.txt $H:$R/ run_<grid>/
  ssh -S $S -O exit $H
  ```
  Check the download before analysing: number of `events.jsonl` = distinct `run_dir` in `runs.csv`, `unfinished.json`
  is `[]`, every `.out` ends with `0 failed runs`, and `meta.json`'s `environment.git` (commit, dirty).
- Job IDs so far: main 74066/74067; followup 74110, 74114, 74115; random_baseline 74155; hints 74158, 74161–74163;
  hints2 74189, 74192–74194; hints2_share 74195, 74196; hints2_use 74232, 74234–74236; hints2_8b 74237, 74238;
  hints2_8b_share 74239, 74240; the 2026-11-07 grids: gates 74395–74397, full jobs 74398–74405.
- 2026-11-12: the review grids' L40 blocks (74629–74637) were still pending when `076fb11` was pulled, so they run
  on it while their rtx2080 blocks ran on the commit before (the new code only adds `engine.log_confidence`, off
  there: same outputs). New jobs: gates 74697–74700 (all passed), confidence_check 74701, chain 74702 / 74704,
  chain_hints 74706 / 74707 (74705 was submitted without the grid argument and exited at once), size12 74708 /
  74711, rescore 74712–74715 (test 74700). All finished and were downloaded on 2026-11-20 (`run_<grid>/`,
  rescore output in `run_confidence/`); checked: 0 unfinished, 0 failed runs, clean `076fb11` / `e7ff8e3`.
  Rescore 74714 (gemma3-4b) ran a second time on 2026-11-20 16:34 (slurmng-n1) and scored 0 runs (all done); its
  logs, downloaded again on 2026-11-22, replaced the first run's (1,440 runs in 1,345 s on slurmng-n2). The 1,440
  result files are the first run's (18–19 Nov), unchanged.
- **Analysis jobs while grids run** (2026-11-22): a second checkout, `/scratch.hpc/giacomo.antonelli4/MAF-tools`
  (a clone of the same GitHub repo), is where scoring jobs are pulled and submitted. Pulling or writing untracked
  output in the main checkout while a grid runs changes its runs' provenance (F41). The venv's editable install
  imports `framework` from the main checkout, so only `scripts/` comes from the clone; `counterfactual.py` writes to
  the clone's own `runs_counterfactual/`.
- **slurmng-n1 (L40) has a faulty GPU** (2026-12-04: "uncorrectable ECC error" at model loading, every job there
  fails in seconds; it worked on 2026-12-01). Until the admins fix it, add `--exclude=slurmng-n1.cs.unibo.it` to L40
  jobs (Slurm wants the full node name, as `sinfo -p l40 -N` prints it). Check it with a 5-minute job:
  `sbatch -p l40 -w slurmng-n1.cs.unibo.it --gres=gpu:1 --time=00:05:00 -o ecc_n1.out --wrap "nvidia-smi -q -d ECC,ROW_REMAPPER"`.
- Job IDs 2026-12-01 → 12-05: puzzle_calibration 77687, 77689, 77690; diversity_screen 77691–77693; diversity
  77694–77696; renamed_made_shuffle 77697–77699; counterfactual rescore 77684–77686; steering scores gate 77834, full
  77835 (qwen3-4b), 77836 (llama), 77845 (gemma3-4b), 77846 (qwen3-8b), 77847 (gemma3-12b) (77837–77839 died on
  slurmng-n1); steer_noise_screen gate 77840, blocks 77841_0–1, 77848 (77842 died on slurmng-n1).
- 2026-12-07: every L40 puzzle block running on slurmng-n3 died with "No space left on device", twice: 14:09-14:11
  (`puzzle_pool` 2-7, job 77979; `puzzle_pool_share` 1-3, 77982) and 23:10 (the share's resubmission 78136). No
  quota applies to /scratch.hpc (only to web-data and phd_student), inodes 60%, space 61% → 75% in a day: most likely
  the shared scratch filled up for minutes (others' jobs). Since then `EventLog` waits for space (retry every 60 s,
  up to 3 h, a line on stderr) instead of killing the block. The resubmission was also sent twice after an ssh drop
  (78135 / 78141, 78136 / 78142; the second pair cancelled). Since then `run_units` claims each run (`<run>/.claim`: Slurm job, host, pid) and
  skips a run a live job holds (`run_skipped`, reason `claimed`; a claim of a dead job is taken over), and
  `scripts/check_runs.py <grid> [--apply]` finds runs whose files disagree (two writers, a cut file) and removes their
  summary.json so they run again. Before resubmitting, always `squeue -u $USER`.
- **2026-12-08: slurmng-n3 is the cause, not the shared scratch.** 78135 (puzzle_pool 2-7, old code): block 2 ran on
  slurmng-n4 and finished (0 failed); blocks 3-7 all landed on slurmng-n3 one after another and each died with
  `OSError: [Errno 28] No space left on device` right after writing `shard_started`, before any unit (exit 1; 0 runs):
  the traceback is the `flush()` of that first line of `runs/<grid>/sweep/shard*.jsonl` (sweep.py:53), yet Slurm's own
  .out/.err written from n3 arrived. Test job 78160 (2026-12-09, after another user's 16 h job there) found n3
  healthy: /scratch.hpc is the same giara export (74%, inodes 60%), / 74%, /tmp 1%, writes to scratch and /tmp work.
  So the fault is intermittent, tied to n3 but not visible at rest. With the space wait in `EventLog` (new code), a
  passing fault costs a pause and a stderr line (`... No space left on device, retrying in 60 s`), so n3 can be
  used again; those lines tell when it happens. Keep n1 excluded until its own check passes.
  /scratch.hpc had 1.3 TB free (75%). Every ENOSPC so far (77979, 77982, 78136) happened on n3 and never on another
  node, so n3 is a "black hole" like n1: a full local disk or a broken NFS mount there, which makes a job fail in
  seconds while Slurm keeps sending the next one to the free node. puzzle_pool now has 360 runs (blocks 0-2), 0 broken,
  600 unfinished (blocks 3-7). Exclude both nodes on L40: `--exclude=slurmng-n1.cs.unibo.it,slurmng-n3.cs.unibo.it`.
  The space wait in `EventLog` does not help on a broken node: a block would hold the GPU for up to 3 h per write.
- 2026-12-09 check (squeue empty): finished with 0 unfinished, 0 broken, 0 failed runs: puzzle_recal (160 runs),
  steer_attract (160), steer_noise (160), steer_noise_screen_gemma (200), steer_notes (640 distinct), steer_repel
  (480), steer_repel_llama (240); steering scores 77925/77926, 77955/77956 (gemma3-4b, gemma3-12b), 77957/77958
  (qwen3-4b, qwen3-8b) ended with their cache check (max 0.75-3.0 nats, the bf16 range of F67/F75). Not done:
  puzzle_pool blocks 3-7 (600 runs) and puzzle_pool_share 1-3 (120): after 78135/78136 died on n3 they were never
  resubmitted; the n1 check (ecc_n1.out) was never submitted either. (Later that day they were resubmitted as 78257
  and 78259; see "Scratch purge" below.)
- **Scratch purge (2026-12-10).** /scratch.hpc deletes files not *accessed* for 40 days. Python imports the `.pyc`
  in `__pycache__` and only stats the `.py`, so sources that never change look unused and get deleted: the uv
  Python's stdlib (10 `.py` of hundreds left), most of the venv's `site-packages`, the main checkout's empty
  `__init__.py` files (`git status` showed ` D framework/**/__init__.py`), small files of the HF cache (tokenizer and
  config files, the sentence encoder). Symptom: a job dies in seconds with `Fatal Python error: init_fs_encoding ...
  ModuleNotFoundError: No module named 'encodings'` and `sys.path = ['/install/lib/python311.zip', ...]` (Python
  cannot find `lib/python3.11/os.py` and falls back to its build prefix); the free node then takes every next job (a
  black hole, here slurmng-n2). Jobs already running are unaffected (their modules are loaded). Checks:
  ```bash
  P=$MAS_SCRATCH/python/cpython-3.11-linux-x86_64-gnu; ls $P/lib/python3.11/os.py
  find $P/lib/python3.11 -name '*.py' | wc -l; git status --short | grep -v '^??'
  ```
  Rebuild (2026-12-10; run on the login node; `nohup` because ssh drops killed a foreground pip twice, and TMPDIR on
  scratch because the login node's /tmp is a 7.9 GB RAM disk shared with others):
  ```bash
  cd /scratch.hpc/giacomo.antonelli4/Multi-Agent-Framework; source scripts/slurm/env.sh
  git restore framework/
  mv $MAS_SCRATCH/python $MAS_SCRATCH/python.purged; mv $MAS_VENV $MAS_VENV.purged
  mv $MAS_SCRATCH/venvs/uv $MAS_SCRATCH/venvs/uv.purged
  ls $MAS_VENV.purged/lib/python3.11/site-packages | sed -n 's/\.dist-info$//p' | grep -vi '^multi_agent' \
    | sed 's/^\(.*\)-\([^-]*\)$/\1==\2/' > $MAS_SCRATCH/old_versions.txt     # the versions the runs used
  python3 -m venv $MAS_SCRATCH/venvs/uv && $MAS_SCRATCH/venvs/uv/bin/pip install uv
  $MAS_SCRATCH/venvs/uv/bin/uv venv --seed --python 3.11.18 $MAS_VENV
  mkdir -p $MAS_SCRATCH/tmp
  nohup bash -c 'set -e; export TMPDIR=$MAS_SCRATCH/tmp; P=$MAS_VENV/bin/python; C=$MAS_SCRATCH/old_versions.txt
  $P -m pip install --timeout 30 --retries 10 -c $C torch --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple
  $P -m pip install --timeout 30 --retries 10 -c $C -e ".[text]"
  rm -rf $MAS_SCRATCH/tmp; echo INSTALL_DONE' > $MAS_SCRATCH/install.log 2>&1 &
  # when install.log ends with INSTALL_DONE:
  source $MAS_VENV/bin/activate; python -m pip check
  CUDA_VISIBLE_DEVICES="" python -c "import torch, transformers, framework.engine.engine; print(torch.__version__, transformers.__version__)"
  python scripts/download_models.py <grid>      # re-fetches purged cache files at the pinned revisions
  ```
  `old_versions.txt` (68 pins) stays in `$MAS_SCRATCH` for the next rebuild; the runs' `meta.json`
  (`environment.libraries`) also records the main versions. Expect the purge again about 40 days after a rebuild
  (around 2027-01-19): check before submitting after any long pause. Since 2026-12-13 every sbatch script sources
  `scripts/slurm/keep_files.sh` (reads the sources, stops on a deleted file or a broken interpreter); still worth
  asking the admins whether venvs on scratch are meant to be purged.
- Resubmission after the rebuild (2026-12-10, giano, main checkout, `squeue` empty):
  ```bash
  X=--exclude=slurmng-n1.cs.unibo.it,slurmng-n3.cs.unibo.it
  SWEEP_SHARDS=8 sbatch $X --array=7 scripts/slurm/sweep.sbatch configs/experiments/puzzle_pool.yaml
  SWEEP_SHARDS=4 sbatch $X --array=1-3 scripts/slurm/sweep.sbatch configs/experiments/puzzle_pool_share.yaml
  ```
  Job IDs not yet recorded. When they end: `sweep.py evaluate` both grids (0 unfinished), download
  `run_puzzle_pool/`, `run_puzzle_pool_share/`, analyse with k21. Blocks 3–6 of 78257 record a dirty checkout (the
  purged `__init__.py`), not a code change.
- Job IDs 2026-12-05 → 12-07 (second round, all analysed 2026-12-09): steer_noise_screen_gemma 77922 (resubmitted
  77974: skipped all); steer_noise gate 77923, blocks 77924 (resubmitted 77972 / 77973: skipped all); steering scores
  77925 / 77955 (gemma3-4b), 77926 / 77956 (gemma3-12b), 77957 (qwen3-4b plan), 77958 (qwen3-8b plan); steer_repel gate
  77959, blocks 77961 / 77962; steer_repel_llama gate 77963, block 77964; steer_attract gate 77965, blocks 77966 /
  77967; steer_notes gate 77968, blocks 77969 / 77970; puzzle_recal 77975, 77976. steer_noise(_screen_gemma) ran on
  `51ebd72`, the rest on `c93ac75`, all clean.
- HF cache (`/scratch.hpc/giacomo.antonelli4/hf`, the only model store: `/scratch.hpc/models` is another user's
  empty folder, there is no shared cache): files are stored once in `hub/blobs/xx/<sha>` and the `models--*` folders
  only link to them, so `rm -rf models--X` frees nothing. Use `scripts/clean_hf_cache.py` (report; `--drop <ids>
  --delete`). 2026-12-08: the six pilot-only models were dropped (35.7 GB; SmolLM2-1.7B alone 21 GB); the cache holds
  qwen3-4b, qwen3-8b, gemma3-4b, gemma3-12b, llama3.2-3b and the sentence encoder (64.8 GB). The pilot grids need
  `download_models.py` again before they can run.
- `sweep.py` takes the grid's file, not its name: `python scripts/sweep.py evaluate configs/experiments/<grid>.yaml`.
  Run the download's rsync lines from the repo root (on 2026-11-06 they ran one folder up and had to be moved).

## 4. Experiments so far

| experiment | when | what | local results |
|---|---|---|---|
| pilot | 10-29 → 10-31 | 10 models × isolated / fully_connected / star × 4 settings × 6 reps, prompts v1 | `run_56/` (results.csv, shard logs, one run), `run_62/runs.csv` |
| prompt_v2_check | 11-01 | 6 models, v2 vs the pilot's v1 on the same targets | `run_62/prompt_v2_check/` |
| main | 11-01 | qwen3-4b, qwen3-8b, gemma3-4b, llama3.2-3b × fully_connected / star × (depth 1, 3 distractors), (depth 2, 0) × 20 reps × 5 versions, prompts v2; 1,440 runs | `run_main/main/` |
| followup | 11-02 → 11-03 | qwen3-4b, gemma3-4b, llama3.2-3b × 6 protocols (sizes 3 and 6; results-only, messages-only) × same settings × 20 reps; fixed baselines; 2,520 runs | `run_followup/followup/` |
| random_baseline | 11-04 | random agents (`mock`, `mock_norepeat`) × 5 protocols × the main settings × 200 reps; 9,600 runs, rtx2080 | `run_random_baseline/random_baseline/` |
| hints | 11-04 → 11-05 | qwen3-4b, gemma3-4b, llama3.2-3b, mock_norepeat × 5 protocols (+ failures only) × depth 2, 6 distractors, notes split / all / none × 20 reps × base, all_independent, one_agent; 1,920 runs | `run_hints/hints/` |
| hints2 | 11-05 | the same 4 models × fully_connected, star × notes split with / without decoys, all × 40 targets without shortcuts × base, all_independent, one_agent; 2,400 runs | `run_hints2/hints2/` |
| hints2_share | 11-05 | hints2's split fully connected teams with the instruction to tell their notes (`share_notes`), base only; 240 runs, same tasks and notes | `run_hints2_share/hints2_share/` |
| hints2_use | 11-06 | hints2_share's teams with receivers also told to use teammates' notes (`use_notes`); qwen3-4b, gemma3-4b, llama3.2-3b; 240 runs | `run_hints2_use/hints2_use/` |
| hints2_8b | 11-06 | hints2's cells with qwen3-8b (L40); 600 distinct runs | `run_hints2_8b/hints2_8b/` |
| hints2_8b_share | 11-06, 11-07 → 11-10 | qwen3-8b, split fully connected teams with share_notes, use_notes false / true; 320 runs (80 targets) | `run_hints2_8b_share/hints2_8b_share/` |
| hints2_8b (ext.) | 11-07 → 11-10 | the same cells on targets 40–79: 1,200 distinct runs in all | `run_hints2_8b/hints2_8b/` |
| hints2_12b | 11-07 → 11-10 | hints2's cells with gemma3-12b (L40); 600 distinct runs | `run_hints2_12b/hints2_12b/` |
| hints2_12b_share | 11-07 → 11-10 | gemma3-12b split fully connected teams with share_notes, use_notes false / true; 160 runs | `run_hints2_12b_share/hints2_12b_share/` |
| hints2_made | 11-07 → 11-10 | `mark_made` on: qwen3-4b, gemma3-4b, llama3.2-3b, qwen3-8b × FC / star × split (decoys), all × 3 versions; 1,600 distinct runs, same tasks and notes as hints2 | `run_hints2_made/hints2_made/` |
| mixed | 11-07 → 11-10 | mix-qgl (qwen3-4b, gemma3-4b, llama3.2-3b in turn) × FC 6 / star 3 × main's settings × 20 reps × base, all_independent; 160 runs | `run_mixed/mixed/` |
| mixed_hints | 11-07 → 11-10 | mix-qgl on hints2's split (decoys) and all cells, 40 targets; 320 runs | `run_mixed_hints/mixed_hints/` |
| hints2_share_pub | 11-12 → | share + `publish_on_no_op`; qwen3-4b, gemma3-4b, qwen3-8b; split ± decoys; 240 runs (F58) | `run_hints2_share_pub/` |
| hints2_channels(_share) | 11-12 → | qwen3-8b, gemma3-12b; results only / messages only (+ share); split, decoys; 160 + 80 (F59) | `run_hints2_channels*/` |
| hints2_ex2 | 11-12 → | prompts v3; 4 models; everyone holds both; 3 versions; 480 (F60) | `run_hints2_ex2/` |
| renamed(_share) | 11-12 → | made-up names, v2r, publish_on_no_op; 4 models; split, all; + share; 960 + 160 (F61, F62) | `run_renamed*/` |
| confidence_check | 11-12 | log_confidence on main's first gemma3-4b units: byte-identical (F56) | `run_confidence_check/` |
| chain, chain_hints | 11-12 → | sequential / chain6 × main's settings, sequential × hints2 split, all; 4 models; 320 + 320 (F63) | `run_chain*/` |
| size12 | 11-12 → | 12 silenced agents, main's settings, 3 models, confidence logged; 120 (F57) | `run_size12/` |
| rescore | 11-12 → | token confidence of followup, main, hints2, hints2_8b (5,880 runs, 4 models) (F56, F57) | `run_confidence/` |
| renamed_made | 11-22 → 11-23 | renamed + `mark_made` (+ `show_matched_budget`); 4 models; split, all; base, all_independent, one_agent, one_vs_multi_token; 1,280 runs (F65, F66) | `run_renamed_made/` |
| renamed_made_share | 11-22 → 11-23 | its split teams + share instruction; base, one_vs_multi_token; 320 runs (F66) | `run_renamed_made_share/` |
| counterfactual | 11-23 → 11-24 | `scripts/counterfactual.py` on main, renamed, renamed_share (fully connected, base), followup depth 1 (llama); jobs 76545–76551 (F67) | `run_counterfactual/` |
| counterfactual rescore | 12-02 → 12-03 | llama3.2-3b and qwen3-8b with the corrected `answers()` (F67 closed) | `run_counterfactual_new/` |
| diversity_screen, diversity | 12-01 → 12-03 | induced diversity (temperature, shuffle, personas), first round of 12 agents / 6 agents 4 rounds; 960 + 960 (F68, F69) | `run_diversity_screen/`, `run_diversity/` |
| renamed_made_shuffle | 12-01 → 12-03 | renamed_made_share + inventory shuffled every round; 240 (F70) | `run_renamed_made_shuffle/` |
| puzzle_calibration | 12-01 → 12-03 | logic puzzles, first round, 4 sizes, 4 models; 320 (F71) | `run_puzzle_calibration/` |
| steering scores | 12-04 → 12-05 | `scripts/steer_score.py` (attract, state, repel) on main FC, renamed / renamed_share split; 5 models (F72–F74; Gemma invalid, F75) | `run_steer/` |
| steer_noise_screen | 12-04 → 12-05 | a random steering direction per agent, alpha 0.1–0.8, first round of 12 agents; 480 (F75; Gemma invalid) | `run_steer_noise_screen/` |
| steering scores, second round | 12-05 → 12-07 | Gemma with alphas 0.002–0.032 (attract, state, repel, plan); plan for qwen3-4b / qwen3-8b (F77, F78) | `run_steer_gemma/`, `run_steer_plan/`, logs `run_steer_logs/` |
| steer_noise_screen_gemma | 12-05 → 12-07 | gemma3-4b noise screen, alphas 0.002–0.032; 200 (F79) | `run_steer_noise_screen_gemma/` |
| puzzle_recal | 12-05 → 12-07 | puzzles 3×3, 4×3 at 1536 tokens, 4 models, first round; 160 (F80) | `run_puzzle_recal/` |
| steer_repel, steer_repel_llama | 12-05 → 12-07 | isolated agents steered away from teammates' pairs (vector, random, attract, text twin); 480 + 240 (F81) | `run_steer_repel/`, `run_steer_repel_llama/` |
| steer_attract, steer_notes | 12-05 → 12-07 | receivers steered toward told pairs; notes by vector / text, with and without decoys; 160 + 640 (F82, F83) | `run_steer_attract/`, `run_steer_notes/` |
| steer_noise | 12-05 → 12-07 | a random direction per agent in 6-agent teams, alpha 0.8, qwen3-4b, llama; 160 (F84) | `run_steer_noise/` |
| puzzle_pool, puzzle_pool_share | 12-05 → 12-13 | 4×2 puzzles, clues all / split (+ share), talk / silenced / one agent; 4 models; 960 + 160 (F87–F90) | `run_puzzle_pool/`, `run_puzzle_pool_share/` |
| k26 part 1 (offline) | 12-10 | stability under random steering vs correctness on the existing screens (F85) | no new runs |
| steer_uncertainty | 12-11 → 12-13 | 8 fixed team-wide random directions × alphas 0.4 / 0.8 + plain, 12 silenced agents, first round, 120 targets, confidence logged; qwen3-4b, llama3.2-3b, qwen3-8b; 6,120 (F91, F92). Gemma's grid not run (gate only) | `run_steer_uncertainty/` |

## 5. What we know (details and numbers in FINDINGS.md)

New on 2026-12-10 (F85, offline, `k26.py`):
- **An answer that survives random steering is no more often right** (F85): on main's 40 targets, stability's AUROC
  for "the agents' modal pair is right" is 0.42–0.56 at every alpha (qwen3-4b, llama, gemma3-4b), like agreement and
  token confidence; Qwen3-4B's right answers move as much as its wrong ones. Confidently wrong targets are common
  (qwen3-4b: wrong on 19 of 32 targets where >= 11 of 12 agents agree). Instability tracks the silenced team's gain
  only where disagreement does (Llama, Gemma ρ ≈ +0.4). Direction and sampling were mixed: the clean test is
  `steer_uncertainty(_gemma)` (prepared, not run).

New on 2026-12-09 (F77–F84; steering second round, puzzle recal):
- **A text line saying what teammates already tried beats the silenced team** (F81): six isolated Qwen agents told
  "Other players already tried 'a' and 'b'. Try a different combination." solve +25.0 (qwen3-4b, 10/0) and +17.5
  (qwen3-8b, 7/0) over silenced, +37.5 / +25.0 over talk; the repel vector +12.5 / +10.0 (12/3 pooled), below the
  line. Isolated Qwen agents replay their own failed pair (63–71% of actions); the line cuts that to 28–40% and
  doubles new pairs. Llama ignores the line; the vector moves its play (−43 points on teammates' pairs) but not its
  success (its agents already disagree).
- **Live, a steering vector delivers items, not pairs** (F82, F83): toward told pairs it raises uptake of told decoys
  (+15 to +16 points at round 1 with the same inbox) and costs −22.5 / −17.5 against the text team; toward teammates'
  notes it solves 0–5% even without decoys, because it makes agents play one of the pair's items with another partner
  (56% vs 30% random) and garble made-up names. The same notes as one instruction line ("Try one of these
  combinations") solve 100% without decoys (40/0), 5–15% with them.
- **The plan, not the recipe, moves the two-step agent** (F78, offline): a message "first make X with a and b, then
  combine X and Y" +51 / +60 points (Qwen), +17 (Gemma3-12B), above the vector; "a and b make X" +2 / +11. It sends
  the agent that already made X back to step one (remake push).
- **Gemma** (F77, F79): vectors valid but weak at alpha ≤ 0.032 (linear, +3 nats; random breaks Gemma by 0.125);
  noise at 0.032 spreads its first answers like shuffling (modal −19.5 / −17.5) and keeps them.
- **Noise as diversity** (F84): Qwen3-4B's silenced gap +22.1 as F55 predicts, agents −9.6, team +12.5 (6/1); talk
  pulls the steered agents back together (−10).
- **Puzzles** (F80): at 1536 tokens 4×3 puts qwen3-4b 57%, qwen3-8b 58%, gemma3-12b 28% of agents right (6 agents
  65–95%); gemma3-4b 3%. A two-category format line loses 20–27% of Qwen's 4×3 answers.

New on 2026-12-05, second analysis (F76, offline): a vector adds a near-constant +9 to +15 nats to its pair; text
adds +1 to +7, except +18 to +25 to the agent that can play the told pair now. The one-step case F72 left open
starts at −26 to −34 nats (it holds the made intermediate, which renamed Qwen does not recognise): out of the
vector's reach. F70's qwen3-4b shuffled share-team loss: no step of the chain changes, most likely chance.

New on 2026-12-05 (F72–F75, activation steering; Qwen and Llama only, Gemma's scale was wrong):
- **A steering vector is a command, not a message** (F72): at about 2/3 of the depth and alpha 0.5 a pair's vector
  raises Qwen's P of playing it from 8% to 36% (text 15%), and moves the agent that needs two steps (1–9% → 45–50%),
  which text does not. But a random inventory pair's vector raises that pair as much in log-probability, and told
  decoys rise like path recipes: injection bypasses the receiver's choice, the choice not to follow decoys included.
- **A teammate's internal state carries nothing** (F73): added or in place of the last token, holder = non-holder =
  another replicate's holder, every model. Agrees with the latent-communication audits. Closed.
- **Repelling teammates' pairs** (F74): −24 to −33 points of mass on teammates' previous pairs beyond a random vector
  (Qwen3-4B, Qwen3-8B, Llama), little cost on the path for Qwen; a text "try something different" line does as much
  for Qwen and Gemma, nothing for Llama (F35's text blindness), which only the vector moves.
- **Noise as diversity** (F75): Qwen3-4B's first-answer modal share −23 points at alpha 0.8, accuracy −9 (n.s.);
  predicted 6-agent success between temperature and shuffle at depth 1, the best variant at depth 2.

New on 2026-12-03 (F68–F71):
- **Induced diversity pays as F55 predicts** (F68): shuffled inventories or per-agent personas make Qwen and Gemma
  agents disagree and their silenced teams gain (shuffle +8.8, personas +11.2, both models pooled); temperature does
  little and breaks Llama. **Talk still costs** (F69: −7.9, 14/52) and pulls the agents back together.
- **The shuffled single agent** (F70): shuffling every round frees Qwen3-4B's token-matched agent from the loop (60 →
  87.5%), so F66's Qwen3-4B gap was the loop; Qwen3-8B's pooling stands (+27.5 against the shuffled agent).
- **Puzzle calibration** (F71): the 768-token cap cuts 3-category answers; Qwen at ceiling up to 4×2, Gemma and Llama
  low everywhere; no single size fits. Re-measure 3×3 / 4×3 with more tokens before `puzzle_main`.

New on 2026-11-26 (F65–F67):
- **The made line recovers renamed Qwen** (F65): everyone holds both, qwen3-8b talk 15% → 90% (+75, 30/0), silenced
  60 → 97.5; Qwen's single agent +15 to +22.5, gemma3-12b's +17.5. With the line, talk − silenced when everyone holds
  both is −7.5 (was −45): that loss was the loop. Split talk teams do not gain (qwen3-4b drops 35 → 17.5, 0/7,
  unexplained). Use `rename` + `mark_made` as defaults.
- **Pooling is not compute** (F66): with share + made line qwen3-8b solves 97.5%, a single agent holding both notes
  with the team's tokens 55% (+42.5, 18/1); qwen3-4b 85 vs 60. Extra budget adds nothing to a Qwen single agent: it
  solves by step 4 or replays the intermediate's recipe for 40–60 steps (a fixed point: its prompt does not change).
  Gemma3-12B's single agent matches its team (92.5 vs 85).
- **What a message does** (F67, Gemma and Qwen3-4B only, the others await rescoring): a told target recipe moves the
  agent already holding the intermediate (gemma3-12b 28% → 83%, qwen3-4b 8% → 27%); a told intermediate recipe does
  not move the target holder (any model). Gemma3-4B's failure is telling, not reading. In main, real messages pull
  agents to teammates' pairs (qwen3-4b 66% vs 46% without), another target's messages do not (40%): content, not
  presence; no placebo arm needed.

New on 2026-11-22 (F64, literature check, no runs):
- **Adoption and copy measures had no silenced baseline** (F64): given the inbox fully connected would have
  delivered, silenced agents already "blindly adopt" as often (pooled 26% vs 27% with talk; Qwen agents agree
  without talk, F55). Talk adds result adoption (+16 points) and copies (+0.5 per run). F45's "Qwen follows
  blindly", F49's "mixed teams follow blindly less" and F63's "the chain herds less" fall; F16 and distinct paths stand.
- The literature closest to the project (`docs/LITERATURE_2026-11-22.md`): ICR (2610.01042, Qwen3-4B/8B, correction
  vs preservation with a no-message control), "Who Convinced Whom?" (2610.35930, counterfactual message scoring and
  track record), "The Cost of Consensus" (2605.00914, 7–8B homogeneous debate, noise control), "Not All Flips"
  (2606.00820), "At Equal Inference Cost…" (2609.04217, iso-call, agentic), the information-bottleneck view
  (2607.16133).

New on 2026-11-20 (F56–F63):
- **With made-up item names the split-notes leak is gone and talk pools** (F61): silenced split teams 0% for every
  model; talk +35 (qwen3-4b), +45 (qwen3-8b), +17.5 (gemma3-12b), +7.5 (gemma3-4b); with the share instruction
  qwen3-8b 92.5% (above one agent holding both, 37.5%), gemma3-12b 87.5%, gemma3-4b 7.5%. With real names Qwen's
  talk gain was hidden by silenced teams guessing; Gemma3-12B's talk solves were guesses. Size matters for using told
  recipes (share: 8B − 4B +35, 12B − 4B +80), much less for unprompted talk (+10).
- **Qwen3-8B's unprompted gain is the results channel** (F59): results only +22.5 vs silenced, messages only +2.5;
  messages carry it only with the share instruction (+37.5).
- **The remake loop is state tracking, not the example** (F60, F62): prompts v3 barely moves remakes (80% → 75%;
  qwen3-8b talk +17.5); `mark_made` halves them (F48); made-up names make Qwen's loop much worse (one agent 56% → 85%).
- **Publishing refused turns' messages adds little** (F58): reach rises (gemma3-4b 2.1 → 3.2 of 5), success 0 to +7.5.
- **Team size and confidence** (F57): 12 − 6 silenced agents 0 / +2.5 / +5 (qwen3-4b / gemma3-4b / llama); token
  probability tracks agreement between agents (ρ 0.49–0.85), not correctness (AUROC 0.44–0.64); unsure targets gain
  more from more agents. Rescore = sampled confidence (r 0.996, F56).
- **Relay chain beats parallel fully connected (+11.2, 20/2) only by talking less**: it ties silenced; sequential
  turns tie parallel and lose to silenced (−7.5, 4/16); with everyone holding both they amplify the remake lock (F63).

Earlier:

- **Pooling split notes: telling is Qwen's, using grows with size** (F46): Gemma3-12B never names its notes unprompted
  (0% of first messages; talk +2.5), but with the share instruction its team jumps +40 points (52.5% → 92.5%), as
  much as one agent holding both. Its receivers play a told target recipe next 73–92% (gemma3-4b 40–45%).
- **Qwen3-8B on 80 targets** (F47, confirms F43): talk lifts split teams +25 to +32.5 (fully connected), +20 (star);
  with everyone holding both, fully connected talk costs −38.8, the star gains +13.8 (96%).
- **The "Items you made" line breaks the remake loop for Qwen only** (F48): qwen3-8b fully connected talk 62.5% →
  92.5% (remakes 80% → 41%), one agent +15; qwen3-4b +10; Gemma and Llama keep remaking, no change.
- **Mixing families adds no variety beyond the best family** (F49): silenced mixed teams solve what their members'
  agents predict and no more than Llama alone; talking mixed teams herd less (fully connected talk −2.5 vs −5 to
  −12.5; blind adoption 0.20 vs Qwen 0.42), and a mixed star pools split notes (+17.5), but intervals are wide.
- **A bigger model pools split notes through talk** (F43): with Qwen3-8B, talk lifts split teams by +15 to +28 points
  (the 4B models: 0 to +3), and with the share instruction the team matches one agent holding both recipes (65–73% vs
  68%). Alone or silenced Qwen3-8B is no better than Qwen3-4B; its gain is all in communication.
- **Telling receivers to use teammates' notes changes nothing** (F42): the 4B models still play a teammate's recipe
  about one time in ten (−5 points vs the share instruction alone; qwen3-8b −5 too).
- **Agents remake an intermediate they already hold** (F44), and fully connected talk that restates the plan ("first
  make X") locks the team into it: Qwen3-8B with everyone holding both recipes loses 25 points to talk; in the lost
  runs every action remakes the intermediate. The star avoids it (95%, the best cell). Explains much of F40 and F34.

- **When the knowledge needed is split between agents, talk does not pool it** (F33): with the target's two recipes
  held by two agents, teams solve ~25% with or without talk; one agent holding both 60%; a team where everyone holds
  both ~90%. Holders seldom say or even use their notes, the others seldom act on them, decoy notes take 27–40% of
  rounds (F34). Confirmed on 40 targets without shortcuts (F37).
- **Told to share, holders tell; teammates still rarely use it** (F38): one sentence makes holders name their recipe
  (13% → 63–82% of first messages) and adds +13 to +15 points, but a receiver plays a teammate's recipe only ~16% of the
  time, and the teams stay 46–54 points below a team where everyone holds the notes. Decoys cost ~10 points (F39).
  When everyone holds the notes, talk hurts (−7 to −8, F40).
- **Random agents are a strong baseline** (F30, F31): 6 random agents match 6 LLM agents at depth 1 and beat every LLM
  team at depth 2 (64% vs 41%). The models' knowledge pays off for one agent and small teams at depth 1 only.
- **A quarter of depth-2 targets have a one-step shortcut** from the starting items (F32): they inflate depth-2 success
  rates; the paired differences hold without them (F16: −6.6 instead of −9.4).
- Teams of these small models help only through more independent attempts (F5, F19, F25), and random agents add more.
- Fully connected talk makes the team worse, by about 10 points at 6 agents and 7–8 at 3, for every model (F16, F24);
  the agents herd: they copy shared results and retry each other's suggestions (F17, F26).
- A star (spokes report to a hub, the hub sends few messages) is neutral at 3 and 6 agents (F18, F24), and the
  cheapest team per solve (F29). The hub's persona already asks it to give each spoke something different to try.
- Talk erases the gain from a bigger team (F25).
- One agent with the team's token budget matches six independent agents and beats six talking ones; three-agent
  teams beat it (F19, F28).
- Temperature variety does not help (F21, F27), nor does variety between model families (F49); F6 only shows that
  models with more varied agents gain more.
- Sharing only failures does not help LLM agents: they retry pairs teammates reported failing (F35), while it is the
  one sharing that helps random teams (+16.5 at depth 2, F31).
- Prompt v1's example was copied by weak models; v2 fixed most of it (F8, F12–F14). SmolLM2 stays unreliable.
- Runs are byte-reproducible across jobs and nodes (F23); identical configs are deduplicated (F3).

## 6. Code state and open technical issues

- 2026-11-23: `origin/main` holds `e8693bc` (pushed 2026-11-22: F64, the literature notes, the analysis scripts
  k5–k13, the report folder, the renamed_made grids) and, after it, the counterfactual commits (the script, then
  the fix to cached scoring). giano's main checkout is at `e8693bc` (grids running); `MAF-tools` follows `origin`.
  Not committed: the downloaded `run_*/` folders of the 2026-11-07 and 2026-11-12 grids, `run_confidence/`,
  `run_counterfactual/` (wrong Llama scores from before the fix, to be overwritten), re-downloaded `metrics.json`
  files of hints2_8b (new `evaluated_at` only), `docs/downloaded_papers/` (third-party PDFs: keep out), the user's
  `framework/mail.txt` and `framework/stuff.md` (see below), and the git-ignored pages. Later edits to this file,
  FINDINGS.md and the report since the last push are also uncommitted.
- 2026-12-05: `origin/main` = `3b39d2b` (pushed 2026-12-04: F68–F71 with k16 / k17; the steering code, scoring
  script, grids, k18 and the plan); giano's main checkout and MAF-tools are at it. Not committed: this file, FINDINGS
  F72–F75 (and cross-references in F35, F67, F68), `docs/analysis/k19.py` and its README line,
  `docs/STEERING_2026-12-04.md`'s results section, and the downloaded `run_steer/`, `run_steer_noise_screen/` and other
  `run_*/` folders (the user commits those).
- 2026-12-10: everything above was committed and pushed by the user (`c8307f3`, `d3ad730`, `df8d567`), with the new
  steering option `redraw: team` / `direction` (config.py, engine.py: the direction's seed is
  `call_seed(seed, 0, "steer:team<n>", 0, 0)`, independent of agent, round and replicate). giano's checkout is behind
  until its next pull.
- 2026-12-09: not committed (all pushed on 2026-12-10): FINDINGS F77–F84 (and the status lines of F67–F76), this file, `docs/analysis/k20.py`
  (part 3), `k22.py`–`k25.py`, the README table, `docs/STEERING_2026-12-04.md`'s second-round results, the grids
  `steer_avoid_talk`, `steer_repel_gemma`, `steer_noise_gemma`, and the downloaded folders of the second round. No
  framework code changed.
- **Steering** (2026-12-04): run config `steering` (`source`: mates_actions, mates_failed, told, mates_notes, noise;
  `sign`, `layer` (index, or fraction of the depth below 1), `alpha`, `control: random`, `redraw`; since 2026-12-10
  `redraw: team` with `direction: <n>` gives every agent of the run direction n, the same for every replicate). The engine builds a
  `SteerRequest` per turn (same for its retries) and logs `steering` in every `llm_call`; hf_local builds the vector
  in the call's own prompt before seeding (`completion.meta.steering`: layer, scale); mock agents ignore it; the
  silencing and single-agent baselines drop it unless the source is noise. **Scale**: alpha × the residual's norm at
  the prompt's last token. Fine for Qwen and Llama; in Gemma that token is a massive-activation sink (F75), so Gemma
  needs alphas ~50–100× smaller (or a median-token norm, which would change every alpha: rescore everything then).
  Checked on tiny random models on CPU (chunked = full forward to 4e-6 nats, steered generation = a manual loop);
  the first real tests were the gates 77834 and 77840.
- **Steering via text** (2026-12-05): `steering.via: text` makes the engine write the request's pairs as one prompt
  line (`View.steer_text`, rendered by WordCraft's `build_prompt` after the social blocks as an `observation` segment
  with ref `steer_text`; wording in `WordCraftTask.steer_text`) and keeps the request from the backend; `llm_call`
  logs `steering.text`. Not with noise or control random. `mates_notes` now skips notes whose result the agent holds.
- **Report v3** (`docs/report/report_v3.typ` → `report_v3.pdf`, 23 pages, 2026-12-05): report_v2 + sections
  `sec-div` (F68, F69), `sec-shuffle` (F70), `sec-puzzle` (F71 and the grids in progress), `sec-steer` (F72–F76),
  the rescored Llama / Qwen3-8B in `sec-cf`, updated conclusions. Numbers typed in by hand (no new data keys or
  figures). Build: `python docs/report/build.py --v3 --pdf` with a scratchpad venv (typst, matplotlib).
- **Report v2** (`docs/report/report_v2.typ` → `report_v2.pdf`, 21 pages since 2026-11-26, Italian): v1's sections with forward
  pointers, then F46–F64 (sections 10–22: bigger models, the loop, mixed teams, the review, lost messages, channels,
  renamed items, confidence and size, sequential/chain, the adoption baseline (F64, `sec-baseline`), related work
  (`sec-lett`), renamed + made line and the token-matched agent (`sec-made2`, F65–F66), the counterfactual scores
  (`sec-cf`, F67), conclusions, next steps; sections 10–24). Data keys `rmade` (k14.py) and `cf` (k15.py), figures
  `v2_made_renamed.svg`, `v2_counterfactual.svg`. The main table's last column is now "Ripete un fallimento (muti → com.)". Its numbers come from
  `make_data_v2.py` → `data/data_v2.json` (pairs by target, bootstrap + exact sign test; reuses `k10.py`, `k11.py`, `k13.py`,
  `k12.py`, `k14.py`, `k15.py`), figures from `make_figures_v2.py` → `figures/v2_*.svg`; v1's `data.json` and figures are untouched.
  Build: `python docs/report/build.py --v2` (`--pdf` for the PDF only). typst and matplotlib are not in the local
  system python: use a scratchpad venv (`uv venv`, `uv pip install typst matplotlib numpy`) and call build.py with it.
- New on 2026-11-07 (`6d0202f`–`bd60792`, four commits):
  - **mixed teams**: `engine.agent_models` (list of `{model, revision}`; agents take them in turn by sorted id) and
    `framework/agents/backends/team.py` (`TeamBackend`: one backend per distinct model; the engine keeps
    `agent_backends` and calls each agent's own backend, token counts with its tokenizer). A grid names a team of
    `configs/models/models.yaml` `teams:` as a model (`experiment.load_teams`, `members`); `runs.csv` gets family
    `mixed`. `meta.json` gets `agent_models` (agent → model id) and `engine.backend: team` with `members`. Not
    allowed with `persona_host`. Checked locally with a mock team (one run in the scratchpad): routing and metadata
    right. Its first real test is the `mixed` gate (74397).
  - **`task.mark_made`**: an "Items you made (already in your inventory): ..." line under the inventory
    (`WordCraftTask.build_prompt` passes the inventory minus the starting items).
  - **gemma3-12b** in the registry (revision `96b6f1ec…` from the HF API, 12,187,325,040 parameters; downloaded on
    giano).
- Since 2026-11-07 (`9b33f0b`–`9d0a8ee`, "Add current results") the user commits the downloaded `run_*/` folders and
  `docs/analysis/`: `.gitignore` no longer excludes them. A re-download rewrites the old runs' `metrics.json` with a
  new `evaluated_at` and evaluator commit only (checked 2026-11-11: 760 files, no value changed).
- Fixed: F2 (the revision is read from the cache snapshot), the `setup_giano.sh` venv branch, the missing mock backend.
- Fixed behind a flag: shortcut targets (F32). New grids set `task.allow_shortcuts: false`; the default (true) keeps
  the earlier grids' targets.
- `framework/stuff.md` (untracked, user's) holds what look like an HF token and a password: it must never be
  committed (never use `git add -A` or `git add framework/` in the commit lines), and its content never repeated.
- Local Python: the system python (3.14) has numpy, pydantic and yaml, enough for the analysis scripts and for calling
  task functions by hand (`framework.tasks.wordcraft.*`). It lacks networkx, so anything that imports
  `framework.engine` or `framework.experiment` needs a throwaway venv (`uv venv -p 3.11` in the session's scratchpad,
  then `uv pip install pydantic pyyaml numpy networkx`). Use it only for static checks (expanding a grid with
  `experiment.expand`), never to run grids.
- **Results page**: `docs/results.html` is published as a private artifact, https://claude.ai/artifact/B6kwbxwkjkJ4tk4WDUwQ2Q
  (slug `51c92f70-f2b6-46fa-ab4a-8277cac3a8ed`, last version `1793913770-7eda`). To update it: edit the file, then
  republish with the artifacts server's `publish_files` (files `[{as: index.html, path: <absolute path of the file>}]`,
  that slug, `base_version` = the last version). Its chart data are written into the page's script at the bottom
  (from `docs/analysis/pagedata.py` and FINDINGS.md); it covers every experiment through hints2 and F1–F41. Read the
  server's `pages` and `design` guides before changing it. **Not yet republished**: the file covers F42–F44 (section
  3.8 and summary keys 05 and 07, added 2026-11-07), but the artifact tools failed in that session. Republish it
  from the file (call `get_artifact` first for the live version).
- **Two-week report**: `docs/changes_2026-11-06.html` (git-ignored), private artifact
  https://claude.ai/artifact/T5GV5UVfWCorzNySfMMhuX (slug `d3261f65-e21a-48c9-82a0-e7d336856ae6`, version
  `1793978928-cde5`): code changes 24 Oct – 5 Nov and a summary per experiment through hints2_share (F1–F41). **Not
  yet republished**: the file also covers F42–F44 and the queued grids (2026-11-07); republish it the same way.
- Personas used: `prompts/v1/personas/hub.txt`, `spoke.txt` (no v2 personas).

## 7. Plan

Done since 2026-11-05: the receiving side (hints2_use, F42), Qwen3-8B (hints2_8b, hints2_8b_share, F43, and on 80
targets F47), the intermediate loop (F44) and the made line (F48), Gemma3-12B (F46), mixed teams (F49), F41 closed.
The seven grids queued on 2026-11-07 (jobs 74395–74405) all finished and were downloaded and checked on 2026-11-11
(0 unfinished, 0 failed runs, `bd60792` clean, pairing with hints2 / main checked run by run).

Analysis scripts added (`docs/analysis/`): `k5.py` (gemma3-12b, qwen3-8b on 80 targets), `k6.py` (who
tells / who uses for both), `k7.py` (made line), `k8.py`, `k9.py` (mixed teams). `k4.py` now reads only the first 40
targets (hints2_8b has 80): F43–F45 and the report's `make_data.py`, which runs it, stay as they were.

### Done: the review's grids (prepared 2026-11-11, run 2026-11-12, analysed 2026-11-20: F56–F63)

`docs/REVIEW_2026-11-11.md` is a critical review of F1–F49 (new entries F50–F54 in FINDINGS.md). Its first four
experiments are ready; code checked locally only by expanding the grids, rebuilding the tasks (560 of 560 have
hints2's task and notes) and one stub-backend run per feature in the scratchpad. Their first real test is the gates.

- **`engine.publish_on_no_op`** (F50): the message of a turn whose answers were all refused is still sent
  (`Engine.run_agent` keeps the last message written, `apply` publishes it after the no-op). Off by default.
  `written_messages` in `runs.csv` still counts acting turns only: count `msg_published` of type `message` in the logs.
- **`task.rename`** (F52): every item shown under a made-up name (`tasks.pseudo_names`, seeded by the task seed); the
  task and notes are drawn as without it, `RecipeBook.renamed` is what the agents play. `meta.json` gets
  `task_original` (the task under the book's names, equal to hints2's) and `names_seed`; `task` and `notes` hold the
  made-up names. Use with `prompts: v2r` (no "real-world intuition", a made-up example without a plan).
- **`prompts/v3`** (F53): v2 plus the example game one round later, playing the second step.
- Grids (all on hints2's targets 0–39, fully connected):

| grid | what | runs | pairs with |
|---|---|---|---|
| `hints2_share_pub` | share instruction + `publish_on_no_op`; qwen3-4b, gemma3-4b, qwen3-8b; split with / without decoys | 240 | hints2_share, hints2_8b_share |
| `hints2_channels` | qwen3-8b, gemma3-12b; results only and messages only; split, decoys | 160 | hints2_8b, hints2_12b |
| `hints2_channels_share` | the same two, messages only + share instruction | 80 | hints2_8b_share, hints2_12b_share |
| `hints2_ex2` | prompts v3; llama3.2-3b, gemma3-4b, qwen3-8b, gemma3-12b; everyone holds both; 3 versions | 480 | hints2, hints2_8b, hints2_12b |
| `renamed` | `rename` + v2r + `publish_on_no_op`; qwen3-4b, gemma3-4b, qwen3-8b, gemma3-12b; split (decoys) and all; 3 versions | 960 | itself, hints2 (by target) |
| `renamed_share` | renamed's split teams + share instruction | 160 | renamed |

  Each grid's header says which `SWEEP_SHARDS` block is which model (qwen3-4b and llama on rtx2080, the rest on L40).
- Analysis plan: share_pub − share per model (does the gain grow, F50); results only / messages only − silenced and −
  both for the two big models (F51); remake share and talk − silenced with v3 against v2 (F53; `k7.py`'s measure);
  renamed: silenced split should be near 0, then share − talk and share − everyone holding both by model (F52). Report
  exact sign tests beside the bootstrap (F54).

### Prepared on 2026-11-12: confidence, sequential turns, 12 agents (the tutor's suggestions)

- **`engine.log_confidence`** (hf_local; off by default): a `TokenStats` logits processor records, without changing
  the scores, each generated token's log-probability and its distribution's entropy. `completion.meta` of every
  `llm_call` gets `confidence` (`base.confidence_summary`: perplexity, mean entropy, `combo_logprob` = log-probability
  of the text after "Combination:", `combo_entropy`, `combo_first_entropy`) and the per-token lists. `runs.csv` gains
  `perplexity_mean`, `token_entropy_mean`, `combo_prob_mean`, `combo_prob_first` (round 1), `combo_entropy_mean`,
  `combo_entropy_first` (empty for runs without it). Part of `engine_key`, so a shard never reuses a backend across
  the flag. `confidence_check` is its gate: the two gemma3-4b units must be byte-identical to main's.
- **`scripts/rescore.py`** + `scripts/slurm/rescore.sbatch`: the same measures for finished runs, by teacher
  forcing the logged answers (retokenized; the end-of-turn token is not scored). Writes `runs_confidence/<grid>/...`
  on giano (git-ignored); download it to `run_confidence/`.
- **Protocols**: `sequential` (fully_connected, `schedule: {by: position}`: agent k sees agents 0..k−1 of the same
  round), `chain6` (directed relay, results and message to the next agent only; the last one has no message slot),
  `fully_connected12`. Stub runs checked who hears whom in round 1.
- **Grids**: `chain` (sequential, chain6 × main's settings × 4 models, base; 320 runs; pairs with followup / main),
  `chain_hints` (sequential × hints2 split and all × 4 models, base; 320; pairs with hints2 / hints2_8b),
  `size12` (12 silenced agents × main's settings × 3 models; 120), `confidence_check` (4). All log confidence.
- Analysis: `k10.py` (F55, token confidence, 12 vs 6 vs 3), `k11.py` (sequential / chain − parallel and − silenced,
  herding, "agents 1–5 playing agent_00's first pair", solve rate by turn position); `lib.sign_test`.

### Prepared on 2026-11-22: renamed with the made line and a token-matched single agent

- `renamed_made` and `renamed_made_share` (YAML only). Checked locally by expanding (320 + 160 units, 1,280 + 320
  distinct runs) and rebuilding every task: the team runs have renamed's / renamed_share's task, notes and made-up
  names, run by run; the token-matched agent's task differs only in its step cap (4 → 240) and it holds both path
  notes, as one_agent does. SWEEP_SHARDS=4: block 0 (qwen3-4b) on rtx2080, 1–3 on L40.
- Questions: renamed + made − renamed for one agent, everyone-holds-both and talk (does the loop explain F62?);
  share − one agent holding both, and share − token-matched agent (is the 92.5% vs 37.5% of F61 more than compute?).
- Estimated GPU time from renamed's latencies: about 7–11 h per model for renamed_made, 2–4 h for the share grid.
- Submitted 2026-11-22 on `e8693bc` (pushed with F64, the literature notes and the report): gates 76396 (renamed_made
  unit 0) and 76397 (renamed_made_share unit 0), rtx2080; full jobs renamed_made 76398 (L40, blocks 1–3) and 76400
  (rtx2080, block 0), renamed_made_share 76402 (L40) and 76403 (rtx2080), all `afterok` on their gate. 76399 was
  submitted without the grid argument and cancelled.

### Prepared on 2026-11-22: counterfactual scoring of logged turns (`scripts/counterfactual.py`)

- For every turn after round 0 (first attempt) of finished runs: log P("Combination: 'a' and 'b'", both orders) for
  the pair answered, the path's recipes (from the recipe book for main, which did not log the path), pairs named in
  received messages, and teammates' previous-round pairs; under the logged prompt and edited ones: `no_msgs`,
  `swap_msgs` (messages the same agent got in the same round of another replicate), `no_results`, `drop:<ref>` (one
  message). Prompts are cut by the logged `segments` (each message and result has its ref and length): checked on
  1,147 turns that removing everything gives exactly the round-0 layout and that rejoining gives the logged prompt.
  `--dry` builds everything without a model (checked locally on main and renamed). GPU path untested until the gate.
- `scripts/slurm/counterfactual.sbatch <model> <grid folders> [options]`; output `runs_counterfactual/` (git-ignored).
- Submitted 2026-11-22 from `MAF-tools` (a sparse, shallow clone: `scripts`, `configs` and the top-level files):
  test 76408 (qwen3-4b, main, `--limit 2`, rtx2080), then `afterok`: 76410 qwen3-4b (renamed, renamed_share, main;
  rtx2080, `--batch 4`), 76411 llama3.2-3b (main; rtx2080), 76412 gemma3-4b, 76413 qwen3-8b (renamed, renamed_share,
  main), 76414 gemma3-12b (renamed, renamed_share), on L40. All with `--cells fully_connected`.
- 2026-11-23: 76408 and 76411 (llama, 40 main runs) finished, 76410 (qwen3-4b) ran out of memory on the rtx2080 at
  batch 4. Llama's scores were wrong: P(the pair it played) ≈ 0.001 against ≈ 0.25 rescored (Qwen3-4B's test runs
  were right, 0.75). Cause: the right-padded batch (Llama has no pad token; padded with token 0); never used by
  rescore.py. Fixed: each prompt runs once and each answer continues a copy of its cache (one sequence, no padding,
  no `--batch`); every run checks one answer against a plain full forward (`check` in each output line, largest
  difference printed at the end). 76412–76414 cancelled (old code) and everything resubmitted; the outputs scored
  before the fix were deleted on giano. A llama job on followup's fully connected depth-1 runs validates against
  the rescore (`run_confidence/followup`).
- 2026-11-26: all jobs (76545–76551) finished and were downloaded to `run_counterfactual/` (the pre-fix outputs are in
  `run_counterfactual_prefix/`). Two checks: (1) cached vs full forward differs by 0.1–1.9 nats on the bf16 models
  (gemma3-4b, gemma3-12b, qwen3-8b on L40) and ≤ 0.17 on the fp16 ones: zero-mean rounding, so trust averages and
  large effects, not per-turn differences under ~0.5 nats there. (2) Llama's `orig` P(played) sat 6.4 nats (median)
  below rescore's `combo_logprob` on followup, unchanged by the padding fix: the answer was cut at the closing quote,
  and Llama 3.2 / Qwen3 tokenize `'\n` as one token (Gemma 3 does not), so the line ended on a token they never
  sample there. First fix (`0df47e7`): `answers()` scores the line with its newline. **Superseded the same day**:
  Qwen3 mostly writes "'  \n" (quote token, spaces), so for qwen3-4b the cut at the quote was right (median 0.00
  against rescore); `answers()` now sums both (see "Done 2026-11-26" below). Llama and qwen3-8b need rescoring;
  Gemma's and (mostly) qwen3-4b's scores stand.
- Questions: does a told recipe raise the receiver's probability of playing it (Gemma3-4B vs the rest, F45, F61)?
  In fully connected main, do the messages' content or only their presence pull agents (swap vs orig vs no_msgs)?
  Validation: `orig` of the played pair against the rescored `combo_logprob` (F56) on main.

### Done 2026-11-26: renamed_made, renamed_made_share and the counterfactual scores analysed (F65–F67)

Both grids checked (1,280 + 320 runs, 0 unfinished, 0 failed, clean `e8693bc`, tasks and notes equal to renamed's run
by run). Scripts `docs/analysis/k14.py`, `k15.py`; report sections `sec-made2`, `sec-cf`. The line-ending check
(k15.py part 0): the scores cut at the closing quote match rescore.py where the model writes "'  \n" (qwen3-4b
87–95% of answers; gemma tokenizes the quote alone), not where it writes the merged "'\n" token (llama always,
qwen3-8b 43–66%). The fix in `0df47e7` (always score "'\n") would have broken qwen3-4b; `answers()` now scores the
line cut at the quote and, where the tokenizer merges quote and newline, also the line with "\n", and sums them
(checked with `--dry` only).

### Prepared on 2026-12-01: induced diversity, a varying prompt for the single agent, a second task

Code (checked by expanding every grid, old ones included, and mock runs in the scratchpad; GPU path untested until
the gates):
- `agent_personas` (run config): persona files the agents take in turn (sorted ids), in place of a role's persona;
  not with `personas`; dropped by one_agent / one_vs_multi (like `personas`); `meta.json` records them. Six strategy
  personas in `prompts/v2/personas/diverse_*.txt`.
- `task.shuffle_inventory` (WordCraft): `agent` gives each agent its own fixed inventory order, `turn` a new order
  each round (same within a turn's retries); a hash of (task seed, agent, round, item). Tasks and notes unchanged
  (renamed_made_shuffle has renamed_made_share's task and notes in 80 of 80 units).
- Grid `variants`: named config changes crossed with the other axes, applied last (over the model's sampling policy
  too, so a variant can raise `max_tokens`); cells get `__<name>`, `runs.csv` a `variant` column. Grids without
  variants expand exactly as before. Unit order: model → protocol → task setting → variant → replicate.
- `framework/tasks/puzzle`: logic-grid puzzles (2–4 people, 1–3 categories: house colour, pet, drink), a random
  solution and a minimal clue set (`generate.draw`: drop any clue and the solution is no longer unique), so a split
  deal (`clues: split`) leaves every agent unable to solve alone (`meta.json` `solutions_left`). Each round every
  agent writes reasoning, then "Answer: name: item, item; ..." (parse completes a forced last entry); no feedback on
  correctness; the result channel shows teammates' latest answers. Metrics: solved_any / solved_all / solved_vote,
  first-round accuracy and modal share, answer changes, copies, wrong→right / right→wrong. Prompts `prompts/p1/puzzle`.
  `share_clues` mirrors `share_notes`. A random answer is right 1 in (people!)^categories.

Grids (all fully connected; units and blocks in each file's header):

| grid | what | runs | partition |
|---|---|---|---|
| `diversity_screen` | first round only (budget.steps 1), 12 silenced agents, main's 40 targets; t 0.7/1.0/1.3/1.6/2.0, shuffle, personas, both; qwen3-4b, llama3.2-3b, gemma3-4b | 960 | blocks 0–1 rtx2080, 2 L40 |
| `diversity` | 6 agents, base + all_independent, main's targets; plain, t1.5, shuffle, personas; same models | 960 | same |
| `renamed_made_shuffle` | renamed_made_share + `shuffle_inventory: turn`; base, one_agent, one_vs_multi_token; qwen3-4b, qwen3-8b | 240 | 0 rtx2080, 1 L40 |
| `puzzle_calibration` | first round, 6 silenced agents holding all clues; sizes 3×2, 3×3, 4×2, 4×3; 20 puzzles; max_tokens 768; 4 models | 320 | 0–1 rtx2080, 2–3 L40 |
| `puzzle_main` | clues all / split × base, all_independent, one_agent; 40 puzzles. **Set the size from the calibration first** | 960 | same |

Analysis to write when they finish: first-round modal share and accuracy per target and variant (k10.py part 1's
measures), team − mean agent and F55's prediction per variant, talk − silenced per variant; the puzzle metrics by
size; renamed_made_shuffle against renamed_made / renamed_made_share (k14.py).

### Prepared 2026-12-04, run and analysed 2026-12-05: activation steering (F72–F75)

Plan, literature and design in `docs/STEERING_2026-12-04.md`. Code in section 6. Scores of logged turns with
`scripts/steer_score.py <model> <grid folders> --cells fully_connected__depth,hintssplit --batch 4|16` from MAF-tools
(experiments attract / state / repel; layers 1/3, 1/2, 2/3 of the depth × alphas 0.125–1; output `runs_steer/`,
download to `run_steer/`, analyse with `k18.py`, which picks the strength on even replicates and reports odd ones).
`steer_noise_screen` analysed with `k19.py` against diversity_screen. k18's Gemma contrasts are invalid (F75). Grids
prepared but not submitted: `steer_repel`, `steer_attract`, `steer_notes` (layer and alpha are placeholders: use layer
0.67 and alpha 0.5 for Qwen, F72 / F74), `steer_noise` (alpha 0.8 for qwen3-4b and llama, F75).

### Done 2026-12-09: the second round analysed (F77–F84)

Downloads checked (section 3: events = distinct runs, `[]` unfinished, `0 failed runs`, clean `51ebd72` /
`c93ac75`). k18 on `run_steer_gemma` (F77), k20 part 3 on `run_steer_plan` + `run_steer_gemma` (F78), k19 (F79), new
k22 (puzzle_recal, F80), k23 (steer_repel(_llama), F81), k24 (steer_attract, steer_notes, F82, F83), k25 (steer_noise,
F84). F71, F72, F75, F76 closed; F67, F68, F69, F73, F74 extended.

### Prepared 2026-12-10: answer stability under random steering as an uncertainty signal (F85, `k26.py`, `steer_uncertainty`)

Promised to the tutor (section top, "Tutor exchange").
- **Why.** A silenced team gains only where its agents disagree (F55). Token probability tracks agreement, not
  correctness (F57), so "all agree and right" and "all agree and wrong" look the same from outside. Sampling (12 draws
  of one distribution) measures aleatoric spread; a random direction is a slightly different model. Hypothesis: an
  answer the model really knows survives the perturbation, a confidently wrong one flips.
- **Offline first (k26 part 1, F85): no.** On main's 40 targets (diversity_screen t1.0 reference, steer_noise_screen(_gemma),
  size12 confidence) stability's AUROC for "modal pair right" is 0.42–0.56 at every alpha, as agreement and confidence;
  Qwen3-4B's steered right answers move as much as wrong ones. Confidently wrong targets are common (qwen3-4b: 19 of
  32 agreeing targets). Instability tracks the silenced team's gain only where disagreement already does (Llama,
  Gemma, ρ ≈ +0.4). Limits: 40 targets, direction mixed with sampling (each agent its own direction and seed).
- **The clean test, prepared (not run):** `steer_uncertainty` (qwen3-4b, llama3.2-3b, qwen3-8b; alphas 0.4, 0.8) and
  `steer_uncertainty_gemma` (gemma3-4b; 0.016, 0.032). First round, 12 silenced agents, `log_confidence` on; per alpha
  8 directions with `steering.redraw: team` (every agent of the run gets direction number `steering.direction`, the
  same for every replicate: 8 fixed perturbed models), plus `plain` (no vector). 120 targets: replicates 0–19 =
  main's 40 (plain replays diversity_screen's t1.0 agents, a reproducibility check), 20–59 = random_baseline's next 80
  (shortcuts in `short200.json`). Every agent's sampling seed is the same in all variants (paired flips). k26 part 2:
  pooled entropy = within-direction (aleatoric) + between-direction (epistemic, Miller-Madow corrected), stability,
  direction flips, AUROCs on all / agreeing targets and by depth. Tested only on relabelled screen runs.
- Units: 2,040 per model (2 settings × 17 variants × 60 replicates), 12 calls each. `steer_uncertainty` SWEEP_SHARDS=6:
  blocks 0–1 qwen3-4b (rtx2080, ~15 h each from the screen's 54 s per run), 2–3 llama3.2-3b (rtx2080, ~18 h each),
  4–5 qwen3-8b (L40, ~10 h each, estimated from main's 2.4 s per call); `steer_uncertainty_gemma` one L40 block (~9 h,
  16 s per run in the Gemma screen). About 95 GPU-hours; gates on units 0 (plain) and 60 (first direction).
- Commands (pushed in `df8d567`). On giano, main checkout,
  **only once `squeue -u $USER` is empty** (the puzzle_pool / puzzle_pool_share resubmission first):
  ```bash
  cd /scratch.hpc/giacomo.antonelli4/Multi-Agent-Framework
  source scripts/slurm/env.sh && source "$MAS_VENV/bin/activate"
  squeue -u $USER; git status --short | grep -v '^??'     # both empty
  git pull
  for g in steer_uncertainty steer_uncertainty_gemma; do python scripts/sweep.py plan configs/experiments/$g.yaml; done
  # expect 6120 and 2040 distinct runs
  X=--exclude=slurmng-n1.cs.unibo.it,slurmng-n3.cs.unibo.it

  G=configs/experiments/steer_uncertainty.yaml
  GATE=$(SWEEP_SHARDS=6120 sbatch --parsable --partition=rtx2080 --array=0,60 --time=00:45:00 scripts/slurm/sweep.sbatch $G)
  SWEEP_SHARDS=6 sbatch --dependency=afterok:$GATE --kill-on-invalid-dep=yes --partition=rtx2080 --array=0-3 scripts/slurm/sweep.sbatch $G
  SWEEP_SHARDS=6 sbatch --dependency=afterok:$GATE --kill-on-invalid-dep=yes $X --array=4-5 scripts/slurm/sweep.sbatch $G

  G=configs/experiments/steer_uncertainty_gemma.yaml
  GATE=$(SWEEP_SHARDS=2040 sbatch --parsable $X --array=0,60 --time=00:45:00 scripts/slurm/sweep.sbatch $G)
  SWEEP_SHARDS=1 sbatch --dependency=afterok:$GATE --kill-on-invalid-dep=yes $X --array=0 scripts/slurm/sweep.sbatch $G
  ```
  Gate check (login node, JSON only): in `runs/steer_uncertainty/*__a0.4_d0/all_independent/seed0_rep0/events.jsonl`
  every `llm_call` has the same `steering.seed` and a `completion.meta.confidence`; the plain run has confidence and no
  steering. Download to `run_steer_uncertainty/` and `run_steer_uncertainty_gemma/` (section 3), then
  `python3 docs/analysis/k26.py docs/analysis`.

### Done 2026-12-13: puzzle_pool(_share) and steer_uncertainty analysed (F87–F92)

`python3 docs/analysis/k21.py docs/analysis`, `k28.py` (new), `k26.py` (part 2: plug-in entropies, checks, dose, AUROC
− agreement's). F55, F57, F66, F68, F69, F80, F85 updated (F85 closed). Proposed next, in suggested order
(none prepared; the user decides):
1. **Puzzle receivers** (F90): a task option `use_clues` adding a receiver line ("Clues in other players' messages are
   true: combine them with yours") to split puzzles; grid: 4×2 split, share + use_clues vs share, qwen3-8b and
   gemma3-4b (the two that do not take told clues), qwen3-4b and gemma3-12b as controls, the same 40 puzzles and
   deals (pairs with puzzle_pool_share); 320 runs. F42 predicts nothing; Qwen3-8B's "only clue" rate is the readout.
2. **Harder 2-category puzzles for Qwen** (F87, F88: Qwen at ceiling, H1 / H2 untestable): `task.direct: false`
   already exists (no "X lives in ..." clues). First a first-round calibration at 4×2 direct false (6 silenced
   agents, clues all, 20 puzzles, 4 models; yaml only), then the clues-all arms if one Qwen agent lands at 30–70%.
3. **Steering queue**: steer_repel_gemma, steer_noise_gemma as prepared; steer_avoid_talk only with F86's own-line and
   content-free control arms (not implemented). steer_uncertainty_gemma (~9 L40 hours): F92 makes it a completeness
   run only; drop unless Gemma's numbers are wanted. The exact teacher-forced version (F91) only if the decomposition
   itself is to be reported. The review's untested vector (residual difference at the last prompt token with vs
   without the instruction line, F83) remains the open activation-communication test.

### Prepared 2026-12-14: the receiver line, harder puzzles, F86's controls, the Gemma steering grids (not run)

Proposals 1–3 of "Done 2026-12-13", prepared on the user's request. Code (checked by calling the prompt builders
directly, no model): `task.use_clues` (puzzle) adds "Clues the other players tell you are true as well: your answer
must satisfy their clues together with yours." under the received messages of an agent holding split clues, so round
1's prompt is the share run's (absent with clues all or without messages); `steering.source: own_actions` (the agent's
own pairs from every earlier round; via text "You already tried 'a' and 'b'; ... Try a different combination.") and
`reminder` (via text only, from round 1: "Try a combination you have not tried yet."). Expanded statically with
`sweep.py plan`: 160, 60, 480, 480, 80 distinct runs.

| grid | what | runs | blocks | gate |
|---|---|---|---|---|
| `puzzle_use_clues` | puzzle_pool_share + `use_clues` (F90): is the receiver the bottleneck? Same puzzles, deals, seeds; pairs by puzzle with puzzle_pool_share; readouts: solved, told-clue kept, Qwen3-8B's "only clue" rate (k28) | 160 | SHARDS=4: 0 qwen3-4b rtx2080 (~8 h), 1–3 qwen3-8b, gemma3-4b, gemma3-12b L40 (2–5 h) | unit 0 |
| `puzzle_hard_calibration` | 4×2 `direct: false` (9–10 clues instead of 5–7), first round, 6 silenced agents with all clues, 20 puzzles: does a Qwen agent land at 30–70%? (F87, F88) | 60 | SHARDS=3: 0 qwen3-4b rtx2080, 1 qwen3-8b, 2 gemma3-12b L40 (1–3 h each) | none (no new code) |
| `steer_text_controls` | repel_text / own_text / reminder_text, isolated and fully connected, main's 40 targets (F86; replaces steer_avoid_talk). Only repel_text − own_text > 0 credits teammates; isolated repel_text replays steer_repel's | 480 | SHARDS=2: 0 qwen3-4b rtx2080 (~7 h), 1 qwen3-8b L40 (~4 h) | units 20, 40, 120 |
| `steer_repel_gemma` | as prepared 2026-12-09 + own_text, reminder_text | 480 | SHARDS=2, L40: 0 gemma3-4b, 1 gemma3-12b | units 0, 60 |
| `steer_noise_gemma` | unchanged (2026-12-09) | 80 | one L40 block | unit 0 |

Commands (giano, main checkout, once the user has pushed the commit; at most 3 jobs run at once, the rest wait in the
queue, so submit in this order of priority):
```bash
cd /scratch.hpc/giacomo.antonelli4/Multi-Agent-Framework
source scripts/slurm/env.sh && source "$MAS_VENV/bin/activate"
squeue -u $USER; git status --short | grep -v '^??'     # both empty
git pull
for g in puzzle_use_clues puzzle_hard_calibration steer_text_controls steer_repel_gemma steer_noise_gemma; do python scripts/sweep.py plan configs/experiments/$g.yaml; done
# expect 160, 60, 480, 480, 80 distinct runs
X=--exclude=slurmng-n1.cs.unibo.it,slurmng-n3.cs.unibo.it; R=--partition=rtx2080; S=scripts/slurm/sweep.sbatch
D="--kill-on-invalid-dep=yes --dependency=afterok"

G=configs/experiments/puzzle_use_clues.yaml
GATE=$(SWEEP_SHARDS=160 sbatch --parsable $R --array=0 --time=00:45:00 $S $G)
SWEEP_SHARDS=4 sbatch $D:$GATE $R --array=0 $S $G
SWEEP_SHARDS=4 sbatch $D:$GATE $X --array=1-3 $S $G

G=configs/experiments/puzzle_hard_calibration.yaml
SWEEP_SHARDS=3 sbatch $R --array=0 $S $G
SWEEP_SHARDS=3 sbatch $X --array=1-2 $S $G

G=configs/experiments/steer_text_controls.yaml
GATE=$(SWEEP_SHARDS=480 sbatch --parsable $R --array=20,40,120 --time=00:45:00 $S $G)
SWEEP_SHARDS=2 sbatch $D:$GATE $R --array=0 $S $G
SWEEP_SHARDS=2 sbatch $D:$GATE $X --array=1 $S $G

G=configs/experiments/steer_repel_gemma.yaml
GATE=$(SWEEP_SHARDS=400 sbatch --parsable $X --array=0,60 --time=00:45:00 $S $G)
SWEEP_SHARDS=2 sbatch $D:$GATE $X --array=0-1 $S $G

G=configs/experiments/steer_noise_gemma.yaml
GATE=$(SWEEP_SHARDS=40 sbatch --parsable $X --array=0 --time=00:45:00 $S $G)
SWEEP_SHARDS=1 sbatch $D:$GATE $X --array=0 $S $G
```
Gate checks (login node, JSON only): puzzle_use_clues' qwen3-4b replicate 0 has the line in its round-2 and round-3
prompts and not in round 1 (`grep -c "tell you are true" runs/puzzle_use_clues/*/base/seed0_rep0/events.jsonl`);
steer_text_controls' own_text run has `steering.text` starting "You already tried" from round 1 and naming only pairs
the agent played, reminder_text has the fixed line on rounds 1–3 and none on round 0. After the jobs: evaluate, list
the Slurm logs and download each grid as in section 3 (`run_<grid>/`). Analysis: k28 for puzzle_use_clues (add the
arm), a calibration table like k17's for puzzle_hard_calibration, k23 for the steering grids (it still points at
`run_steer_avoid_talk/`: add steer_text_controls' arms and the contrasts repel_text − own_text, own_text −
reminder_text, line − silenced, talk + line − talk).

### Next (2026-12-09): prepared (yaml only, expanded statically) and proposed

Steering stays a main line. What the round says: injection is a forceful but unselective, item-level push (F82, F83);
what worked is text that says *what was already done* (F81) or *what to do next* (F78, F83's instruction line). The
prepared grids follow the one that beat the silenced team; the vector arms that remain are Gemma's only.

| grid | what | runs | partition | gate |
|---|---|---|---|---|
| `steer_avoid_talk` (superseded 2026-12-14 by `steer_text_controls`, file deleted) | main's fully connected Qwen teams + the "already tried, try something different" line: does it undo talk's herding (F81, F16)? pairs with main base / all_independent and steer_repel's repel_text | 80 | block 0 rtx2080 (qwen3-4b), 1 L40 (qwen3-8b) | unit 0 |
| `steer_repel_gemma` | steer_repel for gemma3-4b, gemma3-12b: repel and random vectors (L0.5, a0.032, exploratory, F77), repel_text (F74: offline the line works for Gemma) | 320 | L40, blocks 0–1 | units 0, 40 |
| `steer_noise_gemma` | steer_noise for gemma3-4b at alpha 0.032 (F79): H1, H2 against diversity's gemma3-4b cells | 80 | L40, one block | unit 0 |

Commands (giano, main checkout, **only once `squeue -u $USER` is empty**: puzzle_pool blocks 3–7 and puzzle_pool_share
1–3 still run, and a pull while they run changes their provenance, F41). Models are in the cache. The three yaml
files were pushed on 2026-12-10 (`c8307f3`).

```bash
cd /scratch.hpc/giacomo.antonelli4/Multi-Agent-Framework
source scripts/slurm/env.sh && source "$MAS_VENV/bin/activate"
git pull
for g in steer_avoid_talk steer_repel_gemma steer_noise_gemma; do python scripts/sweep.py plan configs/experiments/$g.yaml; done
# expect 80, 320, 80 distinct runs
X=--exclude=slurmng-n1.cs.unibo.it,slurmng-n3.cs.unibo.it

G=configs/experiments/steer_avoid_talk.yaml
GATE=$(SWEEP_SHARDS=80 sbatch --parsable --partition=rtx2080 --array=0 --time=00:45:00 scripts/slurm/sweep.sbatch $G)
SWEEP_SHARDS=2 sbatch --dependency=afterok:$GATE --kill-on-invalid-dep=yes --partition=rtx2080 --array=0 scripts/slurm/sweep.sbatch $G
SWEEP_SHARDS=2 sbatch --dependency=afterok:$GATE --kill-on-invalid-dep=yes $X --array=1 scripts/slurm/sweep.sbatch $G

G=configs/experiments/steer_repel_gemma.yaml
GATE=$(SWEEP_SHARDS=240 sbatch --parsable $X --array=0,40 --time=00:45:00 scripts/slurm/sweep.sbatch $G)
SWEEP_SHARDS=2 sbatch --dependency=afterok:$GATE --kill-on-invalid-dep=yes $X --array=0-1 scripts/slurm/sweep.sbatch $G

G=configs/experiments/steer_noise_gemma.yaml
GATE=$(SWEEP_SHARDS=40 sbatch --parsable $X --array=0 --time=00:45:00 scripts/slurm/sweep.sbatch $G)
SWEEP_SHARDS=1 sbatch --dependency=afterok:$GATE --kill-on-invalid-dep=yes $X --array=0 scripts/slurm/sweep.sbatch $G
```

Download as in section 3 (`run_steer_avoid_talk/`, `run_steer_repel_gemma/`, `run_steer_noise_gemma/`); k23 and k25 read
them once there. The n1 check (`ecc_n1.out`, section 3) is still to submit.

Proposed, need code first (prepare on the user's OK):
1. **Superseded 2026-12-10** (the user told the tutor the main puzzle task is the 2-category one; rethink around
   puzzle_pool's 4×2 once k21 runs). **Puzzle prompt p2 + `puzzle_main`** (F80): a format line and example with three categories ("name: item, item,
   item", one item per category in the listed order), checked on a 4×3 recal (qwen3-4b, qwen3-8b, gemma3-12b, 20
   puzzles, 60 runs); then `puzzle_main` at 4×3, clues all, those three models, max_tokens 1536, versions base /
   all_independent / one_agent, 40 puzzles (360 runs), qwen3-4b on L40 or `wall_clock_s` 7200 (88 s a call on rtx2080).
2. **Holders tell a plan** (F78, live): a share-instruction variant asking holders to tell how their recipe leads to the
   target ("make X with a and b, then X and Y make T" once both are known), on renamed_made_share's teams; the agent
   holding the intermediate must not be sent back to step one (F78's remake push).
3. The avoid line where talk hurts most next: 12 agents (size12), puzzles (answers already given instead of pairs
   tried: diversity for any-of-6, against the vote).
Still open, not prepared: graded asymmetry, a second 8B family, the pages (results.html), C5.

### Next (2026-12-05, second round): done (submitted 2026-12-05, analysed 2026-12-09)

Steering is a main line (the user, 2026-12-05). Everything in this list is prepared and checked statically.

| job | what | partition | gate |
|---|---|---|---|
| steer_score gemma3-4b, gemma3-12b | attract, state, repel, plan with alphas 0.002–0.032 on main, renamed(_share), renamed_made(_share) → `runs_steer_gemma` | L40 | none (k18 reads only main / renamed / renamed_share) |
| steer_score plan qwen3-4b, qwen3-8b | plan at L0.67, alphas 0.25 and 0.5, the four split grids → `runs_steer_plan` | rtx2080, L40 | none |
| steer_repel | qwen3-4b (block 0), qwen3-8b (block 1); 480 runs | rtx2080, L40 | units 0, 80 |
| steer_repel_llama | llama3.2-3b; 240 runs | rtx2080 | units 0, 80 |
| steer_attract | qwen3-4b, qwen3-8b; 160 runs | rtx2080, L40 | unit 0 |
| steer_notes | qwen3-4b, qwen3-8b; 640 runs | rtx2080, L40 | units 0, 80 |
| steer_noise | qwen3-4b, llama3.2-3b, alpha 0.8; 160 runs | rtx2080 | unit 0 |
| steer_noise_screen_gemma | gemma3-4b, alphas 0.002–0.032; 200 runs | L40 | none |
| puzzle_recal | 3×3, 4×3 at 1536 tokens; 4 models; 160 runs | 0 rtx2080, 1–3 L40 | none |
| puzzle_pool | 4×2, clues all / split, 3 versions; 4 models; 960 runs | 0–1 rtx2080, 2–7 L40 | unit 40 |
| puzzle_pool_share | 4×2 split + share_clues; 160 runs | 0 rtx2080, 1–3 L40 | unit 0 |

**State 2026-12-09 (morning):** everything in the table finished and is downloaded (`run_puzzle_recal/`, `run_steer_attract/`,
`run_steer_noise/`, `run_steer_noise_screen_gemma/`, `run_steer_notes/`, `run_steer_repel/`, `run_steer_repel_llama/`,
scores in `run_steer_gemma/` (attract, state, repel, plan) and `run_steer_plan/` (plan), scoring logs in
`run_steer_logs/`; events.jsonl counts = distinct runs), not yet analysed, except puzzle_pool blocks 3-7 and
puzzle_pool_share 1-3, resubmitted 2026-12-09 (blocks 0-2 / 0 done, on giano). `docs/analysis/k21.py` (puzzle_pool
+ share) is written and tested on relabelled calibration runs only. Analysed the same day (F77–F84, above), except
puzzle_pool(_share).

Analysis when they come back: k18 on `run_steer_gemma` (Gemma's strengths, then Gemma's live grids), k19 on the
Gemma screen, k20 part 2 on `run_steer_plan` and `run_steer_gemma`; new scripts for the live steering grids (repel −
silenced, repel − repel_text, told − renamed_made_share, notes − notes_text, notes_nodecoys − silenced, the logs of
what agents play) and for the puzzles (solved_any / solved_vote, talk − silenced, split vs one agent, share). Then
`puzzle_main` (clues all; size and models from puzzle_recal) and Gemma's live steering grids.
Still open, not prepared: graded asymmetry, a second 8B family, the pages (results.html), C5.

### Next (2026-12-05, first version; a–c prepared, d–e done in the second round)

1. **Steering, in order** (F72–F75; the user decides which):
   a. Rescore gemma3-4b and gemma3-12b with `--alphas 0.002,0.004,0.008,0.016,0.032 --out runs_steer_gemma` (2 L40
      jobs from MAF-tools, `--exclude=slurmng-n1.cs.unibo.it`, no gate: only the alphas changed since 77845 / 77847);
      download to `run_steer_gemma/`, then `python docs/analysis/k18.py docs/analysis run_steer_gemma`.
   b. `steer_noise_screen_gemma` (gemma3-4b, alphas 0.002–0.032, 200 units, one L40 block, no gate: steer_noise_screen
      ran on gemma3-4b with 0 failures); download to `run_steer_noise_screen_gemma/`, analyse with k19. Then a small
      Gemma `steer_noise` grid of its own at the alpha the screen picks (variants cross every model).
   c. `steer_noise` for qwen3-4b and llama3.2-3b at alpha 0.8, layer 0.5 (80 units, 160 runs; SWEEP_SHARDS=2, both
      rtx2080; gate on unit 0: the first live run of noise with talk). Pairs with `diversity` (H1, H2).
   d. A text "avoid" task option (a line listing teammates' previous pairs and asking for another, the live twin of
      steer_score's avoid_text), then `steer_repel` with qwen3-4b and qwen3-8b at layer 0.67, alpha 0.5, with a text
      arm: without it a gain cannot be credited to the vector (F74).
   e. `steer_notes` (no-decoy arms are the clean test) and `steer_attract`, Qwen only, layer 0.67, alpha 0.5: does
      forced uptake make teams solve, and what do decoys cost (F72).
2. **Puzzles**: re-measure 3×3 / 4×3 with `max_tokens` 1536, then choose `puzzle_main`'s sizes (F71).
3. **Report**: sections for F68–F75.
4. Copy the corrected Llama and Qwen3-8B counterfactual scores from `run_counterfactual_new/` into
   `run_counterfactual/`.

### Earlier "Next" (2026-12-01; item 1 done 2026-12-03)

1. **Rescore llama3.2-3b and qwen3-8b** with the corrected `answers()` (qwen3-4b optional: its scores miss the
   "'\n" mass of 5–13% of its answers). On the local machine: commit and push `scripts/counterfactual.py`. On giano,
   in `MAF-tools`: `git pull`, move the old outputs of those models aside (the script skips runs already scored),
   then submit (same grids and cells as 76546–76550, `--cells fully_connected`; llama also followup depth 1 as the
   validation). Check: the `check` difference and, locally, k15.py part 0 (median near 0 against rescore for all).
   Then rerun k15.py and `make_data_v2.py`, and extend `sec-cf` / F67 to Llama and Qwen3-8B.
2. **Then, in order** (the report's "Prossimi passi", rewritten 2026-11-26): receiver-side arms aimed at the agent
   that needs two steps (who-knows-what directory, an instruction to tell the whole plan "first make X with a and b,
   then combine it with Y", a track-record line, 2–3 paraphrases of the share sentence), on renamed + made + share;
   a single agent with the team's budget and a varying prompt (shuffled inventory, failed tries highlighted) to
   separate pooling from breaking the loop (F66); the would-be-inbox baseline in `metrics.py` (F64); graded asymmetry
   (path notes dealt to 1, 2, 3, 6 agents; needs `deal_notes` to take k); a second 8B family (Llama 3.1-8B) on
   renamed + made. New grids use `rename` + `mark_made` (F65). The placebo-message arm is dropped (F67).
3. Pages: `docs/results.html` and `docs/changes_2026-11-06.html` stop at F44 and were never republished (section 6);
   rebuild or retire them.
4. Older ideas still open: mixed teams on more targets with the hub rotated (F49); the review's C5 (stamped,
   deduplicated message and result lists); a summary relay for the small models (2607.16133); qwen3-4b's split-talk
   drop with the made line (F65).

## 8. Working with the user

- Log **every new finding from results** in `FINDINGS.md` (numbered, evidence with sources, what it changes, status
  open / acted on / superseded / closed), and update older entries when new results change them.
- Do not commit unless asked. When asked, give small commits as `git add` + `git commit -m` lines; the user runs
  them. Messages follow the repo's style (imperative, one line).
- The user edits files too (often shortening comments): treat changes on disk as intended, mention only real problems.
  Match the code's style: short comments, plain names.
- Give exact commands for the cluster, say where to run them (local machine or giano), and gate long jobs on a short
  test. Check models are downloaded before submitting. Ask before anything destructive.
- Analysis: use `runs.csv` (one row per run; `run_dir` identifies shared runs, count them once when pooling), pair
  runs by (model, protocol, task setting, replicate, version), report paired bootstrap 95% intervals resampled by
  target (`lib.boot(..., cluster=replicate)` in `docs/analysis/`), and use `solved_any` for team success
  (`ended_by: all_solved` means every agent solved, F4). Report depth-2 results of the grids before hints2 also
  without shortcut targets (`docs/analysis/short200.json`, F32). Compare LLM teams with the random agents.
- Look at the logs (`events.jsonl`: `llm_call`, `env_step`, `msg_published`) to explain a result, not only the
  success rates: most findings came from there (F17, F34, F38).
- Claude's memory for this project holds: log findings, the cluster notes, this handoff, and "no local runs".
