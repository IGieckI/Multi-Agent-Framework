# Critical review of the steering line (2026-12-11)

A review of the steering code (`framework/agents/backends/steering.py`, `hf_local.py`, `engine.py`'s
`steer_request`, `scripts/steer_score.py`), the grids and the analysis behind F72–F85 (`k18`–`k26`). No new runs;
one check on downloaded data (F86, `docs/analysis/k27.py`). Nothing here is implemented yet.

What holds: the mechanics (hook, cached scoring checked against a full forward, directions drawn from their own
generator so sampling seeds are untouched, steering logged per call), paired designs (steered vs unsteered twin, same
seeds), strength picked on even replicates and reported on odd, and the Gemma scale problem found and worked around
(F75, F77). No implementation bug that would make the numbers wrong was found.

## 1. F81 is a reminder effect, not communication (checked on data: F86)

F81 reads "Other players already tried 'a' and 'b'. Try a different combination." as the first message that beats the
silenced team on shared information. But silenced Qwen agents agree (F55), so teammates' pairs are mostly the agent's
own, and the prompt already lists them under "Task invalid combinations".

`run_steer_repel` (k27.py), turns from round 1:

| | line lists only the agent's own earlier pairs | own replay after such a line | after a line with new pairs | silenced |
|---|---|---|---|---|
| qwen3-4b | 65% of turns | 33% | 31% | 74% |
| qwen3-8b | 65% of turns | 44% | 51% | 80% |

The drop in own replays does not depend on new content: the line makes the agent's own failures salient and says
"try something different", which breaks the own-failure loop (F44).

To do: two control arms, the same line built from the agent's own previous pairs ("You already tried 'a' and 'b'. Try
a different combination.") and a content-free one ("Try a combination you have not tried yet."). Only repel_text −
own-line > 0 credits teammates' information. `steer_avoid_talk` (queued) needs the same controls to be read.

## 2. "Vectors carry items, not pairs" (F82, F83) follows from how the vector is built

- **Token-mean construction**: a pair's vector is the mean activation over the tokens of `'a' and 'b'`
  (`steering.py:186-188`), close to an unordered bag of the two items. A vector toward several pairs (told pairs with
  decoys, the notes' two recipes) is a superposition of all their items: unselective by construction.
- **Injected at every generated token** (`steering.py:76`), including while the model writes the second item and
  made-up names. That alone explains "'berok' and 'berok'" and the garbled names ('ferok', 'vupok') of F83.
- **Live random control is isotropic Gaussian**: norm-matched, not effect-matched. Most of its energy falls in
  directions the model ignores. Offline the control was another inventory pair's vector (swap); live it was not, so
  F82's "the vector's content costs, not the perturbation" does not follow, and repel − random is weaker than it looks.

F72, F82, F83 are marked closed; that holds for this construction, not for activation communication in general.

To do: a vector from the text that works: the residual difference at the last prompt token between the prompt with
the instruction line ("Try one of these combinations: ...", 100% in F83) and without it, injected at that position
only (or only until the first item is written). If that also fails, the negative result is real. Use a swap-pair
vector as the live control.

## 3. `steer_uncertainty` (~95 GPU-hours): biased estimator, and the quantity is computable exactly

- **Miller-Madow bias under common random numbers**: every agent's sampling seed is the same under all 8 directions,
  so with a small push the 96 pooled answers are ~12 answers repeated 8 times. `k26.py:61-64` corrects the pooled
  entropy by (K−1)/192 and each direction's by (K−1)/24 (K = distinct answers), so the between-direction
  ("epistemic") part comes out negative in proportion to K even when the vector changes nothing; its AUROC partly
  re-measures disagreement.
- **Exact alternative**: in round 0 all 12 agents get one identical prompt (checked: 1 distinct prompt; a depth-2
  target with 3 items has 6 pairs). The exact distribution over pairs under each direction comes from teacher forcing
  with `steer_score.py`'s machinery: exact within / between entropies (expected entropy, mutual information) for 120
  targets × 17 conditions in an estimated GPU-hour or two, with no sampling noise.
- **Uneven dose**: a random direction's effect depends on how much it falls on a few high-variance dimensions, so the
  8 directions differ in effective strength and part of the between-direction spread is that. TokUR perturbs weights
  (low-rank), closer to what the cited papers mean by epistemic.

To do: hold queue item 3 (`steer_uncertainty`, `steer_uncertainty_gemma`); write an exact-distribution scoring of the
first-round prompt instead (plain + directions, all inventory pairs, both orders and line endings as in
`steer_score.py`), then compute the decomposition exactly. If a sampled grid is still wanted, fix the estimator first
(no Miller-Madow mismatch between pooled and within; or independent seeds per direction).

## 4. Smaller issues

- **Alpha is not comparable across models**: the scale is alpha × the residual norm at one chat-template token (Gemma's
  is a massive-activation sink; Qwen's 31–155, Llama's 7–13). Log the median content-token norm next to the scale to
  see how far the last token is from typical for Qwen and Llama.
- **F85 is underpowered**: 40 targets, AUROC interval [0.23, 0.62]: "no signal" excludes only large effects.
- **F73 (state transfer) closed on a weak position**: the last prompt token is the chat template's, the same for every
  agent (as F73 notes); a content position was not tried.
