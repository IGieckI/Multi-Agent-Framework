# Hypotheses to carry beyond WordCraft (written 2026-12-01, before the diversity and puzzle grids ran)

What WordCraft suggests, stated so that a second task can refute it. Each line: the claim, where it comes from, what
would count against it.

## H1. Independent attempts are worth disagreement times accuracy
- From F5, F30, F55, F57: a silenced team beats one agent by how often its agents' answers differ; a model whose
  agents agree (Qwen, Gemma: 86-91% on the modal first pair) gains nothing from more agents, Llama (56%) does.
- Test on WordCraft (`diversity_screen`, `diversity`): temperature, per-agent inventory order and per-agent personas
  raise Qwen3-4B's and Gemma3-4B's disagreement (first-round modal share, from the screen). Prediction: their
  silenced team - mean agent gap rises as F55's model predicts from the per-target rates of the same runs, unless
  accuracy per agent falls (then the gain is smaller; random agents are the limit: all disagreement, no accuracy).
- Against: disagreement rises and the gap does not (the gain is not disagreement), or the gap rises with no change
  in disagreement.
- Test on puzzles (`puzzle_main`, clues all): the same relation with success by any agent; by the team's vote,
  more disagreement can hurt (no oracle picks the right answer).

## H2. When everyone holds the same information, all-to-all talk removes diversity and costs success
- From F16, F17, F24-F26, F63, F64 (the distinct-paths and success parts, not the adoption counts).
- Test: `diversity` base - all_independent in every variant: talk should erase the induced diversity (talk team's
  first-round vs later-round modal share) and the gain it brought. `puzzle_main` clues all: talk - silenced < 0 by
  any agent; by vote it may help (agreement is what a vote needs).
- Against: induced diversity survives talk, or talk helps puzzles by any agent.

## H3. When information is split, talk pools it, if holders tell and receivers can use it in one step
- From F59, F61, F65-F67: with made-up names silenced split teams solve 0%, talk +17.5 to +45, the share instruction
  up to 97.5%; a told recipe moves only the agent that can play it now.
- Test: `puzzle_main` clues split (no agent can solve alone, `solutions_left` > 1 for everyone): talk - silenced > 0,
  growing with model size; a share-instruction grid next. Puzzles need every share combined, not one step: if
  receivers fail to use told clues, the one-step limit of F67 is general.
- Against: talk pools nothing on puzzles for any model.

## H4. Memorised knowledge can pass for communication
- From F52, F61: with real names, silenced split teams solved 20-50% by guessing.
- Puzzles are drawn at random, so nothing can be recalled: silenced split puzzle teams should solve at chance
  (1 / (people!)^categories) plus what partial clues allow.

## Not hypotheses, but checks
- `diversity` plain must replay followup's / main's runs (F23).
- `renamed_made_shuffle`: does a single Qwen agent with a new inventory order every round escape the loop (F66)?
  Prediction: its one_vs_multi_token success rises above 55% (qwen3-8b) / 60% (qwen3-4b) and its distinct pairs
  per unsolved run above 1.0.
