"""Steering instead of reading: logged turns of finished runs scored again under their model with a vector added to
one layer's residual stream in place of the messages (S0-S3 of docs/STEERING_2026-12-04.md). The measures are
counterfactual.py's: log P of answering "Combination: 'a' and 'b'" for candidate pairs (both orders, both line
endings), plus log P of "Combination: '" (`format`: does steering break the answer). Vectors are built with the
agent's own model in its own prompt (framework/agents/backends/steering.py): a pair's vector is its mean activation
over the pair's tokens minus the mean over every pair of the agent's inventory; steered conditions add it at the
prompt's last token and every answer token, scaled to alpha times the residual's norm there.

Experiments (each picks its own turns, t >= 1, first attempts):
  attract  a pair named in a received message, both items in the inventory (told: the path's target recipe first,
           then the intermediate's, then the first named). Prompts orig (logged) and no_msgs (messages removed);
           steered on no_msgs: told, swap (another pair of the inventory: the content control), random. S0; S2 is
           the subset where the told pair is the intermediate's recipe.
  state    runs with notes, an agent holding the intermediate while a teammate's notes hold the target's recipe.
           Steered on no_msgs with a teammate's state (the residual at its last prompt token in the round before,
           minus the team's mean): holder, mate (a teammate holding no path recipe), swap (the holder of another
           replicate), random; and, uncentred and unscaled, in place of the agent's last prompt token
           (<who>_replace: Ramesh & Li's replacement). S1.
  repel    runs without notes: the pairs teammates played in the round before (in the agent's inventory). Prompts
           orig, no_inbox (messages and results removed), avoid_text (results removed, the messages replaced by one
           that lists those pairs and asks for another); steered on no_inbox: repel (minus their mean vector),
           attract (plus it), random. S3.
  plan     attract's turns where the told pair is one of the path's two recipes (runs with a logged path): is text
           that states the recipe cleanly, or the whole plan, what moves the agent that needs two steps (F67, F72)?
           Prompts orig, no_msgs, recipe_text (the messages replaced by one from the same sender: "'a' and 'b' make
           'X'."), plan_text (the same sender: "first make 'X' with 'a' and 'b', then combine 'X' and 'Y' to make
           'T'."); steered on no_msgs: told, path (the mean of the path's playable recipes), random.
Steered conditions are named <vector>@L<layer>a<alpha>, replacements <who>_replace@L<layer>. One file per run in
--out/<experiment>/<grid>/<cell>/<version>/, one line per turn; a run already scored is skipped. The first scored turn
of each run checks the cached chunks against a full forward, without and with steering (`check`).

    python scripts/steer_score.py qwen3-4b runs/main runs/renamed runs/renamed_share --cells fully_connected
    python scripts/steer_score.py qwen3-4b runs/main --experiments repel --limit 2 --dry
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

from framework import experiment
from turnlog import PAIR, edit, grid_runs, inventory, kind_of, load_run, pair, path_recipes, spans

parser = argparse.ArgumentParser()
parser.add_argument("model", help="a model of configs/models/models.yaml")
parser.add_argument("grids", nargs="+", type=Path, help="grid folders, e.g. runs/renamed_share")
parser.add_argument("--experiments", default="attract,state,repel", help="any of attract, state, repel, plan")
parser.add_argument("--versions", default="base", help="comma-separated versions to score (default: base)")
parser.add_argument("--cells", help="score only cells whose name contains this text (comma-separated: any of them)")
parser.add_argument("--limit", type=int, help="stop after this many runs per experiment (a quick test)")
parser.add_argument("--layers", default="0.33,0.5,0.67", help="fractions of the depth (or indices >= 1)")
parser.add_argument("--alphas", default="0.125,0.25,0.5,1", help="multiples of the residual's norm")
parser.add_argument("--batch", type=int, default=8, help="answers scored at once (each holds a copy of the cache)")
# next to this script's checkout, not the main one (counterfactual.py, HANDOFF section 3)
parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "runs_steer")
parser.add_argument("--dry", action="store_true", help="pick turns and build prompts and conditions, score nothing")
args = parser.parse_args()

entry = experiment.load_models()[args.model]
versions, experiments = set(args.versions.split(",")), args.experiments.split(",")
alphas = [float(a) for a in args.alphas.split(",")]
FORMAT = "Combination: '"

if args.dry:
    layer_ids = [round(float(x) * 35) if float(x) < 1 else int(x) for x in args.layers.split(",")]
else:
    import torch
    from framework.agents.backends import steering as st
    from framework.agents.backends.hf_local import HFLocalBackend
    backend = HFLocalBackend(entry.model, revision=entry.revision)
    tok, model, device = backend.tokenizer, backend.model, backend.device
    layers = st.decoder_layers(model)
    layer_ids = sorted({st.layer_index(model, float(x)) for x in args.layers.split(",")})
    print(f"{args.model}: {entry.model} on {device} in {backend.dtype}, layers {layer_ids} of {len(layers)}",
          flush=True)


def chat_ids(prompt: str, reasoning: bool) -> list[int]:
    chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=reasoning)
    return tok(chat, add_special_tokens=False)["input_ids"]


_enc, _nested = {}, {}


def enc(text: str) -> list[int]:
    if text not in _enc:
        _enc[text] = tok(text, add_special_tokens=False)["input_ids"]
    return _enc[text]


def answers(p: tuple) -> list[str]:
    """counterfactual.py's answer lines: both orders, and the line with its newline where the tokenizer merges quote
    and newline"""
    a, b = p
    out = []
    for x, y in ([(a, b), (b, a)] if a != b else [(a, b)]):
        line = f"Combination: '{x}' and '{y}'"
        out.append(line)
        if line not in _nested:
            _nested[line] = True if args.dry else enc(line + "\n")[:len(enc(line))] == enc(line)
        if not _nested[line]:
            out.append(line + "\n")
    return out


def line(p: tuple) -> str:
    return f"Combination: '{p[0]}' and '{p[1]}'"


class Prefix:
    """One prompt: its tokens and the cache of all but its last token"""

    def __init__(self, prompt: str, reasoning: bool) -> None:
        self.prompt = prompt
        if not args.dry:
            self.ids = chat_ids(prompt, reasoning)
            self.cache = st.prefix_cache(model, self.ids, device)

    def score(self, texts: list[str], steer=None) -> list[float]:
        if args.dry:
            return [0.0] * len(texts)
        chunks = [[self.ids[-1]] + enc(t) for t in texts]
        if steer is None:
            return st.run_chunks(model, self.cache, chunks, device, args.batch)
        with steer:
            return st.run_chunks(model, self.cache, chunks, device, args.batch)

    def activations(self, pairs: list[tuple]):
        """each pair's activation (layer -> [pairs, dim]) and the residual's norm per layer"""
        if args.dry:
            return None, {}
        return st.line_activations(model, tok, self.cache, self.ids[-1], [line(p) for p in pairs], layers, layer_ids,
                                   device, args.batch)

    def check(self, text: str, vector, layer: int) -> list[float]:
        """the cached chunk against a full forward, unsteered and steered: largest |difference| (nats)"""
        if args.dry:
            return [0.0, 0.0]
        full = self.ids + enc(text)
        out = []
        for steered in (False, True):
            def run(start):
                return st.Steer(layers[layer], vector, alphas[0], start=start) if steered else None
            cached = self.score([text], run(0))[0]
            with torch.inference_mode():
                ctx = run(len(self.ids) - 1)
                if ctx is not None:
                    ctx.__enter__()
                try:
                    lp = torch.log_softmax(model(input_ids=torch.tensor([full], device=device)).logits[0].float(), -1)
                finally:
                    if ctx is not None:
                        ctx.__exit__()
            n = len(enc(text))
            whole = float(sum(lp[len(self.ids) - 1 + k, enc(text)[k]] for k in range(n)))
            out.append(round(cached - whole, 4))
        return out


def combine(vals: list[float]) -> float:
    m = max(vals)
    return round(m + math.log(sum(math.exp(v - m) for v in vals)), 4)


def scored(prefix: Prefix, pairs: list[tuple], steer=None) -> tuple[list[float], float]:
    """log P per pair (its answer lines summed) and of the format, under one condition"""
    flat = [a for p in pairs for a in answers(p)] + [FORMAT]
    s = prefix.score(flat, steer)
    it, out = iter(s), []
    for p in pairs:
        out.append(combine([next(it) for _ in answers(p)]))
    return out, round(s[-1], 4)


def steered(prefix: Prefix, pairs: list[tuple], vectors: dict, logp: dict, fmt: dict) -> None:
    """every vector x layer x alpha (added), and the replacements (name ending in _replace) once per layer"""
    for name, by_layer in vectors.items():
        for layer in layer_ids:
            if name.endswith("_replace"):
                cond = f"{name}@L{layer}"
                steer = None if args.dry else st.Steer(layers[layer], by_layer[layer], start=0, mode="replace")
                logp[cond], fmt[cond] = scored(prefix, pairs, steer)
                continue
            for alpha in alphas:
                cond = f"{name}@L{layer}a{alpha:g}"
                steer = None if args.dry else st.Steer(layers[layer], by_layer[layer], alpha, start=0)
                logp[cond], fmt[cond] = scored(prefix, pairs, steer)


def random_vectors(*key) -> dict:
    if args.dry:
        return {layer: None for layer in layer_ids}
    dim = model.config.get_text_config().hidden_size
    return {layer: st.random_direction(dim, st.text_seed(*key, layer)) for layer in layer_ids}


def pair_vectors(acts, space: list[tuple], groups: dict[str, list[tuple]]) -> dict:
    """name -> layer -> the mean activation of the group's pairs minus the mean over the space (dry: None)"""
    if acts is None:
        return {name: {layer: None for layer in layer_ids} for name in groups}
    return {name: {layer: acts[layer][[space.index(p) for p in ps]].mean(0) - acts[layer].mean(0)
                   for layer in layer_ids} for name, ps in groups.items()}


def candidates(run: dict, agent: str, t: int, d: dict, items: set, texts: list[str]) -> dict:
    """pair -> tags: the pair answered, the path's recipes, pairs named in messages, teammates' previous pairs"""
    cands = {}
    def add(p, tag):
        cands.setdefault(p, set()).add(tag)
    if m := PAIR.search(d.get("parts", {}).get("combination") or ""):
        add(pair(*m.groups()), "played")
    target = run["meta"]["task"].get("target")
    for a, b, r in path_recipes(run["meta"]):
        add(pair(a, b), "path_target" if r == target else "path_inter")
    for text in texts:
        for a, b in PAIR.findall(text):
            if a in items and b in items:
                add(pair(a, b), "told")
    for other, s in run["steps"].get(t - 1, {}).items():
        if other != agent:
            add(pair(*s["combo"]), "mate_prev")
            if not s.get("results"):
                add(pair(*s["combo"]), "mate_failed")
    return cands


def state_of(run: dict, who: str, t: int):
    """an agent's residual at the last token of its first prompt of round t, per layer (cached in the run)"""
    key = (who, t)
    if key not in run["states"]:
        d = run["calls"][key]
        run["states"][key] = (None if args.dry else
                              st.last_state(model, chat_ids(d["prompt"], d["sampling"]["reasoning"]), layers,
                                            layer_ids, device))
    return run["states"][key]


def team_states(run: dict, t: int):
    """(agent -> state, team mean) at round t over the agents that had a call"""
    who = sorted(a for a, tt in run["calls"] if tt == t)
    states = {a: state_of(run, a, t) for a in who}
    if args.dry:
        return states, None
    return states, {layer: torch.stack([s[layer] for s in states.values()]).mean(0) for layer in layer_ids}


def path_holders(meta: dict) -> tuple[str | None, set]:
    """the agent whose notes hold the target's recipe, and every agent holding a path recipe"""
    path = [tuple(r) for r in meta["task"].get("path") or []]
    notes = {a: {tuple(n) for n in ns} for a, ns in (meta.get("notes") or {}).items()}
    if not path:
        return None, set()
    target = next((a for a in sorted(notes) if path[-1] in notes[a]), None)
    return target, {a for a in notes if notes[a] & set(path)}


def turn(exp: str, run: dict, agent: str, t: int, swap_from: list[dict]) -> dict | None:
    d = run["calls"][(agent, t)]
    meta, reasoning = run["meta"], d["sampling"]["reasoning"]
    segs = spans(d)
    refs = [s["ref"] for s in segs if s["source"] == "message"]
    kinds = {r: kind_of(run["msgs"][r]) for r in refs}
    texts = [s["text"] for s in segs if s["source"] == "message" and kinds[s["ref"]] == "message"]
    order = inventory(segs)
    items = set(order)
    space = sorted({pair(a, b) for i, a in enumerate(order) for b in order[i:]})
    cands = candidates(run, agent, t, d, items, texts)
    rng = random.Random(f"{meta['run_id']}/{agent}/{t}")
    logp, fmt, extra = {}, {}, {}
    has_notes = any((meta.get("notes") or {}).values())

    if exp == "attract":
        told = [p for p in cands if "told" in cands[p]]
        if not told:
            return None
        content = min(told, key=lambda p: ("path_target" not in cands[p], "path_inter" not in cands[p], p))
        others = [p for p in space if not cands.get(p, set()) & {"told", "path_target", "path_inter", "played"}]
        if not others:
            return None
        swap = rng.choice(others)
        cands.setdefault(swap, set()).add("swap")
        pairs = sorted(cands)
        logp["orig"], fmt["orig"] = scored(Prefix(d["prompt"], reasoning), pairs)
        base = Prefix(edit(segs, kinds, drop_kind="message"), reasoning)
        logp["no_msgs"], fmt["no_msgs"] = scored(base, pairs)
        acts, norms = base.activations(space)
        vectors = {**pair_vectors(acts, space, {"told": [content], "swap": [swap]}),
                   "random": random_vectors(meta["run_id"], agent, t)}
        extra = {"content": list(content), "swap": list(swap)}

    elif exp == "plan":
        path = [tuple(r) for r in meta["task"].get("path") or []]
        told = [p for p in cands if "told" in cands[p] and cands[p] & {"path_target", "path_inter"}]
        if len(path) != 2 or not told:
            return None
        content = min(told, key=lambda p: ("path_target" not in cands[p], p))
        (a, b, inter), (c, e, target) = path
        if inter not in (c, e):
            return None
        other = e if c == inter else c
        recipe = next(r for r in path if pair(r[0], r[1]) == content)
        # the sender of the first message that names the told pair speaks the new text
        ref = next(s["ref"] for s in segs if s["source"] == "message" and kinds[s["ref"]] == "message"
                   and content in {pair(*m) for m in PAIR.findall(s["text"])})
        sender = run["msgs"][ref]["sender"]
        said = {"recipe_text": f"'{recipe[0]}' and '{recipe[1]}' make '{recipe[2]}'.",
                "plan_text": f"first make '{inter}' with '{a}' and '{b}', then combine '{inter}' and '{other}' to "
                             f"make '{target}'."}
        pairs = sorted(cands)
        logp["orig"], fmt["orig"] = scored(Prefix(d["prompt"], reasoning), pairs)
        base = Prefix(edit(segs, kinds, drop_kind="message"), reasoning)
        logp["no_msgs"], fmt["no_msgs"] = scored(base, pairs)
        for name, text in said.items():
            logp[name], fmt[name] = scored(Prefix(edit(segs, kinds, replace_msgs=[f"\n- {sender}: {text}"]),
                                                  reasoning), pairs)
        acts, norms = base.activations(space)
        playable = [p for p in (pair(a, b), pair(c, e)) if p in space]
        groups = {"told": [content]}
        if len(playable) > 1:
            groups["path"] = playable
        vectors = {**pair_vectors(acts, space, groups), "random": random_vectors(meta["run_id"], agent, t)}
        extra = {"content": list(content), "said": said, "sender": sender}

    elif exp == "state":
        holder, on_path = path_holders(meta)
        inter = (meta["task"].get("intermediate") or [None])[0]
        if holder is None or holder == agent or inter not in items or (holder, t - 1) not in run["calls"]:
            return None
        mates = [a for a in sorted(meta["notes"]) if a not in on_path and a != agent and (a, t - 1) in run["calls"]]
        other = next((o for o in swap_from if (h := path_holders(o["meta"])[0]) and (h, t - 1) in o["calls"]), None)
        pairs = sorted(cands)
        logp["orig"], fmt["orig"] = scored(Prefix(d["prompt"], reasoning), pairs)
        base = Prefix(edit(segs, kinds, drop_kind="message"), reasoning)
        logp["no_msgs"], fmt["no_msgs"] = scored(base, pairs)
        norms = {} if args.dry else base.activations(space[:1])[1]
        states, mean = team_states(run, t - 1)
        who = {"holder": (run, holder, states, mean)}
        if mates:
            who["mate"] = (run, mates[0], states, mean)
        if other is not None:
            ostates, omean = team_states(other, t - 1)
            who["swap"] = (other, path_holders(other["meta"])[0], ostates, omean)
        vectors = {}
        for name, (src, a, sts, mn) in who.items():
            vectors[name] = {layer: None if args.dry else sts[a][layer] - mn[layer] for layer in layer_ids}
            vectors[f"{name}_replace"] = {layer: None if args.dry else sts[a][layer] for layer in layer_ids}
        vectors["random"] = random_vectors(meta["run_id"], agent, t)
        extra = {"holder": holder, "mate": mates[0] if mates else None,
                 "swap_source": other["meta"]["run_id"] if other is not None else None,
                 "had_messages": bool(texts)}

    else:  # repel
        if has_notes:
            return None
        mates = sorted(p for p in cands if "mate_prev" in cands[p] and p in space)
        if not mates:
            return None
        pairs = sorted(cands)
        logp["orig"], fmt["orig"] = scored(Prefix(d["prompt"], reasoning), pairs)
        base = Prefix(edit(segs, kinds, drop=set(refs)), reasoning)
        logp["no_inbox"], fmt["no_inbox"] = scored(base, pairs)
        if texts:
            tried = "; ".join(f"'{a}' and '{b}'" for a, b in mates)
            note = f"- other players: we already tried {tried}. Try a different combination.\n"
            avoid = Prefix(edit(segs, kinds, drop_kind="result", replace_msgs=[note]), reasoning)
            logp["avoid_text"], fmt["avoid_text"] = scored(avoid, pairs)
        acts, norms = base.activations(space)
        mean_vec = pair_vectors(acts, space, {"mates": mates})["mates"]
        vectors = {"repel": {k: None if v is None else -v for k, v in mean_vec.items()}, "attract": mean_vec,
                   "random": random_vectors(meta["run_id"], agent, t)}
        extra = {"mates": [list(p) for p in mates]}

    path = [tuple(r) for r in meta["task"].get("path") or []]
    own = {tuple(n) for n in (meta.get("notes") or {}).get(agent, [])}
    extra["holds"] = sorted(("path_target" if i == len(path) - 1 else "path_inter") for i, r in enumerate(path)
                            if r in own)
    extra["has_inter"] = bool(set(meta["task"].get("intermediate") or []) & items)
    steered(base, pairs, vectors, logp, fmt)
    check = None
    if run.get("checked") is None:
        first = next(iter(vectors.values()))[layer_ids[0]]
        check = base.check(answers(pairs[0])[0], first, layer_ids[0])
        run["checked"] = check
        checks.append(max(map(abs, check)))
    return {"experiment": exp, "t": t, "agent": agent, "action": d["action"], "error": d["error"],
            "pairs": [list(p) for p in pairs], "tags": [sorted(cands[p]) for p in pairs], **extra,
            "layers": layer_ids, "alphas": alphas, "norms": {str(k): round(v, 3) for k, v in norms.items()},
            "check": check, "logp": logp, "format": fmt}


started, checks = time.time(), []
for exp in experiments:
    done = 0
    for grid in args.grids:
        for (cell, version), runs in grid_runs(grid, versions, args.cells).items():
            loaded = {}
            for i, run in enumerate(runs):
                if args.limit is not None and done >= args.limit:
                    break
                meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
                if meta["engine"].get("model_id") != entry.model or not (run / "summary.json").exists():
                    continue
                notes = any((meta.get("notes") or {}).values())
                if (exp == "repel" and notes) or (exp in ("state", "plan") and not notes):
                    continue
                out = args.out / exp / grid.name / cell / version / f"{run.name}.jsonl"
                if out.exists():
                    continue
                for j in (i, *[(i + k) % len(runs) for k in range(1, 4)]):
                    if runs[j] not in loaded:
                        loaded[runs[j]] = {**load_run(runs[j]), "states": {}}
                here = loaded[run]
                swap_from = [loaded[runs[(i + k) % len(runs)]] for k in range(1, 4) if len(runs) > 1]
                lines = [x for (agent, t) in sorted(here["calls"], key=lambda k: (k[1], k[0])) if t >= 1
                         for x in [turn(exp, here, agent, t, swap_from)] if x is not None]
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(".tmp")
                tmp.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
                tmp.rename(out)
                done += 1
                for old in [r for r in loaded if r not in runs[i:i + 4]]:
                    del loaded[old]
                if done % 10 == 0:
                    print(f"{exp}: {done} runs, {time.time() - started:.0f} s", flush=True)
    print(f"{args.model} {exp}: {done} runs scored, {time.time() - started:.0f} s", flush=True)
print(f"{args.model}: cached vs full forward, largest |difference| {max(checks, default=0):.4f} nats over "
      f"{len(checks)} runs")
