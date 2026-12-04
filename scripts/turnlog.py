"""Logged turns of finished WordCraft runs, cut into their prompt segments and edited: what counterfactual.py and
steer_score.py score again"""

import json
import re
from collections import defaultdict
from pathlib import Path

from framework.engine.config import ROOT
from framework.tasks.wordcraft.recipes import RecipeBook

PAIR = re.compile(r"'([^']+)' and '([^']+)'")
QUOTED = re.compile(r"'([^']+)'")


def spans(d: dict) -> list[dict]:
    """the logged prompt cut into its segments: source, ref and text"""
    pos, out = 0, []
    for s in d["segments"]:
        out.append({"source": s["source"], "ref": s["ref"], "text": d["prompt"][pos:pos + s["chars"]]})
        pos += s["chars"]
    assert pos == len(d["prompt"]), "segments do not cover the prompt"
    return out


def join(segs: list[dict]) -> str:
    """the prompt from segments; when a results list lost its first entry, the new first one's ', ' becomes ' '"""
    text, first = "", False
    for s in segs:
        t = s["text"]
        if s["source"] == "message" and first and t.startswith(", "):
            t = " " + t[2:]
        first = s["source"] == "template" and t.endswith("combinations:")
        text += t
    return text


def edit(segs: list[dict], kinds: dict, drop=(), drop_kind=None, replace_msgs=None) -> str:
    """drop: refs to remove; drop_kind: remove every segment of that kind ('message' or 'result');
    replace_msgs: segment texts that take the place of the text messages"""
    out, placed = [], False
    for s in segs:
        if s["source"] == "message":
            kind = kinds.get(s["ref"])
            if s["ref"] in drop or kind == drop_kind:
                continue
            if replace_msgs is not None and kind == "message":
                if not placed:
                    out += [{"source": "message", "ref": None, "text": t} for t in replace_msgs]
                    placed = True
                continue
        out.append(s)
    if replace_msgs is not None and not placed:
        raise ValueError("no text message to replace")
    return join(out)


_books = {}


def path_recipes(meta: dict) -> list[tuple]:
    """the path's recipes (a, b, result): logged since hints; for older runs (main) every recipe of the target or an
    intermediate made of the starting items and intermediates, from the recipe book"""
    task = meta["task"]
    if task.get("path"):
        return [tuple(r) for r in task["path"]]
    data = meta["config"]["task"]["data"]
    if data not in _books:
        _books[data] = RecipeBook.load(ROOT / data)
    book, items = _books[data], [*task["initial"], *task.get("intermediate", [])]
    wanted = {task["target"], *task.get("intermediate", [])}
    return [(a, b, r) for i, a in enumerate(items) for b in items[i:] for r in sorted(book.combine(a, b) & wanted)]


def pair(a: str, b: str) -> tuple:
    return tuple(sorted((a, b)))


def load_run(run: Path) -> dict:
    """the first-attempt calls by (agent, t), the published messages and the env steps of a run"""
    calls, msgs, steps = {}, {}, defaultdict(dict)
    for line in (run / "events.jsonl").open(encoding="utf-8"):
        e = json.loads(line)
        d = e["data"]
        if e["kind"] == "llm_call" and d["attempt"] == 0 and e["t"] is not None:
            calls[(d["agent"], e["t"])] = d
        elif e["kind"] == "msg_published":
            msgs[d["message"]["id"]] = d["message"]
        elif e["kind"] == "env_step":
            steps[e["t"]][d["agent"]] = d
    return {"calls": calls, "msgs": msgs, "steps": steps,
            "meta": json.loads((run / "meta.json").read_text(encoding="utf-8"))}


def kind_of(m: dict) -> str:
    return "message" if m["type"] == "message" else "result"


def inventory(segs: list[dict]) -> list[str]:
    """the items of the prompt's inventory line, in its order"""
    return QUOTED.findall(next(s["text"] for s in segs if s["ref"] == "inventory"))


def grid_runs(grid: Path, versions: set, cells: str | None) -> dict:
    """(cell, version) -> run folders sorted by replicate; cells: comma-separated texts, a cell is kept if its name
    contains any of them"""
    out = defaultdict(list)
    wanted = cells.split(",") if cells else []
    for events in sorted(grid.glob("*/*/seed*_rep*/events.jsonl")):
        run = events.parent
        version, cell = run.parent.name, run.parent.parent.name
        if version in versions and (not wanted or any(w in cell for w in wanted)):
            out[(cell, version)].append(run)
    for runs in out.values():
        runs.sort(key=lambda r: int(r.name.split("rep")[1]))
    return dict(sorted(out.items()))
