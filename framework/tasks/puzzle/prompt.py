"""
Logic-puzzle prompts, and reading a solution from an answer
"""

import hashlib
import re
from pathlib import Path

from framework.agents.parse import ParseError
from framework.agents.prompt import Prompt, Segment, View
from framework.comm.message import Message

PROMPTS = Path(__file__).resolve().parents[3] / "prompts"

# Observation fields a role can see (`visible_fields`)
FIELDS = ("people", "categories", "clues", "steps_left", "own_answers")

# State-block lines fed by the bus: (block, label, message types)
SOCIAL_BLOCKS = (
    ("others_answers", "Other players' latest answers", ("result.answer",)),
    ("messages", "Messages from other players", ("message", "task", "verdict")),
    ("reasoning", "Other players' reasoning", ("reasoning",)),
)

# the labelled parts of an answer
ANSWER_LABELS = ("reasoning", "answer", "message")

# with task.use_clues, under the messages of an agent holding split clues (F90: told clues were kept no more often than
# untold ones)
USE_CLUES = ("Clues the other players tell you are true as well: your answer must satisfy their clues together with "
             "yours.\n")
SHARE_CLUES = "The other players do not know your clues: use your message to tell them what your clues say.\n"
# how the clues are introduced: a single agent, every agent holding all, the clues dealt among the agents
CLUES_HEADER = {
    "single": "Your clues (all true):",
    "all": "Your clues (all true; every player was told the same clues):",
    "split": "Your clues (all true; the other players were told other clues, and all the clues together have one "
             "solution):",
}


def templates(version: str) -> Path:
    return PROMPTS / version / "puzzle"


def templates_hash(version: str) -> str:
    digest = hashlib.sha256()
    for path in sorted(templates(version).glob("*.txt")):
        digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()


def quote(items) -> str:
    return ", ".join(f"'{item}'" for item in items)


def solution_text(answer: list[list]) -> str:
    """'Anna: red, cat; Bruno: blue, dog'"""
    return "; ".join(f"{person}: {', '.join(values)}" for person, values in answer)


def social_entry(message: Message) -> str:
    if message.type == "result.answer":
        return f"{message.sender}: {message.payload['answer']}"
    sender = message.sender if message.type in ("message", "reasoning") else f"{message.sender} ({message.type})"
    return f"{sender}: {message.payload['text']}"


def build_prompt(view: View, mode: str, version: str, error: str | None = None, share_clues: bool = False,
                 use_clues: bool = False) -> Prompt:
    """The rules, the persona if any, the message slot if any, the puzzle and the agent's clues, its previous
    answers, what it received, and on a retry the error found in its previous answer"""
    o = view.observation
    rules = templates(version) / "rules.txt"
    segments = [Segment(rules.read_text(encoding="utf-8"), "template", rules.name)]
    if view.persona is not None:
        file, text = view.persona
        segments.append(Segment(text.rstrip("\n") + "\n\n", "role", file))
    if view.message_slot:
        slot = templates(version) / "message_slot.txt"
        segments.append(Segment(slot.read_text(encoding="utf-8"), "template", slot.name))
    segments.append(Segment("<Current task>\n", "template"))
    if "people" in o:
        segments.append(Segment(f"People: {quote(o['people'])}\n", "observation", "people"))
    for label, values in o.get("categories", []):
        segments.append(Segment(f"{label}: {quote(values)}\n", "observation", f"category:{label}"))
    if "clues" in o:
        lines = "".join(f"\n- {clue}" for clue in o["clues"]) or " none"
        segments.append(Segment(f"{CLUES_HEADER[mode]}{lines}\n", "observation", "clues"))
        if share_clues and view.message_slot and o["clues"]:
            segments.append(Segment(SHARE_CLUES, "template"))
    if "steps_left" in o:
        segments.append(Segment(f"Remaining rounds: {o['steps_left']}\n", "observation", "steps_left"))
    if "budget_left" in o:
        left, unit = o["budget_left"]
        label = {"total_tokens": "tokens", "completion_tokens": "answer tokens"}.get(unit, unit)
        segments.append(Segment(f"Remaining budget: {left} {label} (the game ends when it runs out)\n", "observation",
                                "budget_left"))
    if o.get("own_answers"):
        segments.append(Segment("Your previous answers:", "template"))
        for t, text in o["own_answers"]:
            segments.append(Segment(f"\n- round {t + 1}: {text}", "observation", f"own_answer:{t}"))
        segments.append(Segment("\n", "template"))
    for block, label, _ in SOCIAL_BLOCKS:
        if block in view.social:
            shown = view.social[block]
            if block == "others_answers":
                # only each teammate's latest solution: the earlier ones are superseded
                latest = {m.sender: m for m in shown}
                shown = [m for m in shown if latest[m.sender] is m]
            segments.append(Segment(f"{label}:", "template"))
            for m in shown:
                segments.append(Segment("\n- " + social_entry(m), "message", m.id))
            segments.append(Segment("\n", "template"))
            if use_clues and mode == "split" and block == "messages":
                segments.append(Segment(USE_CLUES, "template"))
    if error:
        segments.append(Segment(f"\n{error}\n", "own_output", "retry_error"))
    return tuple(segments)


def answer_body(text: str) -> str:
    """What follows the last 'Answer:' label, up to the next label or the end (it may span several lines)"""
    marks = list(re.finditer(r"^\W*answer\W*:", text, re.IGNORECASE | re.MULTILINE))
    if not marks:
        raise ParseError("Your answer has no line starting with 'Answer:'. Answer in the required format.")
    body = text[marks[-1].end():]
    stop = re.search(r"^\W*(reasoning|message)\W*:", body, re.IGNORECASE | re.MULTILINE)
    return body[:stop.start()] if stop else body


def parse_solution(text: str, people: list[str], categories: list[tuple[str, list[str]]]) -> list[list]:
    """The solution in an answer, as [[person, [value per category]], ...] in the people's order. One part per
    person, split at ';' or line ends, naming the person and one item of each category. A category where exactly one
    person and one item are left over is completed (it is forced)"""
    body = answer_body(text)
    names = {p.lower(): p for p in people}
    owner_of = {v.lower(): (c, v) for c, (_, values) in enumerate(categories) for v in values}
    found: dict[str, list[str | None]] = {}
    for part in re.split(r"[;\n]", body):
        words = re.findall(r"[a-z]+", part.lower())
        named = [names[w] for w in words if w in names]
        if not named:
            continue
        person = named[0]
        if person in found:
            raise ParseError(f"'{person}' appears in two parts of your answer. Give each person one part.")
        held: list[str | None] = [None] * len(categories)
        for w in words:
            if w in owner_of:
                c, value = owner_of[w]
                if held[c] not in (None, value):
                    raise ParseError(f"You gave '{person}' two items of one category ('{held[c]}' and '{value}'). "
                                     "Give each person exactly one item of every category.")
                held[c] = value
        found[person] = held
    for c, (label, values) in enumerate(categories):
        given = [found.get(p, [None] * len(categories))[c] for p in people]
        used = [v for v in given if v is not None]
        if len(set(used)) < len(used):
            twice = next(v for v in used if used.count(v) > 1)
            raise ParseError(f"'{twice}' is given to more than one person: every item goes to exactly one person.")
        if given.count(None) == 1:
            missing = next(p for p, v in zip(people, given) if v is None)
            found.setdefault(missing, [None] * len(categories))[c] = next(v for v in values if v not in used)
    incomplete = [p for p in people if p not in found or None in found[p]]
    if incomplete:
        raise ParseError(f"Your answer must give {quote(incomplete)} one item of every category. Write the full "
                         "solution: Answer: name: item, item; name: item, item; ...")
    return [[p, found[p]] for p in people]
