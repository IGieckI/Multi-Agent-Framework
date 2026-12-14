"""
Logic puzzles behind the Task interface: each round every agent writes its full solution; the last one counts. No
feedback on correctness. What a teammate shares as its result is its current solution, so the protocols' "result"
channel shows answers (as in a debate) and "message" free text, as in WordCraft
"""

import random
import re
from dataclasses import dataclass, field
from typing import Sequence

from framework.agents.backends.base import Sampling
from framework.agents.prompt import Prompt, View
from framework.comm.message import AgentId, MessageDraft
from framework.tasks.base import Observation
from framework.tasks.puzzle import metrics
from framework.tasks.puzzle.config import PuzzleConfig
from framework.tasks.puzzle.generate import Puzzle, deal, draw, solutions, assignments
from framework.tasks.puzzle.prompt import (ANSWER_LABELS, FIELDS, SOCIAL_BLOCKS, build_prompt, parse_solution,
                                           solution_text, templates_hash)


@dataclass
class Player:
    """One agent's clues and answers"""
    clues: list[str]
    max_steps: int
    # (round, answer) of every round with a valid answer; None for a round without one
    answers: list[list | None] = field(default_factory=list)

    @property
    def steps(self) -> int:
        return len(self.answers)

    @property
    def last(self) -> list | None:
        return next((a for a in reversed(self.answers) if a is not None), None)


class PuzzleTask:
    fields = FIELDS
    social_blocks = SOCIAL_BLOCKS
    answer_labels = ANSWER_LABELS
    message_types = {"result.answer": frozenset({"answer"})}

    def __init__(self, cfg: PuzzleConfig) -> None:
        self.cfg = cfg
        self.puzzle: Puzzle | None = None
        self.truth: list[list] = []
        self.players: dict[AgentId, Player] = {}
        self.dealt: dict[AgentId, list[int]] = {}
        self.mode = "all"

    @classmethod
    def from_config(cls, cfg: PuzzleConfig) -> "PuzzleTask":
        return cls(cfg)

    def reset(self, seed: int, agents: Sequence[AgentId]) -> None:
        rng = random.Random(seed)
        self.puzzle = draw(rng, self.cfg.people, self.cfg.categories, self.cfg.direct)
        self.truth = self.puzzle.answer(self.puzzle.solution)
        # dealt after the puzzle is drawn, so the puzzle does not depend on how its clues are dealt
        shares = deal(len(self.puzzle.clues), len(agents), self.cfg.clues, rng)
        self.mode = "single" if len(agents) == 1 else self.cfg.clues
        self.dealt = dict(zip(agents, shares))
        self.players = {a: Player([self.puzzle.text(self.puzzle.clues[i]) for i in own], self.cfg.max_steps)
                        for a, own in self.dealt.items()}

    def categories(self) -> list[tuple[str, list[str]]]:
        return [(cat.label, list(values)) for cat, values in zip(self.puzzle.categories, self.puzzle.values)]

    def observe(self, agent: AgentId) -> Observation:
        player = self.players[agent]
        return {"people": list(self.puzzle.people), "categories": self.categories(), "clues": list(player.clues),
                "steps_left": player.max_steps - player.steps,
                "own_answers": [(t, solution_text(a)) for t, a in enumerate(player.answers) if a is not None]}

    def build_prompt(self, view: View, error: str | None) -> Prompt:
        return build_prompt(view, self.mode, self.cfg.prompts, error, self.cfg.share_clues, self.cfg.use_clues)

    def truncate(self, observation: Observation) -> str | None:
        """The oldest of the agent's own previous answers"""
        if observation.get("own_answers"):
            t, _ = observation["own_answers"].pop(0)
            return f"own_answer:{t}"
        return None

    def parse(self, agent: AgentId, text: str) -> list[list]:
        return parse_solution(text, list(self.puzzle.people), self.categories())

    def check(self, agent: AgentId, action: list[list]) -> str | None:
        return None

    def step(self, agent: AgentId, action: list[list]) -> dict:
        self.players[agent].answers.append(action)
        return {"answer": action, "text": solution_text(action), "correct": action == self.truth,
                "cells_correct": cells(action, self.truth)}

    def step_record(self, agent: AgentId, result: dict) -> dict:
        return dict(result)

    def no_op(self, agent: AgentId) -> None:
        self.players[agent].answers.append(None)

    def outcome_message(self, agent: AgentId, action: list[list], result: dict) -> MessageDraft:
        return MessageDraft(agent, "result.answer", {"answer": result["text"]}, meta={"auto": True})

    def agent_done(self, agent: AgentId) -> bool:
        return self.players[agent].steps >= self.players[agent].max_steps

    def end_reason(self) -> str | None:
        if not all(self.agent_done(a) for a in self.players):
            return None
        return "all_solved" if all(p.last == self.truth for p in self.players.values()) else "max_steps"

    def summary(self) -> dict:
        lasts = {a: p.last for a, p in self.players.items()}
        correct = [last == self.truth for last in lasts.values()]
        return {
            "task": self.instance(),
            "team": {"any_solved": any(correct), "all_solved": all(correct),
                     "vote_solved": metrics.vote(list(lasts.values()), self.truth)},
            "agents": {a: {"solved": last == self.truth, "steps": self.players[a].steps,
                           "cells_correct": cells(last, self.truth) if last else 0.0}
                       for a, last in lasts.items()},
        }

    def evaluate(self, meta: dict, events: list[dict]) -> dict[str, float | None]:
        return metrics.evaluate(meta, events)

    def series(self, meta: dict, events: list[dict]) -> list[dict]:
        return metrics.series(meta, events)

    def state(self, agent: AgentId) -> dict:
        player = self.players[agent]
        return {"clues": player.clues, "last": solution_text(player.last) if player.last else None,
                "steps_left": player.max_steps - player.steps, "done": self.agent_done(agent)}

    def instance(self) -> dict:
        p = self.puzzle
        return {"people": list(p.people), "categories": self.categories(), "solution": self.truth,
                "solution_text": solution_text(self.truth), "clues": [p.text(c) for c in p.clues],
                "clue_data": [list(c) for c in p.clues]}

    def metadata(self) -> dict:
        everything = assignments(len(self.puzzle.people), len(self.puzzle.categories))
        # how many solutions each agent's own clues leave (1: it can solve alone; with clues split, always more)
        left = {a: len(solutions([self.puzzle.clues[i] for i in own], everything)) for a, own in self.dealt.items()}
        return {"task": self.instance(), "clues_dealt": self.dealt, "solutions_left": left,
                "prompts": self.cfg.prompts, "prompts_hash": templates_hash(self.cfg.prompts)}

    def mock_answer(self, prompt: Prompt, sampling: Sampling, repeats: bool = True) -> str:
        return random_answer(prompt, sampling)


def cells(answer: list[list] | None, truth: list[list]) -> float:
    """The share of (person, category) entries that are right"""
    if answer is None:
        return 0.0
    pairs = [(x, y) for (_, xs), (_, ys) in zip(answer, truth) for x, y in zip(xs, ys)]
    return sum(x == y for x, y in pairs) / len(pairs)


def random_answer(prompt: Prompt, sampling: Sampling) -> str:
    """A random full solution from the prompt's people and categories (the random agent of this task)"""
    rng = random.Random(sampling.seed)
    people, columns = [], []
    for segment in prompt:
        if segment.ref == "people":
            people = re.findall(r"'([^']+)'", segment.text)
        elif segment.ref and segment.ref.startswith("category:"):
            values = re.findall(r"'([^']+)'", segment.text)
            columns.append(rng.sample(values, len(values)))
    rows = "; ".join(f"{p}: {', '.join(col[i] for col in columns)}" for i, p in enumerate(people))
    answer = f"Reasoning: a random pick.\nAnswer: {rows}"
    if any(segment.ref == "message_slot.txt" for segment in prompt):
        answer += "\nMessage: this is a random guess."
    return answer
