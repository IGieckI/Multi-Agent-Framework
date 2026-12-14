"""
The task section of a logic-puzzle run config
"""

from typing import Literal

from pydantic import Field

from framework.tasks.base import TaskConfig
from framework.tasks.puzzle.generate import CATEGORIES, MAX_PEOPLE


class PuzzleConfig(TaskConfig):
    name: Literal["puzzle"]
    people: int = Field(default=3, ge=2, le=MAX_PEOPLE)
    categories: int = Field(default=2, ge=1, le=len(CATEGORIES))
    # rounds: every agent writes its full solution each round, and its last one counts. Nobody is told whether a
    # solution is right (no verifier, unlike WordCraft)
    max_steps: int = Field(default=3, ge=1)
    # all: every agent holds every clue; split: the clues are dealt among the agents (a single agent holds all)
    clues: Literal["all", "split"] = "all"
    # allow clues that state a person's item outright ("Anna owns the cat"); without, the puzzles are harder
    direct: bool = True
    # with a message slot, ask the agent to tell the others its clues
    share_clues: bool = False
    # clues split, with messages from others: tell the agent that the clues they pass on are true and to combine them
    # with its own (under the messages, so the first round's prompt is unchanged; WordCraft's use_notes)
    use_clues: bool = False
    # prompt version: the templates in prompts/<version>/puzzle
    prompts: Literal["p1"] = "p1"

    def scale_horizon(self, factor: int) -> "PuzzleConfig":
        return self.model_copy(update={"max_steps": self.max_steps * factor})
