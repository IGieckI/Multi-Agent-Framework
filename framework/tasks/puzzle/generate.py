"""
Logic-grid puzzles: a few people each hold one item of every category, no item held twice; clues (true statements)
pin down one solution. Drawn at random from a seed, so a puzzle cannot be known from training data, and its clues
are a minimal set: drop any one and the solution is no longer unique. Dealt among agents (clues: split), no agent's
share decides the puzzle alone, so only clues told by others can complete it.
"""

import itertools
import random
from dataclasses import dataclass

NAMES = ("Anna", "Bruno", "Carla", "Dario", "Elsa", "Fabio", "Gina", "Ivo")


@dataclass(frozen=True)
class Category:
    key: str
    # how the category is shown under <Current task>
    label: str
    values: tuple[str, ...]
    # "{}" is the item: what a person with it does, does not, and what a person with it is called
    has: str
    has_not: str
    holder: str


CATEGORIES = (
    Category("house", "House", ("red", "blue", "green", "yellow", "white"),
             "lives in the {} house", "does not live in the {} house", "the person in the {} house"),
    Category("pet", "Pet", ("cat", "dog", "fish", "parrot", "rabbit"),
             "owns the {}", "does not own the {}", "the {} owner"),
    Category("drink", "Drink", ("tea", "coffee", "milk", "juice", "water"),
             "drinks {}", "does not drink {}", "the {} drinker"),
)
# the solver enumerates every assignment: (people!)^categories, 13,824 at 4 people and 3 categories
MAX_PEOPLE = 4

# an assignment: for each category, the index of the value each person holds (people in order)
Assignment = tuple[tuple[int, ...], ...]
# ("is", person, category, value) | ("not", person, category, value)
# ("same", category, value, category2, value2) | ("diff", category, value, category2, value2): indices
Clue = tuple


@dataclass(frozen=True)
class Puzzle:
    people: tuple[str, ...]
    categories: tuple[Category, ...]
    # each category's values in this puzzle, sorted
    values: tuple[tuple[str, ...], ...]
    solution: Assignment
    clues: tuple[Clue, ...]

    def text(self, clue: Clue) -> str:
        """The clue as a sentence"""
        kind = clue[0]
        if kind in ("is", "not"):
            _, p, c, v = clue
            cat = self.categories[c]
            return f"{self.people[p]} {(cat.has if kind == 'is' else cat.has_not).format(self.values[c][v])}."
        _, c, v, c2, v2 = clue
        first, second = self.categories[c], self.categories[c2]
        subject = first.holder.format(self.values[c][v])
        verb = (second.has if kind == "same" else second.has_not).format(self.values[c2][v2])
        return f"{subject[0].upper()}{subject[1:]} {verb}."

    def answer(self, assignment: Assignment) -> list[list]:
        """[[person, [value of each category]], ...] in the people's order"""
        return [[person, [self.values[c][assignment[c][p]] for c in range(len(self.categories))]]
                for p, person in enumerate(self.people)]


def holds(clue: Clue, a: Assignment) -> bool:
    kind = clue[0]
    if kind == "is":
        return a[clue[2]][clue[1]] == clue[3]
    if kind == "not":
        return a[clue[2]][clue[1]] != clue[3]
    _, c, v, c2, v2 = clue
    person = a[c].index(v)
    return (a[c2][person] == v2) == (kind == "same")


def assignments(people: int, categories: int) -> list[Assignment]:
    perms = list(itertools.permutations(range(people)))
    return list(itertools.product(perms, repeat=categories))


def solutions(clues, everything: list[Assignment]) -> list[Assignment]:
    return [a for a in everything if all(holds(c, a) for c in clues)]


def true_clues(solution: Assignment, people: int, direct: bool) -> dict[str, list[Clue]]:
    """Every true clue of the solution, by kind"""
    k = len(solution)
    kinds = {"is": [], "not": [], "same": [], "diff": []}
    for c in range(k):
        for p in range(people):
            for v in range(people):
                kinds["is" if solution[c][p] == v else "not"].append(("is" if solution[c][p] == v else "not", p, c, v))
    for c, c2 in itertools.permutations(range(k), 2):
        for v in range(people):
            for v2 in range(people):
                same = solution[c2][solution[c].index(v)] == v2
                kinds["same" if same else "diff"].append(("same" if same else "diff", c, v, c2, v2))
    if not direct:
        del kinds["is"]
    return {kind: clues for kind, clues in kinds.items() if clues}


def draw(rng: random.Random, people: int, categories: int, direct: bool = True) -> Puzzle:
    """A random puzzle with a minimal clue set. Clues are added one kind at a time (kinds drawn evenly, so negative
    clues do not crowd out the others) while they cut the solutions down, until one is left; then every clue whose
    removal keeps the solution unique is dropped, in random order"""
    if not 2 <= people <= MAX_PEOPLE or not 1 <= categories <= len(CATEGORIES):
        raise ValueError(f"puzzles have 2-{MAX_PEOPLE} people and 1-{len(CATEGORIES)} categories")
    names = tuple(sorted(rng.sample(NAMES, people)))
    cats = CATEGORIES[:categories]
    values = tuple(tuple(sorted(rng.sample(cat.values, people))) for cat in cats)
    solution = tuple(tuple(rng.sample(range(people), people)) for _ in cats)
    everything = assignments(people, categories)
    pool = true_clues(solution, people, direct)
    for clues in pool.values():
        rng.shuffle(clues)
    chosen, left = [], everything
    while len(left) > 1:
        kind = rng.choice([k for k, clues in pool.items() if clues])
        clue = pool[kind].pop()
        cut = [a for a in left if holds(clue, a)]
        if len(cut) < len(left):
            chosen.append(clue)
            left = cut
    for clue in rng.sample(chosen, len(chosen)):
        rest = [c for c in chosen if c != clue]
        if len(solutions(rest, everything)) == 1:
            chosen = rest
    return Puzzle(names, cats, values, solution, tuple(chosen))


def deal(clues: int, agents: int, mode: str, rng: random.Random) -> list[list[int]]:
    """Each agent's clues (indices): all of them, or (split) dealt in turn from a shuffled deck, so they hold disjoint
    shares that together are the whole set (a single agent always gets all)"""
    if mode == "all" or agents == 1:
        return [list(range(clues)) for _ in range(agents)]
    dealt = [[] for _ in range(agents)]
    order = rng.sample(range(agents), agents)
    for k, clue in enumerate(rng.sample(range(clues), clues)):
        dealt[order[k % agents]].append(clue)
    return [sorted(own) for own in dealt]
