"""
Logic-puzzle metrics computed from a run's log: success three ways (any agent, every agent, the team's vote), how
right and how alike the agents' answers are in the first round (before anyone heard anyone) and the last, and how
answers change between rounds (copied from a teammate or not, wrong to right or right to wrong)
"""

import json
from collections import Counter

from framework.metrics.generic import mean_or_none


def key(answer: list[list] | None) -> str | None:
    return None if answer is None else json.dumps(answer)


def vote(answers: list[list | None], truth: list[list]) -> float:
    """Whether the most common answer is the solution; a tie counts as the chance of drawing the solution among the
    tied answers"""
    counts = Counter(key(a) for a in answers if a is not None)
    if not counts:
        return 0.0
    top = max(counts.values())
    tied = [k for k, n in counts.items() if n == top]
    return float(key(truth) in tied) / len(tied)


def modal_share(answers: list) -> float | None:
    keys = [key(a) for a in answers if a is not None]
    return Counter(keys).most_common(1)[0][1] / len(keys) if keys else None


def rounds(meta: dict, events: list[dict]) -> dict[str, dict[int, list]]:
    """agent -> round -> its answer (only rounds with a valid answer)"""
    by_agent: dict[str, dict[int, list]] = {a: {} for a in meta["agents"]}
    for e in events:
        if e["kind"] == "env_step":
            by_agent[e["data"]["agent"]][e["t"]] = e["data"]["answer"]
    return by_agent


def evaluate(meta: dict, events: list[dict]) -> dict[str, float | None]:
    truth = meta["task"]["solution"]
    answers = rounds(meta, events)
    last = {a: by_t[max(by_t)] if by_t else None for a, by_t in answers.items()}
    first = [by_t.get(0) for by_t in answers.values()]
    correct = [x == truth for x in last.values()]
    changes, copies, w2r, r2w = [], [], 0, 0
    for agent, by_t in answers.items():
        ts = sorted(by_t)
        for before, now in zip(ts, ts[1:]):
            a, b = by_t[before], by_t[now]
            changed = a != b
            changes.append(float(changed))
            if changed:
                others = [o[before] for other, o in answers.items() if other != agent and before in o]
                copies.append(float(b in others))
                w2r += a != truth and b == truth
                r2w += a == truth and b != truth
    cells = [sum(x == y for (_, xs), (_, ys) in zip(a, truth) for x, y in zip(xs, ys))
             / sum(len(ys) for _, ys in truth) for a in last.values() if a is not None]
    return {
        "solved_any": float(any(correct)),
        "solved_all": float(all(correct)),
        "solved_vote": vote(list(last.values()), truth),
        "solved_mean": mean_or_none([float(c) for c in correct]),
        "cells_correct_mean": mean_or_none(cells),
        "first_solved_mean": mean_or_none([float(x == truth) for x in first if x is not None]),
        "first_solved_any": float(any(x == truth for x in first)),
        "first_modal_share": modal_share(first),
        "first_distinct": float(len({key(x) for x in first if x is not None})),
        "last_modal_share": modal_share(list(last.values())),
        "answer_change_rate": mean_or_none(changes),
        "copy_rate": mean_or_none(copies),
        "wrong_to_right": float(w2r),
        "right_to_wrong": float(r2w),
        "clues": float(len(meta["task"]["clues"])),
    }


def series(meta: dict, events: list[dict]) -> list[dict]:
    """One row per round: the share of agents whose answer is right, and of agents on the most common answer"""
    truth = meta["task"]["solution"]
    answers = rounds(meta, events)
    ts = sorted({t for by_t in answers.values() for t in by_t})
    return [{"t": t, "solved_share": mean_or_none([float(by_t[t] == truth) for by_t in answers.values() if t in by_t]),
             "modal_share": modal_share([by_t[t] for by_t in answers.values() if t in by_t])} for t in ts]
