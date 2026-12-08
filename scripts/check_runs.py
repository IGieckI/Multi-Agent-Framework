"""Finds runs of a grid whose files do not agree: a summary.json that does not parse, or an events.jsonl with a line
that does not parse (a file written by two jobs at once, 2026-12-07, or cut by a full disk), sequence numbers that are
not 0..n-1, not exactly one run_started and one run_ended, or a run_ended that differs from the summary. With
--apply their summary.json is removed, so the next submission runs them again (a run rewrites its events.jsonl).
Runs without a summary.json are unfinished, not broken: evaluate lists them. CPU only, reads files.

    python scripts/check_runs.py puzzle_pool_share [--apply]
"""

import argparse
import json
from collections import Counter
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("grid", help="the grid's name (its folder under --runs)")
parser.add_argument("--runs", type=Path, default=Path(__file__).resolve().parents[1] / "runs")
parser.add_argument("--apply", action="store_true", help="remove the broken runs' summary.json")
args = parser.parse_args()


def problem(run: Path) -> str | None:
    try:
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    except Exception as e:
        return f"summary.json: {e!r}"[:120]
    try:
        events = [json.loads(line) for line in (run / "events.jsonl").open(encoding="utf-8")]
    except Exception as e:
        return f"events.jsonl: {e!r}"[:120]
    if [e["seq"] for e in events] != list(range(len(events))):
        return "events.jsonl: sequence numbers are not 0..n-1"
    kinds = Counter(e["kind"] for e in events)
    if kinds["run_started"] != 1 or kinds["run_ended"] != 1:
        return f"events.jsonl: {kinds['run_started']} run_started, {kinds['run_ended']} run_ended"
    ended = next(e["data"].get("ended_by") for e in events if e["kind"] == "run_ended")
    if ended != summary.get("ended_by"):
        return f"run_ended {ended!r} but summary {summary.get('ended_by')!r}"
    return None


runs = sorted(p.parent for p in (args.runs / args.grid).glob("*/*/seed*_rep*/summary.json"))
broken = [(run, why) for run in runs if (why := problem(run)) is not None]
print(f"{args.grid}: {len(runs)} runs with a summary, {len(broken)} broken")
for run, why in broken:
    print(f"  {run.relative_to(args.runs)}: {why}")
    if args.apply:
        (run / "summary.json").unlink()
if broken and args.apply:
    print("removed their summary.json: the next submission runs them again")
