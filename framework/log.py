"""
Append-only JSONL event log:
{run_id, seq, t, tick, component, kind, data}
"""

import errno
import json
import sys
import time
from pathlib import Path

# a full disk (or quota): wait for space instead of failing (2026-12-07: the shared scratch filled up twice for a few
# minutes and killed every block writing at that moment). A line cut by it is found by scripts/check_runs.py
FULL = {errno.ENOSPC, errno.EDQUOT}
RETRY_S, MAX_WAIT_S = 60, 3 * 3600


def wait_for_space(path: Path, error: OSError, waited: float) -> float:
    """Sleeps before the next try; raises the error once MAX_WAIT_S has passed"""
    if error.errno not in FULL or waited >= MAX_WAIT_S:
        raise error
    print(f"{time.strftime('%m-%d %H:%M:%S')} {path}: {error.strerror}, retrying in {RETRY_S} s "
          f"({waited:.0f} s waited)", file=sys.stderr, flush=True)
    time.sleep(RETRY_S)
    return waited + RETRY_S


class EventLog:
    def __init__(self, path: Path, run_id: str, append: bool = False) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.file = open(path, "a" if append else "w", encoding="utf-8")
        self.run_id = run_id
        self.seq = 0

    def write(self, component: str, kind: str, *, t: int | None = None, tick: int | None = None, **data) -> None:
        """t is the step and tick the phase clock"""
        event = {"run_id": self.run_id, "seq": self.seq, "t": t, "tick": tick,
                 "component": component, "kind": kind, "data": data}
        try:
            self.file.write(json.dumps(event, ensure_ascii=False) + "\n")
        except OSError as e:
            # what reached the buffer is written by the flush below
            wait_for_space(self.path, e, 0)
        self.flush()
        self.seq += 1

    def flush(self) -> None:
        waited = 0.0
        while True:
            try:
                self.file.flush()
                return
            except OSError as e:
                waited = wait_for_space(self.path, e, waited)

    def close(self) -> None:
        self.flush()
        try:
            self.file.close()
        except OSError as e:
            # NFS can report a lost write only at close: the file may be incomplete (check_runs.py finds it)
            if e.errno not in FULL:
                raise
            print(f"{self.path}: {e.strerror} at close, the file may be incomplete", file=sys.stderr, flush=True)


def read_events(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file]
