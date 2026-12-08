"""Frees space in the HuggingFace cache ($HF_HOME/hub) without touching what the grids load. On giano the cache keeps
every file once in a shared store (hub/blobs/xx/<sha>) and the models' folders only hold links to it, so deleting a
model's folder frees nothing: this follows the links. It reports, per model, the space only that model uses, and the
stored files no model links to (leftovers of old or interrupted downloads); with --delete it removes the models given
with --drop (folder and the stored files only they use) and the unlinked files. CPU only.

    python scripts/clean_hf_cache.py                                   # report
    python scripts/clean_hf_cache.py --drop Qwen/Qwen3-0.6B ... --delete
"""

import argparse
import os
from collections import defaultdict
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--hub", type=Path, default=Path(os.environ.get("HF_HOME", "")) / "hub")
parser.add_argument("--drop", nargs="*", default=[], help="model ids to remove, e.g. Qwen/Qwen3-0.6B")
parser.add_argument("--delete", action="store_true", help="delete (without it: report only)")
args = parser.parse_args()
hub = args.hub.resolve()


def gb(n: int) -> str:
    return f"{n / 1e9:6.2f} GB"


def model_id(folder: Path) -> str:
    return folder.name.removeprefix("models--").replace("--", "/")


# every file a model's folder reaches through its links (snapshots and its own blobs/), resolved to the stored file
uses: dict[str, set[Path]] = {}
for folder in sorted(hub.glob("models--*")):
    reached = set()
    for path in folder.rglob("*"):
        if path.is_symlink() or path.is_file():
            real = path.resolve()
            if real.is_file():
                reached.add(real)
    uses[model_id(folder)] = reached

users = defaultdict(set)
for model, files in uses.items():
    for f in files:
        users[f].add(model)
stored = {p.resolve() for p in (hub / "blobs").rglob("*") if p.is_file() and not p.is_symlink()} \
    if (hub / "blobs").is_dir() else set()
unlinked = sorted(stored - set(users))

if unknown := [m for m in args.drop if m not in uses]:
    raise SystemExit(f"not in the cache: {unknown}; it has {sorted(uses)}")
print(f"{hub}: {len(uses)} models, {gb(sum(f.stat().st_size for f in stored | set(users)))} in all")
for model, files in uses.items():
    own = [f for f in files if users[f] == {model}]
    mark = "  <- drop" if model in args.drop else ""
    print(f"  {gb(sum(f.stat().st_size for f in files))}  {model} (only its own: "
          f"{gb(sum(f.stat().st_size for f in own)).strip()}){mark}")
print(f"  {gb(sum(f.stat().st_size for f in unlinked))}  in {len(unlinked)} stored files no model links to")

drop_files = sorted({f for m in args.drop for f in uses[m] if users[f] <= set(args.drop)})
freed = sum(f.stat().st_size for f in drop_files) + sum(f.stat().st_size for f in unlinked)
print(f"--drop and the unlinked files would free {gb(freed).strip()}")
if not args.delete:
    print("report only: add --delete to remove them")
    raise SystemExit
for f in drop_files + unlinked:
    f.unlink()
for m in args.drop:
    folder = hub / ("models--" + m.replace("/", "--"))
    for path in sorted(folder.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        path.unlink() if (path.is_symlink() or path.is_file()) else path.rmdir()
    folder.rmdir()
print(f"deleted: {len(args.drop)} model folders, {len(drop_files) + len(unlinked)} stored files, {gb(freed).strip()}")
