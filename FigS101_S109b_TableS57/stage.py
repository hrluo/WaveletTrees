"""Prepare the source files and configuration for one splitting-rule fit."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def relative(p):
    p=Path(p)
    if p.is_absolute() or ".." in p.parts: raise ValueError(p)
    return p


def fit_files(block):
    files = {}
    for row in json.loads((ROOT/"tools/split_sources.json").read_text()):
        if row["block"] != block:
            continue
        src = ROOT / relative(row["source"])
        dest = relative(row["destination"])
        if dest in files or dest.parts[0] not in {"src", "provenance", "plan.json", "config.json"}:
            raise ValueError(f"Invalid fit destination: {dest}")
        data = src.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected source content: {src}")
        files[dest] = data
    if not files:
        raise ValueError(f"No fit files for {block}")
    return files


def stage_fit(block, dest):
    files = fit_files(block)
    dest.mkdir()
    for name, data in files.items():
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    manifest = {str(rel): hashlib.sha256(b).hexdigest() for rel,b in files.items()}
    (dest / "provenance/execution_manifest.json").write_text(json.dumps(manifest,sort_keys=True))
    (dest / "results").mkdir()
    return dest
