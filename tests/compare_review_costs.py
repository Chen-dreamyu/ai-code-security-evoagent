"""Replay the same local fixtures on two git snapshots, with no deployment or model endpoint."""
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTEXT_REVISIONS = ("65694f9", "6f1d83a")


def replay_revision(revision, sample="--corpus"):
    with tempfile.TemporaryDirectory() as scratch:
        archive = subprocess.check_output([
            "git", "archive", "--format=zip", revision, "evoagent", "skills", "tests/agentic_fake.py",
            "evaluation_data/pr_diff_100.jsonl",
        ], cwd=ROOT)
        with zipfile.ZipFile(io.BytesIO(archive)) as files:
            files.extractall(scratch)
        script = Path(scratch, "tests/review_costs.py")
        script.write_bytes(Path(__file__).with_name("review_costs.py").read_bytes())
        return json.loads(subprocess.check_output(
            [sys.executable, "-B", str(script), sample], cwd=scratch,
        ))


def compare(before, after):
    if before.keys() != after.keys():
        raise ValueError("Unpaired fixtures")
    result = {"changed_locations": [k for k in before if before[k]["locations"] != after[k]["locations"]]}
    for name, rows in (("before", before), ("after", after)):
        result[name] = {}
        for split in ("validation", "holdout", "all"):
            group = [r for r in rows.values() if split == "all" or r["split"] == split]
            result[name][split] = {
                "cases": len(group), "exact": sum(not (r["fp"] or r["fn"]) for r in group),
                **{key: sum(r[key] for r in group) for key in ("calls", "tokens", "tp", "fp", "fn")},
            }
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["--linked"]:
        print(json.dumps({r: replay_revision(r, "--linked") for r in CONTEXT_REVISIONS}, indent=2))
        sys.exit(0)
    revisions = CONTEXT_REVISIONS if sys.argv[1:] == ["--phase3"] else ("656e878", "79ab3a8")
    with ThreadPoolExecutor(max_workers=2) as pool:
        paired = list(pool.map(replay_revision, revisions))
    print(json.dumps(compare(*paired), indent=2))
