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


def replay_revision(revision):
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
            [sys.executable, "-B", str(script), "--corpus"], cwd=scratch,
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
    with ThreadPoolExecutor(max_workers=2) as pool:
        paired = list(pool.map(replay_revision, ("656e878", "79ab3a8")))
    print(json.dumps(compare(*paired), indent=2))
