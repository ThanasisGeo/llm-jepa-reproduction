"""Download a finished Kaggle job and merge its results into results/results.jsonl.

    python scripts/kaggle_pull.py seed82
"""

import argparse
import json
import subprocess
from pathlib import Path

from kaggle_push import username


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def merge(target: Path, new: list[dict]) -> int:
    known = {r["run_id"] for r in read(target)}
    added = [r for r in new if r["run_id"] not in known]
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a") as f:
        for record in added:
            f.write(json.dumps(record) + "\n")
    return len(added)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name")
    name = parser.parse_args().name
    folder = Path("outputs/kaggle") / name
    folder.mkdir(parents=True, exist_ok=True)
    kernel = f"{username()}/llm-jepa-{name}"
    subprocess.run(["kaggle", "-W", "kernels", "output", kernel, "-p", str(folder)], check=True)
    added = merge(Path("results/results.jsonl"), read(folder / "results.jsonl"))
    print(f"added {added} runs to results/results.jsonl")


if __name__ == "__main__":
    main()
