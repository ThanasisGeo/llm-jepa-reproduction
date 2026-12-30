"""Run the cells of Table 8 one after another, skipping those already in the results file.

    python -m llmjepa.sweep --seeds 82                       # one seed, all 12 cells
    python -m llmjepa.sweep --ranks 0 --seeds 82             # pilot: full fine-tuning only
    python -m llmjepa.sweep --max-hours 8.5                  # as much as fits in a session
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from .config import add_config_args, config_from_args

RANKS = [0, 512, 256, 128, 64, 32]
SEEDS = [82, 23, 37, 84, 4]


def finished(path: str) -> set[str]:
    file = Path(path)
    if not file.exists():
        return set()
    return {json.loads(line)["run_id"] for line in file.read_text().splitlines() if line.strip()}


def main():
    parser = argparse.ArgumentParser()
    add_config_args(parser, skip=("method", "rank", "seed"))
    parser.add_argument("--methods", nargs="+", default=["baseline", "jepa"])
    parser.add_argument("--ranks", nargs="+", type=int, default=RANKS, help="0 = full fine-tuning")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--max-hours", type=float, default=0, help="do not start a run expected to end later")
    parser.add_argument("--results", default="results/results.jsonl")
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    start, longest, failures = time.time(), {}, 0
    # Seeds are the outer loop, so an interrupted sweep still has complete tables.
    for seed in args.seeds:
        for rank in args.ranks:
            for method in args.methods:
                cfg = config_from_args(args, method=method, rank=rank, seed=seed)
                if cfg.run_id() in finished(args.results):
                    print(f"skip {cfg.run_id()} (done)", flush=True)
                    continue
                elapsed = time.time() - start
                expected = longest.get(method, max(longest.values(), default=0))
                if args.max_hours and elapsed + expected > args.max_hours * 3600:
                    print(f"skip {cfg.run_id()} (time budget)", flush=True)
                    continue
                command = [
                    sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={args.gpus}",
                    "-m", "llmjepa.train", *cfg.to_args(), "--results", args.results,
                    "--outputs", args.outputs,
                ]  # fmt: skip
                if args.dry_run:
                    print(" ".join(command))
                    continue
                began = time.time()
                code = subprocess.run(command, check=False).returncode
                longest[method] = max(longest.get(method, 0), time.time() - began)
                if code:
                    failures += 1
                    print(f"FAILED {cfg.run_id()} (exit code {code})", flush=True)
                    if failures >= 2:
                        sys.exit("two runs failed; stopping")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
