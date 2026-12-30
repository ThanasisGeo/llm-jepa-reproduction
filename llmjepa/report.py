"""Print our results next to the paper's Table 8.

    python -m llmjepa.report
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

# Accuracy in %, mean and standard deviation over five seeds
PAPER = {
    (32, "baseline"): (6.09, 0.55),
    (32, "jepa"): (7.45, 1.87),
    (64, "baseline"): (21.09, 1.90),
    (64, "jepa"): (32.46, 1.26),
    (128, "baseline"): (34.21, 2.82),
    (128, "jepa"): (48.45, 3.66),
    (256, "baseline"): (45.57, 4.52),
    (256, "jepa"): (60.80, 2.31),
    (512, "baseline"): (50.18, 5.15),
    (512, "jepa"): (72.41, 2.94),
    (0, "baseline"): (57.29, 5.32),
    (0, "jepa"): (70.42, 2.36),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/results.jsonl")
    args = parser.parse_args()
    file = Path(args.results)
    records = [json.loads(x) for x in file.read_text().splitlines() if x.strip()] if file.exists() else []
    records = [r for r in records if not (r["limit_train"] or r["limit_test"] or r["max_steps"])]

    # Runs with different settings must never be averaged together.
    groups = defaultdict(lambda: defaultdict(dict))
    settings = ("lr", "epochs", "batch_size", "labels", "lora_alpha_ratio", "lora_dropout",
                "amp", "full_dtype", "merge_dtype", "max_new_tokens")  # fmt: skip
    jepa_settings = ("lam", "k", "jepa_group")
    for r in records:
        variant = "" if r["method"] == "baseline" else " ".join(f"{s}={r[s]}" for s in jepa_settings)
        shared = " ".join(f"{s}={r[s]}" for s in settings)
        groups[shared][(r["rank"], r["method"], variant)][r["seed"]] = 100 * r["accuracy"]

    if not groups:
        print("No complete runs yet.\n")
        groups[""] = {}
    for shared, cells in groups.items():
        if shared:
            print(f"### {shared}\n")
        print("| Rank | Method | Ours (%) | Seeds | Paper (%) |\n|---|---|---|---|---|")
        for rank, method in PAPER:
            paper = "{:.2f} ± {:.2f}".format(*PAPER[rank, method])
            found = [(v, s) for (r, m, v), s in cells.items() if (r, m) == (rank, method)] or [("", {})]
            for variant, seeds in found:
                values = list(seeds.values())
                ours = "–"
                if values:
                    ours = f"{statistics.mean(values):.2f}"
                if len(values) > 1:
                    ours += f" ± {statistics.stdev(values):.2f}"
                name = f"{method} ({variant})" if variant else method
                print(f"| {rank or 'Full'} | {name} | {ours} | {len(values)} | {paper} |")
        print()


if __name__ == "__main__":
    main()
