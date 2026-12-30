"""Run a sweep on Kaggle (GPU T4 x2) at the current, pushed git commit.

    python scripts/kaggle_push.py smoke --args "--ranks 0 --seeds 82 --max-steps 5 --limit-test 64"
    python scripts/kaggle_push.py seed82 --args "--seeds 82 --max-hours 11"
    python scripts/kaggle_push.py seed82 --build-only build/    # only write the files

Fetch the results afterwards with scripts/kaggle_pull.py.
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from make_notebook import notebook

MODEL = "metaresearch/llama-3.2/transformers/1b-instruct/1"


def run(*command: str) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def username() -> str:
    match = re.search(r"username:\s*(\S+)", run("kaggle", "-W", "config", "view"))
    if not match:
        sys.exit("no Kaggle username configured; run `kaggle auth login`")
    return match.group(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="short job name; becomes part of the notebook's name")
    parser.add_argument("--args", default="", help="arguments for llmjepa.sweep")
    parser.add_argument("--build-only", metavar="DIR")
    options = parser.parse_args()

    commit = run("git", "rev-parse", "HEAD")
    if not options.build_only:
        if run("git", "status", "--porcelain"):
            sys.exit("commit your changes first: Kaggle runs the pushed commit")
        run("git", "fetch", "-q")
        if not run("git", "branch", "-r", "--contains", commit):
            sys.exit("push the current commit first")
    repo = re.sub(r"^git@github\.com:", "https://github.com/", run("git", "remote", "get-url", "origin"))

    slug = f"llm-jepa-{options.name}"
    metadata = {
        "id": f"{username()}/{slug}",
        "title": slug,
        "code_file": "run.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "model_sources": [MODEL],
    }
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(options.build_only or tmp)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "run.ipynb").write_text(notebook(commit, repo, options.args))
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
        if options.build_only:
            print(f"wrote {folder}")
            return
        command = ["kaggle", "-W", "kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4"]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
