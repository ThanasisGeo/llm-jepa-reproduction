"""Build the Kaggle notebook for one job. Used by kaggle_push.py."""

import json

# Ungated copy of Llama-3.2-1B-Instruct, at a fixed revision (DECISIONS.md, D1)
MODEL = "unsloth/Llama-3.2-1B-Instruct"
REVISION = "5a8abab4a5d6f164389b1079fb721cfab8d7126c"

CELLS = [
    "COMMIT = {commit!r}\nREPO = {repo!r}\nARGS = {args!r}",
    "!git clone -q $REPO /kaggle/tmp/repo && cd /kaggle/tmp/repo && git checkout -q $COMMIT && git log -1 --oneline\n"
    "!pip install -q -r /kaggle/tmp/repo/requirements.txt\n"
    "!nvidia-smi --query-gpu=name,memory.total --format=csv",
    "import os, shlex, shutil, subprocess, sys\n"
    "from huggingface_hub import snapshot_download\n"
    "model = snapshot_download({model!r}, revision={revision!r},\n"
    "                          allow_patterns=['*.json', '*.safetensors', '*.jinja'])\n"
    "# Start from the results already committed, so finished runs are skipped.\n"
    "results = '/kaggle/working/results.jsonl'\n"
    "if os.path.exists('/kaggle/tmp/repo/results/results.jsonl'):\n"
    "    shutil.copy('/kaggle/tmp/repo/results/results.jsonl', results)\n"
    "command = [sys.executable, '-m', 'llmjepa.sweep', '--model', model, '--results', results,\n"
    "           '--outputs', '/kaggle/working/outputs', *shlex.split(ARGS)]\n"
    "code = subprocess.run(command, cwd='/kaggle/tmp/repo').returncode",
    "!cd /kaggle/tmp/repo && python -m llmjepa.report --results /kaggle/working/results.jsonl\n"
    "assert code == 0, f'sweep exited with code {{code}}'",
]


def notebook(commit: str, repo: str, args: str) -> str:
    cells = [
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": cell.format(
                commit=commit, repo=repo, args=args, model=MODEL, revision=REVISION
            ).splitlines(keepends=True),
        }
        for cell in CELLS
    ]
    kernel = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return json.dumps(
        {"cells": cells, "metadata": {"kernelspec": kernel}, "nbformat": 4, "nbformat_minor": 4}, indent=1
    )
