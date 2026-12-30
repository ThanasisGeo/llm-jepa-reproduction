"""Build the Kaggle notebook for one job. Used by kaggle_push.py."""

import json

CELLS = [
    "COMMIT = {commit!r}\nREPO = {repo!r}\nARGS = {args!r}",
    "!git clone -q $REPO /kaggle/tmp/repo && cd /kaggle/tmp/repo && git checkout -q $COMMIT && git log -1 --oneline\n"
    "!pip install -q -r /kaggle/tmp/repo/requirements.txt\n"
    "!nvidia-smi --query-gpu=name,memory.total --format=csv",
    "import glob, os, shlex, shutil, subprocess, sys\n"
    "configs = [c for c in glob.glob('/kaggle/input/**/config.json', recursive=True) if '1b-instruct' in c.lower()]\n"
    "assert len(configs) == 1, f'expected one Llama 1B Instruct model, found {{configs}}'\n"
    "model = os.path.dirname(configs[0])\n"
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
            "source": cell.format(commit=commit, repo=repo, args=args).splitlines(keepends=True),
        }
        for cell in CELLS
    ]
    kernel = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return json.dumps(
        {"cells": cells, "metadata": {"kernelspec": kernel}, "nbformat": 4, "nbformat_minor": 4}, indent=1
    )
