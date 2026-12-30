# LLM-JEPA: reproducing Table 8

An independent reproduction of Table 8 of *LLM-JEPA: Large Language Models Meet Joint Embedding
Predictive Architectures* (Huang et al., 2025): LoRA against full fine-tuning of Llama-3.2-1B-Instruct
on NL-RX-SYNTH, with the usual next-token loss and with the JEPA loss added.

**Status:** the code is tested on a miniature model, and on CPU with a few examples on the real one. It has
not run on a GPU yet, and no table cell has been produced.

All code here is our own. The paper leaves some settings out; those were looked up in the authors'
published implementation and are listed under [Decisions](#decisions).

## The experiment

Each example is a sentence and the regular expression it describes. The baseline minimises the
next-token loss. JEPA adds a term that pulls together the embeddings of the two sides:

    loss = next-token loss + λ · (1 − cos(embedding of sentence + k predictor tokens, embedding of regex))

There are 12 cells (LoRA rank 32, 64, 128, 256, 512 and full fine-tuning, each with both losses) and
5 seeds, so 60 runs. The score is the share of 2,000 test sentences whose generated regex matches exactly.

## Layout

| Path | Purpose |
|---|---|
| `llmjepa/config.py` | settings of one run, and its id |
| `llmjepa/data.py` | dataset download, split and tokenisation |
| `llmjepa/modeling.py` | model, LoRA and loss |
| `llmjepa/train.py` | trains and evaluates one run |
| `llmjepa/evaluate.py` | generation |
| `llmjepa/sweep.py` | goes through the table, skipping finished runs |
| `llmjepa/report.py` | our table next to the paper's |
| `scripts/` | start a job on Kaggle and fetch its results |
| `results/results.jsonl` | one line per finished run |

## Use

    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -r requirements-dev.txt
    .venv/bin/python -m pytest

If ROS is sourced in your shell, run the tests with `env -u PYTHONPATH` in front.

To run on Kaggle, accept the Llama 3.2 licence on
[its Kaggle page](https://www.kaggle.com/models/metaresearch/llama-3.2) once, then commit, push and:

    python scripts/kaggle_push.py smoke --args "--ranks 0 --seeds 82 --max-steps 5 --limit-test 64"
    python scripts/kaggle_pull.py smoke
    python -m llmjepa.report

A job runs the pushed commit. It reads `results/results.jsonl` from that commit and skips the runs in it,
so commit the results after each pull.

## Data

NL-RX-SYNTH comes from [Locascio et al., 2016](https://github.com/nicholaslocascio/deep-regex) at a fixed
commit, checked by checksum. Shuffling its 10,000 pairs with seed 42 and taking the first 2,000 as the test
set gives the same split as the paper. 39 test pairs also occur in the training set.

## Decisions

| Setting | Value | Why |
|---|---|---|
| λ, k, learning rate | 1, 1, 2e-5 | Table 8's caption |
| Epochs, seeds | 4; 82, 23, 37, 84, 4 | 4 is in the paper; the seeds are the authors' |
| Global batch size | 128 | not in the paper; gives 252 steps |
| LoRA | alpha = 2 × rank, dropout 0.1, attention and MLP | not in the paper; gives its 22.59% at rank 512 |
| `--labels all` | loss on prompt and answer, none on the end token | what the authors' default does |
| `--jepa-group 32` | JEPA loss summed over groups of 32 | side effect of gradient accumulation in the original |
| Model scored | the final one | never select on test data |
| `--full-dtype bf16` | weights stored in bf16 for full fine-tuning | as in the original; small updates round away |
| Date in the prompt | 26 Jul 2024 | Llama's template would insert today's date |

Known differences from the original: another shuffling order; padding to the longest sequence instead of
512; the cosine is computed in float32; the next-token loss is averaged over the whole batch, not per
group; only the `k` predictor tokens in use are added to the vocabulary.
