"""NL-RX-SYNTH: download, split, and turn into token sequences.

Source: Locascio et al., 2016 (https://arxiv.org/abs/1608.03000), MIT licence.
Codes such as (D2) refer to DECISIONS.md.
"""

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

SOURCE = (
    "https://raw.githubusercontent.com/nicholaslocascio/deep-regex/"
    "096490db7f4b0394fbb46b914cb35a0aa1cba29c/datasets/NL-RX-Synth/"
)
SHA256 = {
    "src.txt": "df4cbf92812314bd98eabfd40ab345d262bce84decfb9b723a40efb541d82bf4",
    "targ.txt": "cf7c6126d2e1cbd4fbc171421dad1e7f2860f93f9153ea0eb24555d6ed5e8b67",
}
SPLIT_SEED = 42  # reproduces the paper's split exactly (D2)
TEST_SIZE = 2000

SYSTEM_PROMPT = "Convert natural language to regular expression."
# Llama's chat template writes the current date into every prompt unless given one.
# A fixed date keeps training and evaluation prompts identical across days. (D15)
DATE = "26 Jul 2024"
END = "<|eot_id|>"


@dataclass(frozen=True)
class Example:
    text: str
    regex: str


def predictor_tokens(k: int) -> list[str]:
    return [f"<|predictor_{i}|>" for i in range(1, k + 1)]


def _fetch(name: str, root: Path) -> list[str]:
    path = root / name
    if not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        urllib.request.urlretrieve(SOURCE + name, tmp)
        tmp.replace(path)
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != SHA256[name]:
        raise RuntimeError(f"{path} does not match the expected checksum; delete it and retry")
    return [line.strip() for line in blob.decode().splitlines() if line.strip()]


def load_split(root: str | Path = "data/nl-rx-synth") -> tuple[list[Example], list[Example]]:
    """Return (train, test): 8000 and 2000 examples, always the same ones in the same order."""
    texts, regexes = _fetch("src.txt", Path(root)), _fetch("targ.txt", Path(root))
    if len(texts) != len(regexes):
        raise RuntimeError("source and target files have different lengths")
    order = np.random.default_rng(SPLIT_SEED).permutation(len(texts))
    examples = [Example(texts[i], regexes[i]) for i in order]
    return examples[TEST_SIZE:], examples[:TEST_SIZE]


def _encode(tokenizer, messages, generation_prompt=False) -> list[int]:
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=generation_prompt, date_string=DATE
    )
    # The template already starts with a BOS token and the tokenizer adds another one.
    # The paper's setup has both, and evaluation matches training, so we keep it. (D15)
    return tokenizer(rendered)["input_ids"]


def encode_full(tokenizer, ex: Example) -> list[int]:
    return _encode(tokenizer, _prompt_messages(ex) + [{"role": "assistant", "content": ex.regex}])


def encode_prompt(tokenizer, ex: Example) -> list[int]:
    return _encode(tokenizer, _prompt_messages(ex), generation_prompt=True)


def encode_text_view(tokenizer, ex: Example, k: int) -> list[int]:
    """The natural-language side alone, followed by k predictor tokens."""
    return _encode(tokenizer, [{"role": "user", "content": ex.text + "".join(predictor_tokens(k))}])


def encode_code_view(tokenizer, ex: Example) -> list[int]:
    """The regular expression alone."""
    return _encode(tokenizer, [{"role": "assistant", "content": ex.regex}])


def _prompt_messages(ex: Example) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": ex.text}]


def make_labels(ids: list[int], prompt_length: int, end_id: int, mode: str) -> list[int]:
    """Targets of the next-token loss; -100 marks tokens that are left out. (D5)"""
    if mode == "all":
        return [-100 if t == end_id else t for t in ids]
    if mode == "all_end":
        return list(ids)
    return [-100] * prompt_length + ids[prompt_length:]


def pad(sequences: list[list[int]], value: int, side: str = "right") -> torch.Tensor:
    width = max(map(len, sequences))
    rows = [
        s + [value] * (width - len(s)) if side == "right" else [value] * (width - len(s)) + s
        for s in sequences
    ]
    return torch.tensor(rows, dtype=torch.long)


class TrainSet:
    """Pre-tokenised training data; `batch` assembles one padded micro-batch. (D16)"""

    def __init__(self, tokenizer, examples: list[Example], labels: str, jepa: bool, k: int):
        end_id = tokenizer.convert_tokens_to_ids(END)
        self.pad_id = end_id  # masked out everywhere, so the choice does not matter
        self.jepa = jepa
        self.full = [encode_full(tokenizer, ex) for ex in examples]
        self.labels = []
        for ex, ids in zip(examples, self.full):
            prompt = encode_prompt(tokenizer, ex)
            if ids[: len(prompt)] != prompt:
                raise RuntimeError("prompt is not a prefix of the full sequence")
            self.labels.append(make_labels(ids, len(prompt), end_id, labels))
        if jepa:
            self.text = [encode_text_view(tokenizer, ex, k) for ex in examples]
            self.code = [encode_code_view(tokenizer, ex) for ex in examples]

    def __len__(self):
        return len(self.full)

    def target_count(self, index) -> int:
        """Number of tokens the next-token loss is computed on (the first has no predecessor)."""
        return sum(sum(t != -100 for t in self.labels[i][1:]) for i in index)

    def batch(self, index) -> dict[str, torch.Tensor]:
        full = [self.full[i] for i in index]
        out = {
            "input_ids": pad(full, self.pad_id),
            "attention_mask": pad([[1] * len(s) for s in full], 0),
            "labels": pad([self.labels[i] for i in index], -100),
        }
        if self.jepa:
            views = [self.text[i] for i in index] + [self.code[i] for i in index]
            out["view_ids"] = pad(views, self.pad_id)
            out["view_mask"] = pad([[1] * len(s) for s in views], 0)
        return out
