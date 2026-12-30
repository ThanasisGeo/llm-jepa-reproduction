"""Settings of a single run, and the identity used to resume a sweep.

Codes such as (D5) refer to DECISIONS.md, which gives the source of every value.
"""

import argparse
import dataclasses
import hashlib
import json
from dataclasses import dataclass


@dataclass
class RunConfig:
    # What the table varies
    method: str = "jepa"  # "baseline" or "jepa"
    rank: int = 0  # LoRA rank; 0 means full fine-tuning
    seed: int = 82  # (D17)

    # Fixed by the paper for Table 8 (D3)
    lr: float = 2e-5
    epochs: int = 4
    lam: float = 1.0
    k: int = 1  # number of predictor tokens, JEPA only (D4)

    # Not stated in the paper
    batch_size: int = 128  # global, across all GPUs and accumulation steps (D7)
    # Tokens the next-token loss is computed on (D5):
    #   "all"      prompt and answer, but never the end token
    #   "all_end"  prompt and answer, with the end token
    #   "answer"   answer and its end token only
    labels: str = "all"
    jepa_group: int = 32  # JEPA loss is summed over groups of this many examples; 0 = plain mean (D8)
    lora_alpha_ratio: float = 2.0  # (D10)
    lora_dropout: float = 0.1

    # Numerics (D11)
    amp: str = "fp16"  # "bf16", "fp16" or "none"
    full_dtype: str = "bf16"  # storage type of the weights in full fine-tuning
    merge_dtype: str = "bf16"  # type in which LoRA adapters are added to the weights before scoring

    # Debugging: 0 means everything
    limit_train: int = 0
    limit_test: int = 0
    max_steps: int = 0

    # Do not change the result (beyond rounding), so not part of the run identity
    model: str = "unsloth/Llama-3.2-1B-Instruct"  # ungated copy of Meta's weights (D1)
    micro_batch: int = 8  # examples per GPU per forward pass
    eval_batch: int = 64
    max_new_tokens: int = 128

    NOT_IDENTITY = ("model", "micro_batch", "eval_batch")

    def __post_init__(self):
        for name, allowed in {
            "method": ("baseline", "jepa"),
            "labels": ("all", "all_end", "answer"),
            "amp": ("bf16", "fp16", "none"),
            "full_dtype": ("bf16", "fp32"),
            "merge_dtype": ("bf16", "fp32"),
        }.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if self.method == "baseline":
            # These have no effect on the baseline; normalise so equal runs get equal ids.
            self.lam, self.k, self.jepa_group = 0.0, 0, 0
        if self.rank > 0:
            self.full_dtype = "bf16"
        else:
            self.merge_dtype = "bf16"

    def identity(self) -> dict:
        return {k: v for k, v in dataclasses.asdict(self).items() if k not in self.NOT_IDENTITY}

    def run_id(self) -> str:
        digest = hashlib.sha256(json.dumps(self.identity(), sort_keys=True).encode()).hexdigest()[:8]
        rank = f"r{self.rank}" if self.rank else "full"
        return f"{self.method}-{rank}-s{self.seed}-{digest}"

    def to_args(self) -> list[str]:
        out = []
        for f in dataclasses.fields(self):
            out += [f"--{f.name.replace('_', '-')}", str(getattr(self, f.name))]
        return out


def add_config_args(parser: argparse.ArgumentParser, skip: tuple[str, ...] = ()) -> None:
    for f in dataclasses.fields(RunConfig):
        if f.name not in skip:
            parser.add_argument(f"--{f.name.replace('_', '-')}", type=type(f.default), default=f.default)


def config_from_args(args: argparse.Namespace, **overrides) -> RunConfig:
    names = {f.name for f in dataclasses.fields(RunConfig)}
    values = {k: v for k, v in vars(args).items() if k in names}
    return RunConfig(**{**values, **overrides})
