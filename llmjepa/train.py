"""Train and evaluate one cell of the table for one seed.

    torchrun --nproc_per_node=2 -m llmjepa.train --method jepa --rank 512 --seed 82

Appends one line to results/results.jsonl and writes predictions to outputs/.
Codes such as (D8) refer to DECISIONS.md.
"""

import argparse
import contextlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .config import RunConfig, add_config_args, config_from_args
from .data import TrainSet, load_split
from .evaluate import predict
from .modeling import DTYPES, Objective, load, merge_adapters

# Loss scaling for fp16 (D11). torch's GradScaler has no CUDA support for bf16 gradients.
INITIAL_SCALE = 2.0**16
BACKOFF = 0.5
MAX_RETRIES = 50


def objective_scale(cfg: RunConfig, batch_examples: int) -> float:
    """Factor applied to the JEPA objective before gradient clipping.

    With `jepa_group` = g the loss is the *sum* of the means over groups of g examples
    instead of the mean over the batch. This matters only through clipping. (D8)
    """
    return batch_examples / cfg.jepa_group if cfg.jepa_group else 1.0


def step_batches(n: int, cfg: RunConfig, world: int):
    """Yield the global example indices for every optimizer step."""
    rng = np.random.default_rng(cfg.seed)
    for _ in range(cfg.epochs):
        order = rng.permutation(n)
        for start in range(0, n, cfg.batch_size):
            index = order[start : start + cfg.batch_size]
            index = index[: len(index) // world * world]
            if len(index):
                yield index


def accumulate(objective, data: TrainSet, index, cfg: RunConfig, rank: int, world: int, device, loss_scale=1.0):
    """Accumulate the gradient of one global batch; return this GPU's share of both loss terms."""
    tokens = data.target_count(index)
    scale = objective_scale(cfg, len(index))
    mine = index[rank::world]
    chunks = [mine[i : i + cfg.micro_batch] for i in range(0, len(mine), cfg.micro_batch)]
    totals = torch.zeros(2, device=device)
    autocast = contextlib.nullcontext()
    if cfg.amp != "none":
        # Caching would keep a second, converted copy of all the weights in memory.
        autocast = torch.autocast(device.type, dtype=DTYPES[cfg.amp], cache_enabled=False)
    for chunk in chunks:
        batch = {k: v.to(device) for k, v in data.batch(chunk).items()}
        with autocast:
            ce, distance = objective(**batch)
        lm, jepa = ce / tokens, distance / len(index)
        loss = scale * (lm + cfg.lam * jepa)
        (loss * loss_scale).backward()
        totals += torch.stack([lm.detach(), jepa.detach()])
    if world > 1:
        # Done here instead of by DistributedDataParallel, which needs a buffer as large as all
        # gradients. Full fine-tuning does not fit on a T4 with it.
        for parameter in objective.parameters():
            if parameter.grad is not None:
                dist.all_reduce(parameter.grad)
    return totals


def train(objective, data: TrainSet, cfg: RunConfig, rank: int, world: int, device, log) -> list[dict]:
    params = [p for p in objective.parameters() if p.requires_grad]
    cuda = device.type == "cuda"
    # (D9)
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0, fused=cuda)
    batches = list(step_batches(len(data), cfg, world))
    total = len(batches)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: max(0.0, (total - s) / total))
    loss_scale = INITIAL_SCALE if cfg.amp == "fp16" else 1.0
    history, start = [], time.time()
    objective.train()
    for step, index in enumerate(batches[: cfg.max_steps or None], 1):
        # fp16 gradients can overflow. We then lower the scale and repeat the step, so that
        # every run makes the same number of updates. (D11)
        for retries in range(MAX_RETRIES + 1):
            losses = accumulate(objective, data, index, cfg, rank, world, device, loss_scale)
            if loss_scale != 1.0:
                torch._foreach_div_([p.grad for p in params if p.grad is not None], loss_scale)
            # The gradients are already summed over the GPUs, so all of them take the same branch.
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            finite = bool(torch.isfinite(norm))
            if finite:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if finite:
                break
            if cfg.amp != "fp16":
                raise RuntimeError(f"gradient is not finite at step {step}")
            loss_scale *= BACKOFF
        else:
            raise RuntimeError(f"gradient still overflows after {MAX_RETRIES} retries at step {step}")
        schedule.step()
        if step == 1 or step % 10 == 0 or step == total or retries:
            if world > 1:
                dist.all_reduce(losses)
            entry = {
                "step": step,
                "lm": round(losses[0].item(), 4),
                "jepa": round(losses[1].item(), 4),
                "grad_norm": round(norm.item(), 3),
                "retries": retries,
            }
            history.append(entry)
            log(f"step {step}/{total} {entry} {time.time() - start:.0f}s")
    return history


def commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main():
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    parser.add_argument("--results", default="results/results.jsonl")
    parser.add_argument("--outputs", default="outputs")
    args = parser.parse_args()
    cfg = config_from_args(args)

    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")

    def log(message):
        if rank == 0:
            print(message, flush=True)

    log(f"run {cfg.run_id()} {cfg}")
    # Rank 0 downloads the data first; the others then find it on disk.
    if rank == 0:
        load_split()
    if world > 1:
        dist.barrier()
    train_examples, test_examples = load_split()
    train_examples = train_examples[: cfg.limit_train or None]
    test_examples = test_examples[: cfg.limit_test or None]

    torch.manual_seed(cfg.seed)  # same new-token embeddings and adapters everywhere
    tokenizer, model = load(cfg)
    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    share = trainable / sum(p.numel() for p in model.parameters())
    log(f"trainable parameters: {trainable:,} ({share:.2%})")
    data = TrainSet(tokenizer, train_examples, cfg.labels, cfg.method == "jepa", cfg.k)

    torch.manual_seed(cfg.seed + 1000 * rank)  # different dropout on each GPU
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    objective = Objective(model)
    if world > 1:
        for parameter in objective.parameters():
            if parameter.requires_grad:
                dist.broadcast(parameter.data, src=0)
    start = time.time()
    history = train(objective, data, cfg, rank, world, device, log)
    train_seconds = time.time() - start
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    log(f"trained in {train_seconds:.0f}s, peak memory {peak_gb:.1f} GB")

    del objective
    model.gradient_checkpointing_disable()
    if cfg.rank:
        model = merge_adapters(model, DTYPES[cfg.merge_dtype])
    if cfg.amp != "none":
        model.to(DTYPES[cfg.amp])
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # The model after the last step is scored; test data never influences training. (D12)
    start = time.time()
    local = predict(model, tokenizer, test_examples[rank::world], cfg.eval_batch, cfg.max_new_tokens)
    gathered = [local]
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, local)
    if rank == 0:
        predictions = [None] * len(test_examples)
        for r, part in enumerate(gathered):
            predictions[r::world] = part
        exact = sum(p == ex.regex for p, ex in zip(predictions, test_examples))
        prefix = sum(p.startswith(ex.regex) for p, ex in zip(predictions, test_examples))
        record = {
            "run_id": cfg.run_id(),
            **cfg.identity(),
            "accuracy": exact / len(test_examples),
            "prefix_accuracy": prefix / len(test_examples),
            "trainable_share": round(share, 4),
            "train_seconds": round(train_seconds),
            "peak_gb": round(peak_gb, 1),
            "eval_seconds": round(time.time() - start),
            "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
            "world": world,
            "torch": torch.__version__,
            "commit": commit(),
            "history": history,
        }
        out = Path(args.outputs)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / f"{cfg.run_id()}.jsonl", "w") as f:
            for ex, p in zip(test_examples, predictions):
                f.write(json.dumps({"text": ex.text, "regex": ex.regex, "prediction": p}) + "\n")
        Path(args.results).parent.mkdir(parents=True, exist_ok=True)
        with open(args.results, "a") as f:
            f.write(json.dumps(record) + "\n")
        log(f"accuracy {record['accuracy']:.4f} prefix {record['prefix_accuracy']:.4f}")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
