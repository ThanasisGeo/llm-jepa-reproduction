import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from llmjepa.config import RunConfig
from llmjepa.data import TrainSet, load_split
from llmjepa.modeling import Objective, load, merge_adapters
from llmjepa.train import accumulate, objective_scale, step_batches, train


def gradient(cfg, n=8):
    torch.manual_seed(0)
    tokenizer, model = load(cfg)
    data = TrainSet(tokenizer, load_split()[0][:n], cfg.labels, cfg.method == "jepa", cfg.k)
    objective = Objective(model)
    accumulate(objective, data, np.arange(n), cfg, 0, 1, torch.device("cpu"))
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]), model


@pytest.mark.parametrize("method", ["baseline", "jepa"])
@pytest.mark.parametrize("rank", [0, 8])
def test_gradient_does_not_depend_on_micro_batch(tiny_model_dir, method, rank):
    base = dict(method=method, rank=rank, model=tiny_model_dir, amp="none", full_dtype="fp32", lora_dropout=0.0)
    whole, _ = gradient(RunConfig(**base, micro_batch=8))
    split, _ = gradient(RunConfig(**base, micro_batch=3))
    assert whole.norm() > 0
    torch.testing.assert_close(whole, split, rtol=1e-3, atol=1e-6)


def test_full_batch_loss_matches_transformers(tiny_model_dir):
    cfg = RunConfig(method="baseline", model=tiny_model_dir, amp="none", full_dtype="fp32")
    tokenizer, model = load(cfg)
    data = TrainSet(tokenizer, load_split()[0][:4], "all", jepa=False, k=0)
    batch = data.batch(range(4))
    ce, _ = Objective(model)(**batch)
    torch.testing.assert_close(ce / data.target_count(range(4)), model(**batch).loss)


def test_lora_trains_only_adapters(tiny_model_dir):
    _, model = gradient(RunConfig(method="jepa", rank=8, model=tiny_model_dir, amp="none"))
    assert all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)


def test_adapters_are_merged_in_the_chosen_type(tiny_model_dir):
    _, model = load(RunConfig(method="baseline", rank=8, model=tiny_model_dir, amp="fp16"))
    layer = model.get_base_model().model.layers[0].mlp.up_proj
    torch.nn.init.normal_(layer.lora_B["default"].weight, std=1e-2)
    weight, delta = layer.base_layer.weight.detach().clone(), layer.get_delta_weight("default")
    merged = merge_adapters(model, torch.bfloat16).model.layers[0].mlp.up_proj.weight
    assert merged.dtype == torch.bfloat16
    assert torch.equal(merged, (weight.bfloat16().float() + delta).bfloat16())
    assert not torch.equal(merged.float(), weight.bfloat16().float())


def test_schedule_matches_paper():
    steps = list(step_batches(8000, RunConfig(), world=2))
    assert len(steps) == 252  # 4 epochs of 62 full batches and one half batch
    assert [len(s) for s in steps[61:63]] == [128, 64]
    assert [objective_scale(RunConfig(), len(s)) for s in steps[61:63]] == [4.0, 2.0]
    assert objective_scale(RunConfig(method="baseline"), 128) == 1.0


@pytest.mark.parametrize("rank", [0, 8])
def test_fp16_overflow_repeats_the_step(tiny_model_dir, monkeypatch, rank):
    monkeypatch.setattr("llmjepa.train.INITIAL_SCALE", 2.0**40)
    monkeypatch.setattr("llmjepa.train.BACKOFF", 2.0**-12)
    cfg = RunConfig(method="jepa", rank=rank, model=tiny_model_dir, amp="fp16", batch_size=2, epochs=1, lr=1e-2)
    tokenizer, model = load(cfg)
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    data = TrainSet(tokenizer, load_split()[0][:6], "all", True, 1)
    history = train(Objective(model), data, cfg, 0, 1, torch.device("cpu"), lambda _: None)
    assert history[0]["retries"] > 0
    assert history[-1]["step"] == 3
    after = dict(model.named_parameters())
    assert all(torch.isfinite(after[n]).all() for n in before)
    assert any(not torch.equal(after[n], p) for n, p in before.items())


def test_run_id_ignores_hardware_settings():
    a = RunConfig(rank=32, micro_batch=4)
    assert a.run_id() == RunConfig(rank=32, micro_batch=16, model="elsewhere").run_id()
    assert a.run_id() != RunConfig(rank=32, k=0).run_id()
    assert RunConfig(method="baseline", k=1).run_id() == RunConfig(method="baseline", k=0).run_id()


@pytest.mark.parametrize("rank", ["0", "8"])
def test_two_processes_match_one(tiny_model_dir, tmp_path, rank):
    """The summed gradient, and with it every later loss, must not depend on the number of GPUs."""
    results = tmp_path / "results.jsonl"
    for processes in ("1", "2"):
        command = [
            sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={processes}",
            "-m", "llmjepa.train", "--method", "jepa", "--rank", rank, "--model", tiny_model_dir, "--amp", "none",
            "--full-dtype", "fp32", "--lora-dropout", "0", "--lr", "1e-2", "--batch-size", "8", "--epochs", "1",
            "--limit-train", "24", "--limit-test", "2", "--max-new-tokens", "2",
            "--results", str(results), "--outputs", str(tmp_path),
        ]  # fmt: skip
        subprocess.run(command, check=True, timeout=60)
    one, two = (json.loads(line)["history"][-1] for line in results.read_text().splitlines())
    assert one["step"] == two["step"] == 3
    for key in ("lm", "jepa", "grad_norm"):
        assert one[key] == pytest.approx(two[key], rel=1e-3, abs=2e-3)


def test_two_process_sweep_runs_and_resumes(tiny_model_dir, tmp_path):
    results = tmp_path / "results.jsonl"
    command = [
        sys.executable, "-m", "llmjepa.sweep", "--ranks", "8", "--seeds", "82", "--gpus", "2",
        "--model", tiny_model_dir, "--amp", "none", "--limit-train", "64", "--limit-test", "7",
        "--batch-size", "32", "--epochs", "1", "--max-new-tokens", "4", "--results", str(results),
        "--outputs", str(tmp_path),
    ]  # fmt: skip
    subprocess.run(command, check=True)
    records = [json.loads(line) for line in results.read_text().splitlines()]
    assert [r["method"] for r in records] == ["baseline", "jepa"]
    assert all(r["world"] == 2 and r["history"] for r in records)
    again = subprocess.run(command, check=True, capture_output=True, text=True)
    assert again.stdout.count("(done)") == 2
    assert len(results.read_text().splitlines()) == 2
