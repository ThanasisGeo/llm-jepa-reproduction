"""Model loading and the training objective. Codes such as (D6) refer to DECISIONS.md."""

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import RunConfig
from .data import predictor_tokens

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32, "none": torch.float32}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load(cfg: RunConfig):
    """Return (tokenizer, model). With LoRA the model is a PeftModel."""
    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    # Frozen weights can be stored in the autocast type. Trained weights keep `full_dtype`:
    # in bf16 many updates of size ~lr round away, so the storage type affects the outcome. (D11)
    dtype = DTYPES[cfg.amp] if cfg.rank else DTYPES[cfg.full_dtype]
    model = AutoModelForCausalLM.from_pretrained(cfg.model, torch_dtype=dtype)
    model.config.use_cache = False
    if cfg.k:
        tokenizer.add_special_tokens({"additional_special_tokens": predictor_tokens(cfg.k)})
        if len(tokenizer) > model.get_input_embeddings().num_embeddings:
            model.resize_token_embeddings(len(tokenizer))
    if cfg.rank:
        # peft keeps the adapters themselves in float32. (D10, D11)
        model = get_peft_model(
            model,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=cfg.rank,
                lora_alpha=int(cfg.rank * cfg.lora_alpha_ratio),
                lora_dropout=cfg.lora_dropout,
                target_modules=LORA_TARGETS,
            ),
        )
    return tokenizer, model


def merge_adapters(model, dtype: torch.dtype):
    """Add the adapters to the weights in `dtype`; in bf16 small changes are rounded away. (D11)"""
    for name, parameter in model.named_parameters():
        if "lora_" not in name:
            parameter.data = parameter.data.to(dtype)
    return model.merge_and_unload()


class Objective(nn.Module):
    """Computes sums (not means) so the caller can normalise over the whole batch.

    Returns (next-token cross-entropy sum, sum over examples of 1 - cos(text, code)).
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def _causal_lm(self):
        return self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model

    def forward(self, input_ids, attention_mask, labels, view_ids=None, view_mask=None):
        lm = self._causal_lm()
        hidden = lm.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        targets = labels[:, 1:]
        keep = targets != -100
        # Project only the positions that have a target; the vocabulary is large.
        logits = lm.lm_head(hidden[:, :-1][keep])
        ce = F.cross_entropy(logits.float(), targets[keep], reduction="sum")
        if view_ids is None:
            return ce, ce.new_zeros(())

        views = lm.model(input_ids=view_ids, attention_mask=view_mask).last_hidden_state
        # Each view ends with an end-of-turn token. The embedding is taken one before it:
        # the last predictor token of the text, or the last token of the code. (D6)
        position = view_mask.sum(dim=1) - 2
        embedding = views[torch.arange(len(views), device=views.device), position].float()
        text, code = embedding.chunk(2)
        return ce, (1 - F.cosine_similarity(text, code, dim=-1)).sum()
