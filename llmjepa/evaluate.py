"""Greedy generation, scored by exact match in train.py. (DECISIONS.md, D14)"""

import torch

from .data import END, encode_prompt, pad


@torch.no_grad()
def predict(model, tokenizer, examples, batch_size: int, max_new_tokens: int) -> list[str]:
    """Return one generated regex per example, in order."""
    model.eval()
    device = next(model.parameters()).device
    end_id = tokenizer.convert_tokens_to_ids(END)
    prompts = [encode_prompt(tokenizer, ex) for ex in examples]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outputs = [""] * len(prompts)
    for start in range(0, len(order), batch_size):
        index = order[start : start + batch_size]
        ids = pad([prompts[i] for i in index], end_id, side="left")
        mask = pad([[1] * len(prompts[i]) for i in index], 0, side="left")
        generated = model.generate(
            input_ids=ids.to(device),
            attention_mask=mask.to(device),
            do_sample=False,
            temperature=None,
            top_p=None,
            max_new_tokens=max_new_tokens,
            eos_token_id=end_id,
            pad_token_id=end_id,
            use_cache=True,
        )
        texts = tokenizer.batch_decode(generated[:, ids.shape[1] :], skip_special_tokens=True)
        for i, text in zip(index, texts):
            outputs[i] = text.strip()
    return outputs
