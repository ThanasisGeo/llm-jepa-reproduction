# The END token problem

Why the fine-tuned Llama often writes a correct regex and then keeps going, where this happens in the authors' code,
and what it means for Table 8. The short version is decision [D5](DECISIONS.md#d5-which-tokens-the-model-learns-from).

**In one sentence:** Llama has no padding token, so the authors' code reuses END as padding, and a library function that
is meant to ignore *padding* then ignores *every END*, including the one that teaches the model to stop.

## 1. Background: what the model learns from

A language model reads tokens (pieces of text) and predicts the next one. For training, every token gets a **label**:

- **a token number:** "this token was the right answer here; learn to predict it";
- **-100:** "ignore this position; learn nothing from it". PyTorch's loss function skips it.

A token can therefore be *in the text*, where the model reads it, without being *learned from*. This is the whole issue:
END is always in the text, but its label is -100.

END is written `<|eot_id|>` in Llama and has number 128009. It closes every message, so there are three in each example:
after the system message, after the sentence, and after the regex. Only the third matters here. When the model is used, it
writes one token after another until it produces END, or until it reaches our limit of 128 tokens.

## 2. A real example

From the training set:

- Sentence: `lines starting with the string 'dog'`
- Regex: `(dog)(.*)`

The regex is split into four tokens, and the full text, with the prompt, has 56. Here is its end, with three padding
tokens added. We ran it through the same library function that the authors use:

| Position | Token | Number | What it is | Label | Learned from? |
|---|---|---|---|---|---|
| 51 | `(d` | 1528 | regex | 1528 | yes |
| 52 | `og` | 540 | regex | 540 | yes |
| 53 | `)(` | 2432 | regex | 2432 | yes |
| 54 | `.*)` | 97594 | regex | 97594 | yes |
| **55** | **END** | **128009** | **the real end** | **-100** | **no: this is the problem** |
| 56 | END | 128009 | padding | -100 | no, correctly |
| 57 | END | 128009 | padding | -100 | no, correctly |
| 58 | END | 128009 | padding | -100 | no, correctly |

Positions 55 and 56 hold the same number. The function looks only at the number, so it cannot tell them apart.

With a padding token of its own, the same function gets it right:

| Position | Token | Number | What it is | Label | Learned from? |
|---|---|---|---|---|---|
| 54 | `.*)` | 97594 | regex | 97594 | yes |
| **55** | **END** | **128009** | **the real end** | **128009** | **yes** |
| 56 | PAD | 128004 | padding | -100 | no, correctly |

In words, this is what the model is taught:

| After reading | With the problem | Without it |
|---|---|---|
| `(d` | next is `og` | next is `og` |
| `(dog` | next is `)(` | next is `)(` |
| `(dog)(` | next is `.*)` | next is `.*)` |
| `(dog)(.*)` | *nothing* | **stop** |

## 3. Where it happens in the code

**Step 1: END becomes the padding token.** [finetune.py#L450-L451](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/finetune.py#L450-L451)

```python
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
```

`eos_token` is END for this model. This is a common shortcut, and harmless as long as nothing later identifies padding
by its number.

**Step 2: a first set of labels is prepared, already without END.**
[finetune.py#L254-L290](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/finetune.py#L254-L290)

`create_masked_labels` sets every label to -100 and then fills in only the tokens of the regex:

```python
assistant_tokens = tokenizer.encode(assistant_content, add_special_tokens=False)
```

`assistant_content` is the text `(dog)(.*)`. END is not part of that text, so it keeps its -100. These labels would train
on the regex only, and would not teach stopping either.

**Step 3: those labels are thrown away.** [finetune.py#L928-L935](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/finetune.py#L928-L935)

```python
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)
```

This helper from the `transformers` library builds the batches. It does not use existing labels; it makes new ones
(version 4.55.2, `data/data_collator.py`, lines 1029-1032):

```python
labels = batch["input_ids"].clone()                            # learn from every token ...
if self.tokenizer.pad_token_id is not None:
    labels[labels == self.tokenizer.pad_token_id] = -100       # ... except padding
batch["labels"] = labels
```

The third line is where the real END is lost: because of step 1, `pad_token_id` is 128009. The first line has a second
effect: the prompt is now learned from as well.

**Step 4: the loss skips -100.** No error or warning appears, and the loss falls normally.

So there are two separate flaws. Fixing only step 3 would bring back the labels of step 2, which lack END too. In April
2026 the repository gained two options, `--use_default_data_collator` for step 3 and `--unmask_assistant_special_tokens`
for step 2. Both are needed, and both are off by default.

## 4. Why does the model ever stop?

Because it could stop before fine-tuning. Meta trained it to end its messages. We gave the *original* model the prompt and
the correct regex of 40 test examples and looked at what it expects next:

- END gets a probability of 74% on average, and is the first choice in 36 of 40 cases.
- For the example above, END is also the first choice after `(dog)(.*)`, with 36%. After each earlier token of the regex it
  is close to 0%.

Fine-tuning with the problem never teaches the model to *not* stop at the end of a regex. It simply gives no guidance
there, while the rest of the model changes around it: 252 updates teach it that one piece of regex is followed by another.
A likely result is that the old habit weakens in some cases and survives in most. We have not measured this during
training.

## 5. What it looks like in our results

Full fine-tuning with seed 82 (`--labels all`, which copies the problem). In these cases the baseline ran on and JEPA
was exactly right:

| Sentence | Reference, and JEPA's output | Baseline's output |
|---|---|---|
| lines with the string 'dog' before a number | `(dog).*([0-9]).*` | `(dog).*([0-9]).*.*` |
| lines with a vowel before a capital letter | `([AEIOUaeiou]).*([A-Z]).*` | `([AEIOUaeiou]).*([A-Z]).*.*` |
| lines with words with starting with a vowel | `\b([AEIOUaeiou])(.*)\b` | `\b([AEIOUaeiou])(.*)\b\];(.*)\b(.*)\b(.*)\b…` |

| Of 2,000 test sentences | Baseline | JEPA |
|---|---|---|
| Exactly right | 1,207 (60.4%) | 1,440 (72.0%) |
| Starts with the right regex, then continues | 477 | 252 |
| Does not start with the right regex | 316 | 308 |

**How to read the middle row.** It is not simply "correct but too long". In the first two examples the extra `.*` changes
nothing, since `.*.*` matches the same text as `.*`. Elsewhere, extra text can change the meaning: `.*dog` and `.*dog.*`
are different. We have not checked yet how the 477 and 252 cases divide.

## 6. Why it hurts JEPA less

It hurts both. Among outputs that start with the right regex, the baseline continues in 28% of cases and JEPA in 15%.

The likely reason is the position that the JEPA loss works on. It takes its summary of the regex at the **last token of the
regex**, here `.*)`. That is exactly where the model has to decide to stop, and where the normal loss gives no guidance.
JEPA does not teach it to stop, but it does shape the model's internal state there, which may keep "the regex is complete"
distinct from "in the middle of a regex". **This is a hypothesis**; neither we nor anyone we know of has tested it.

## 7. What it means for Table 8

An independent rerun of full fine-tuning with 5 seeds
([pull request 11](https://github.com/galilai-group/llm-jepa/pull/11)) compared the variants. We recalculated the scores
from its published outputs:

| `--labels` in our code | Learns from | Baseline | JEPA |
|---|---|---|---|
| `all` | prompt and regex, no END | 54.55 ± 6.46 | 71.64 ± 2.38 |
| `all_end` | prompt and regex, with END | 83.74 ± 0.27 | 83.85 ± 0.51 |
| `answer` | regex, with END | 86.37 ± 0.26 | 86.27 ± 0.50 |
| *Paper* | | *57.29 ± 5.32* | *70.42 ± 2.36* |

Only END differs between the first two rows. Training it adds 29 points to the baseline and 12 to JEPA, and the gap between
the methods disappears. For full fine-tuning this suggests that JEPA's advantage in Table 8 comes from partly repairing a
flaw in the training setup, not from finding better regexes.

Limits: the rerun is one person's work, and the pull request was still open when we read it in December 2026. Our own
evidence is one seed, and we have not trained with END ourselves. Nothing is known yet about the LoRA rows.

## 8. What our code does

Our code sets labels on purpose, in `make_labels` in [llmjepa/data.py](llmjepa/data.py), and marks padding by its
position and not by its number:

```python
if mode == "all":
    return [-100 if t == end_id else t for t in ids]     # copies the problem, to reproduce Table 8
if mode == "all_end":
    return list(ids)                                     # everything, with END
return [-100] * prompt_length + ids[prompt_length:]      # "answer": regex and END
```

The default is `all`, because the aim is to reproduce the paper. Every run records both exact match and "starts with the
right regex", so the effect is visible in each cell.
