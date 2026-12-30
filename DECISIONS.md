# Decisions

Every choice behind our reproduction of Table 8, and where it comes from. The code points here with the
numbers in brackets, for example `(D5)`.

- **Paper** means arXiv 2509.14252v2 (7 October 2025). Pages are PDF pages.
- **Authors' code** means their public repository, read for settings the paper leaves out. We do not use it.
  Links go to a fixed commit: the latest we looked at (April 2026), or their first release (4 September 2025).
- **Status** is *settled* (clear source, or no real alternative), *decided* (we chose it together) or
  *open* (the value shown is a proposal).

| | Decision | Value | Source | Status |
|---|---|---|---|---|
| [D1](#d1-model-and-weights) | Model | Llama-3.2-1B-Instruct, ungated copy | paper + ours | settled |
| [D2](#d2-dataset-and-split) | Data | NL-RX-SYNTH, 8,000 / 2,000 | paper + code | settled |
| [D3](#d3-learning-rate-epochs-and-λ) | Learning rate, epochs, λ | 2e-5, 4, 1 | paper | settled |
| [D4](#d4-number-of-predictor-tokens-k) | Predictor tokens k | 1 | paper, contradictory | **open** |
| [D5](#d5-which-tokens-the-model-learns-from) | Tokens in the next-token loss | all but the end token | code | **open** |
| [D6](#d6-the-jepa-term) | JEPA term | 1 − cosine | paper + code | settled |
| [D7](#d7-batch-size) | Batch size | 128 | code | settled |
| [D8](#d8-scale-of-the-jepa-loss) | Scale of the JEPA loss | summed over groups of 32 | code | settled |
| [D9](#d9-optimizer) | Optimizer | AdamW, linear decay, clipping at 1 | code | settled |
| [D10](#d10-lora) | LoRA | alpha 2 × rank, dropout 0.1 | code, checked against paper | settled |
| [D11](#d11-number-precision) | Precision | bf16 storage, fp16 arithmetic | code + ours | **open** |
| [D12](#d12-which-model-is-scored) | Model that is scored | the last one | ours | settled |
| [D13](#d13-settings-tuned-on-the-test-set) | Settings tuned on test data | inherited | paper + code | known limitation |
| [D14](#d14-scoring) | Scoring | greedy, exact match | paper + code | settled |
| [D15](#d15-prompt-format) | Prompt format | chat template, fixed date | code + ours | settled |
| [D16](#d16-padding) | Padding | to the longest in the batch | ours | settled |
| [D17](#d17-seeds) | Seeds | 82 first, then 23, 37, 84, 4 | paper | decided |
| [D18](#d18-hardware-and-versions) | Hardware, versions | Kaggle T4 x2, pinned libraries | code + ours | settled |

## D1 Model and weights

**Llama-3.2-1B-Instruct, downloaded from `unsloth/Llama-3.2-1B-Instruct` at a fixed revision.**

- The model: paper p. 6, "LLM-JEPA Improves Finetuning"; Table 12 (p. 19) shows the same 57.29% baseline as Table 8.
- The copy: Meta's page and Kaggle's need approval, and Kaggle had paused requests on 30 December 2026.
  The copy's weights file has exactly the size of Meta's, and two other public copies have the same checksum
  (`1ff795ff…`). Meta's own checksum is hidden until access is granted, so we could not compare it directly.
- The copy names a different padding token. This has no effect on us, because we mask by position and by the
  end token, not by the tokenizer's padding token. In the authors' code it would matter; see D5.
- The Llama 3.2 licence still applies to the copy.

## D2 Dataset and split

**The original NL-RX-Synth release (Locascio et al., 2016), shuffled with seed 42, first 2,000 as test set.**

- The dataset: caption of Table 8, p. 15. The paper gives neither the sizes nor the split.
- The split: the authors' script splits off 20% with seed 42
  ([evaluate.py#L386-L402](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/evaluate.py#L386-L402)). Doing the same to the original release gives their
  published train and test files, row for row. We checked all 10,000 rows.
- 39 of the 2,000 test pairs also occur in the training set. We keep them so that our numbers are comparable;
  they can move a score by about 2 points at most.

## D3 Learning rate, epochs and λ

**Learning rate 2e-5, 4 epochs, λ = 1.**

- Learning rate and λ: caption of Table 8, p. 15.
- Epochs: p. 6, second paragraph ("after 4 epochs"), and the authors' README
  ([README.md#L33](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/README.md#L33), "for all experiments").

## D4 Number of predictor tokens (k)

**k = 1 in all JEPA cells. Open: also run full fine-tuning with k = 0?**

k extra tokens are added after the sentence, and the embedding of the last one is compared with the regex
(p. 4, "The predictor"). The paper contradicts itself on the value used for full fine-tuning:

| Where | k | Result |
|---|---|---|
| Table 8, p. 15 | 1 (caption) | 70.42 ± 2.36 |
| Table 10, p. 17 | 0 (caption) | 70.42 ± 2.36 |
| Table 12, p. 19 | 1 | 71.46 ± 1.34 |

An identical mean and deviation suggest that Table 8's full fine-tuning cell comes from a k = 0 run. The LoRA
cells appear nowhere else, so we take the caption at its word. The two values are only 1 point apart, less than
the spread between seeds, so our runs will probably not settle it either.

## D5 Which tokens the model learns from

**`--labels all`: every token of the prompt and the answer, except the end-of-turn token.
Open: also run `--labels answer`?**

- The paper does not say. Eq. 1 (p. 3) is written for the whole sequence.
- The authors' code first computes labels for the answer only, but then uses a batching helper
  ([finetune.py#L931](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/finetune.py#L931)) that replaces them with a copy of the input. The helper leaves
  out padding, and the padding token was set to the end-of-turn token
  ([finetune.py#L451](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/finetune.py#L451)), so that one is left out as well.
- An option that keeps the answer-only labels was added in April 2026
  ([finetune.py#L928](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/finetune.py#L928)), after the paper. It is off by default, so we assume that Table 8 was
  made without it.
- Consequences: only about 20% of the tokens trained on belong to the regex, and nothing in training teaches the
  model to stop after it. `--labels answer` trains on the regex and the end token only.

## D6 The JEPA term

**1 − cosine similarity between two embeddings, taken from the last layer.**

- Cosine: p. 3, "The metric". The form "1 − mean cosine" is from [finetune.py#L735](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/finetune.py#L735).
- Position: p. 3 says the last token. The chat format ends every message with an end-of-turn token, and the
  authors take the token before it ([run.sh#L60](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/run.sh#L60), [finetune.py#L558](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/finetune.py#L558)).
  That is the predictor token for the sentence and the last token of the regex. We do the same.
- Views: sentence and regex are encoded without seeing each other (p. 3, "The encoder"). The paper packs both into
  one sequence with a special attention mask; we encode them as separate sequences, which is equivalent.
- We compute the cosine in fp32. The authors compute it in bf16.
- We add only the k predictor tokens in use to the vocabulary; the authors always add 10 and one more
  ([finetune.py#L439](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/finetune.py#L439)). With LoRA, embeddings are frozen, so the predictor token keeps its
  random starting value in both versions.

## D7 Batch size

**128 examples per update, which gives 252 updates.**

- The paper does not mention the batch size.
- The authors' script uses 8 GPUs ([run.sh#L12](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/run.sh#L12)) with 4 examples each and 4 accumulation steps
  ([finetune.py#L788-L789](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/finetune.py#L788-L789)): 8 × 4 × 4 = 128. The script has no Table 8 example,
  so this assumes that they used the defaults.
- It matters a lot. The same command on 2 GPUs would give 32 examples and four times as many updates. We set the
  global size, and the code divides it over the GPUs. A test checks that the division does not change the gradient.
- The order of the examples differs from the authors', even with the same seed.

## D8 Scale of the JEPA loss

**The JEPA loss is summed over groups of 32 examples (`--jepa-group 32`), not averaged over all 128.**

- Not in the paper. It is a side effect in the authors' code: with the Trainer version they pin, a custom loss has to
  divide by the number of accumulation steps itself, and theirs does not
  ([finetune.py#L678](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/finetune.py#L678); `transformers` 4.55.2, `trainer.py`, line 3836). So 4 groups of
  8 × 4 = 32 are added up, and the total loss, not only the JEPA term, is 4 times larger than the average.
- AdamW is largely insensitive to a constant factor, and gradients are clipped to length 1 (D9), so we expect a small
  effect. We copy it to be safe. `--jepa-group 0` gives the plain average.
- The next-token loss is averaged over all tokens of the batch. The authors average within each small batch first
  in the JEPA runs. Lengths are similar, so the difference is small.

## D9 Optimizer

**AdamW without weight decay, learning rate falling linearly to 0, no warm-up, gradients clipped to length 1.**

The paper does not mention any of this. The authors set nothing, so these are the defaults of `transformers` 4.55.2.

## D10 LoRA

**alpha = 2 × rank, dropout 0.1, on all attention and MLP layers.**

- The paper gives only the ranks. The rest is from [finetune.py#L506-L509](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/finetune.py#L506-L509).
- Check: this gives 22.59% trainable parameters at rank 512, the figure in the caption of Table 8.

## D11 Number precision

**Full fine-tuning: weights stored in bf16. LoRA: adapters in fp32, frozen weights in the arithmetic type.
Open: arithmetic in fp16 or bf16 (`--amp`), to be decided after timing both.**

- The paper does not mention precision. The authors use bf16 for storage and arithmetic
  ([finetune.py#L486](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/finetune.py#L486), [#L982](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/finetune.py#L982)).
- *Storage changes the result.* bf16 has few digits, so a small update to a large weight is rounded away. We measured
  this on the real weights with an update as large as the starting learning rate (2e-5): 65% of the weights do not
  move when stored in bf16, against 0.7% in fp16. That is part of the authors' setup, so we keep bf16 storage for full
  fine-tuning. LoRA trains its adapters in fp32 and is not affected.
- *Arithmetic should hardly matter.* fp16 goes up to 65,504. The largest weight is 2.9, and the largest activation we saw
  on four examples was 410. fp16 also has more digits than bf16. The remaining risk is in the gradients, which can
  overflow or vanish. They are therefore scaled, and a step that overflows is repeated with a lower scale. Repeats are
  recorded in the results.
- T4 GPUs have no bf16 hardware. A published test on a Kaggle T4 found fp16
  [4.3 times faster](https://earino.github.io/applied-deep-learning/site/blog/05_bf16_on_t4.html), with another model.

## D12 Which model is scored

**The model after the last update.**

- The paper says "after 4 epochs" (p. 6, second paragraph) and nothing about choosing a checkpoint.
- The authors' first release passed the *test file* as evaluation data
  ([run.sh#L13](https://github.com/galilai-group/llm-jepa/blob/71da0377c56b7607a4cc06070f167e915d49bfbe/run.sh#L13)) and reloaded the checkpoint with the best result on it
  ([finetune.py#L791-L823](https://github.com/galilai-group/llm-jepa/blob/71da0377c56b7607a4cc06070f167e915d49bfbe/finetune.py#L791-L823)). "Best" means lowest loss, not highest accuracy.
- This was gone on 28 September 2025, between the two versions of the paper. We do not know which version of the code
  produced Table 8.
- We never let the test set influence training, so we score the last model.

## D13 Settings tuned on the test set

**Known limitation that we inherit.**

- The paper chose the learning rate, and then k and λ from 20 combinations, by highest accuracy (p. 6, second
  paragraph). It does not say on which data, and it never mentions a validation set.
- The authors' repository has only a train and a test file for this dataset, and the search loops in their script score
  every combination on the test file ([run.sh#L69-L82](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/run.sh#L69-L82), [#L39](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/run.sh#L39)). The loops shown are
  for two other datasets. We conclude that the settings were very probably chosen on test data.
- Trying 20 combinations for JEPA against 4 for the baseline favours JEPA somewhat. It is unlikely to explain Table 8,
  where the gaps are 11 to 22 points from rank 64 up and the LoRA rows share one setting.
- We take the settings as given and tune nothing. A clean check would hold out part of the training set.

## D14 Scoring

**Greedy generation, at most 128 new tokens, exact match with the reference.**

- Exact match: p. 6, second paragraph.
- Greedy and 128 tokens: [evaluate.py#L329](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/evaluate.py#L329), [#L716](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/evaluate.py#L716).
- We generate in batches, the authors one at a time. On the real model both gave the same text for three examples.
- We also record how often the output merely *starts* with the reference. A large gap between the two scores means the
  model gets the regex right but does not stop (D5).

## D15 Prompt format

**Llama's chat template with the system prompt "Convert natural language to regular expression."**

- Not in the paper. The system prompt is in the authors' data files.
- The start token appears twice, once from the template and once from the tokenizer
  ([finetune.py#L106](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/finetune.py#L106)). We keep this, in training and in evaluation.
- The template inserts today's date. We fix it to 26 Jul 2024, the template's own fallback, so that prompts do not
  change from day to day.

## D16 Padding

**To the longest sequence in the batch.** The authors pad to 512 ([finetune.py#L787](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/finetune.py#L787)), but no
training example is longer than 94 tokens. Padding is masked, so this changes the speed and not the loss.

## D17 Seeds

**Seed 82 for all 12 cells first; then 23, 37, 84 and 4 as the quota allows.** The five seeds are on p. 5, second
paragraph of section 4. One seed shows the trend but no spread, so single-seed tables must be labelled as such.

## D18 Hardware and versions

**Two T4 GPUs on Kaggle, `transformers` 4.55.2 and `peft` 0.17.0** (from [setup.sh#L8](https://github.com/galilai-group/llm-jepa/blob/ea0017c654ad917066ff32afc88276bea8ca5f7e/setup.sh#L8)).
We use Kaggle's own PyTorch, and each result records its version. We do not use the TPU: it would need a port,
and PyTorch/XLA is [deprecated](https://github.com/pytorch/xla).
