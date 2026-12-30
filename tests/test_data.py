from llmjepa.data import (
    END,
    TrainSet,
    encode_code_view,
    encode_full,
    encode_prompt,
    encode_text_view,
    load_split,
    make_labels,
)  # fmt: skip


def test_split_is_fixed():
    train, test = load_split()
    assert (len(train), len(test)) == (8000, 2000)
    assert train[0].text == "lines with words with a vowel and a lower-case letter, zero or more times"
    assert test[0].regex == "~((dog.*[0-9].*){3,})"


def test_label_modes(tokenizer):
    ex = load_split()[1][0]
    end = tokenizer.convert_tokens_to_ids(END)
    ids, prompt = encode_full(tokenizer, ex), encode_prompt(tokenizer, ex)

    everything = make_labels(ids, len(prompt), end, "all")
    assert everything.count(-100) == ids.count(end) == 3
    assert make_labels(ids, len(prompt), end, "all_end") == ids
    answer = [t for t in make_labels(ids, len(prompt), end, "answer") if t != -100]
    assert tokenizer.decode(answer) == ex.regex + END


def test_views_end_with_the_embedding_token_then_end_of_turn(tokenizer):
    ex = load_split()[1][0]
    tokenizer = type(tokenizer).from_pretrained(tokenizer.name_or_path)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|predictor_1|>"]})
    text = tokenizer.convert_ids_to_tokens(encode_text_view(tokenizer, ex, k=1))
    assert text[-2:] == ["<|predictor_1|>", END]
    code = encode_code_view(tokenizer, ex)
    assert tokenizer.decode(code).endswith(ex.regex + END)


def test_target_count_matches_batch(tokenizer):
    data = TrainSet(tokenizer, load_split()[0][:6], "all", jepa=False, k=0)
    batch = data.batch(range(6))
    assert data.target_count(range(6)) == (batch["labels"][:, 1:] != -100).sum().item()
