import pytest
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

# Ungated copy of the Llama 3.2 tokenizer. Our code never uses its pad token.
TOKENIZER = "unsloth/Llama-3.2-1B-Instruct"


@pytest.fixture(scope="session")
def tokenizer():
    return AutoTokenizer.from_pretrained(TOKENIZER)


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory, tokenizer):
    """A randomly initialised miniature Llama with the real vocabulary."""
    path = tmp_path_factory.mktemp("tiny")
    config = LlamaConfig(
        vocab_size=128256, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
    )  # fmt: skip
    LlamaForCausalLM(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)
