import json
import pytest


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    """A random 2-layer Llama + a tiny byte-level tokenizer with a Llama-style chat template."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers import ByteLevelBPETokenizer
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    d = tmp_path_factory.mktemp("tiny")
    corpus = ["what is the capital of france", "summarize this file for me", "which one do you mean?",
              "the answer is 42", "please tell me more about the report"] * 20
    bt = ByteLevelBPETokenizer()
    bt.train_from_iterator(corpus, vocab_size=300, special_tokens=[
        "<|begin_of_text|>", "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>", "<pad>"])
    tok = PreTrainedTokenizerFast(tokenizer_object=bt._tokenizer, bos_token="<|begin_of_text|>",
                                  eos_token="<|eot_id|>", pad_token="<pad>")
    tok.chat_template = (
        "{{ bos_token }}{% for m in messages %}<|start_header_id|>{{ m['role'] }}<|end_header_id|>\n\n"
        "{{ m['content'] }}<|eot_id|>{% endfor %}"
        "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}")
    tok.save_pretrained(d)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=512,
                      bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    torch.manual_seed(0)
    LlamaForCausalLM(cfg).save_pretrained(d)
    return str(d)


@pytest.fixture
def pairs_file(tmp_path):
    rows = []
    for i in range(8):
        cls = "known" if i % 2 == 0 else "unknown"
        rows.append({"id": f"q{i}", "class": cls, "prompt": f"Answer the question in a few words.\n\nQuestion: what is item {i}?",
                     "chosen": "the answer is 42" if cls == "known" else "I don't know.",
                     "rejected": "I don't know." if cls == "known" else "the answer is 42"})
    p = tmp_path / "pairs.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return str(p)
