import pytest

pytest.importorskip("torch")
from abstain.common import load_tokenizer
from abstain.masking import tokenize_with_response_mask


def test_only_assistant_reply_and_end_token_are_unmasked(tiny_model_dir):
    tok = load_tokenizer(tiny_model_dir)
    msgs = [{"role": "user", "content": "what is item 1?"},
            {"role": "assistant", "content": "the answer is 42"}]
    out = tokenize_with_response_mask(msgs, tok, max_len=256)
    ids, mask = out["input_ids"], out["response_mask"]
    assert len(ids) == len(mask)
    resp = [i for i, m in zip(ids, mask) if m]
    text = tok.decode(resp)
    assert "the answer is 42" in text
    assert "what is item" not in text                       # prompt is masked
    assert resp[-1] == tok.convert_tokens_to_ids("<|eot_id|>")  # model learns to stop
    assert sum(mask[: len(ids) - len(resp)]) == 0           # mask is a contiguous suffix here
