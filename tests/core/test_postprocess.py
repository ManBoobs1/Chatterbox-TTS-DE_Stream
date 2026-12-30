import torch
from chatterbox_vllm.core.postprocess import (
    SPEECH_TOKEN_OFFSET,
    SPEECH_VOCAB_SIZE,
    strip_offset_and_filter,
    format_prompt,
    estimate_max_tokens,
)


def test_estimate_max_tokens_scales_and_floors():
    assert estimate_max_tokens("hi") == 150  # short -> floor
    en = "Hello, this is a test of text to speech synthesis. I hope you have a wonderful day."
    assert estimate_max_tokens(en) == len(en.split()) * 22  # word-scaled
    zh = "你好，这是一个文本转语音的测试。"
    assert estimate_max_tokens(zh) > len(zh.split()) * 22  # CJK chars add budget
    assert estimate_max_tokens("a b c") == 150  # floor
    # scale knob tightens/loosens
    assert estimate_max_tokens(en, scale=0.5) == round(len(en.split()) * 22 * 0.5)


def test_strip_offset_and_filter_removes_offset_and_out_of_vocab():
    ids = [SPEECH_TOKEN_OFFSET + 5, SPEECH_TOKEN_OFFSET + 10,
           SPEECH_TOKEN_OFFSET + SPEECH_VOCAB_SIZE + 1]
    out = strip_offset_and_filter(ids)
    assert isinstance(out, torch.Tensor)
    assert out.tolist() == [5, 10]


def test_format_prompt_english_wraps_start_stop():
    assert format_prompt("hello", language_id="en", variant="english") == "[START]Hello.[STOP]"


def test_format_prompt_multilingual_prepends_lang_tag():
    p = format_prompt("hello", language_id="ar", variant="multilingual")
    assert p.startswith("<ar>[START]") and p.endswith("[STOP]")
