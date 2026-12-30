"""vLLM-free helpers shared by the sync and async Chatterbox engines.

This module MUST NOT import vllm so it can be unit-tested on CPU.
"""
import torch

from chatterbox_vllm.text_utils import punc_norm

# Mirror of models.t3.SPEECH_TOKEN_OFFSET (kept here to avoid importing the
# t3 package, which pulls vllm). Keep in sync with models/t3/t3.py.
SPEECH_TOKEN_OFFSET = 2500

# Mirror of models.s3tokenizer.SPEECH_VOCAB_SIZE (CosyVoice2 v2 25hz vocab).
SPEECH_VOCAB_SIZE = 6561


def strip_offset_and_filter(token_ids) -> torch.Tensor:
    """Undo the SPEECH_TOKEN_OFFSET and drop out-of-vocab speech tokens.

    Vectorized (no Python per-token loop). Mirrors the post-processing in
    ChatterboxTTS.generate_with_conds. The filter is per-token independent, so it
    may be applied to an incremental slice and the results concatenated.
    """
    speech = torch.as_tensor(list(token_ids), dtype=torch.long) - SPEECH_TOKEN_OFFSET
    speech = speech[(speech >= 0) & (speech < SPEECH_VOCAB_SIZE)]
    return speech


def estimate_max_tokens(text: str, floor: int = 150,
                        word_rate: int = 22, char_rate: int = 13,
                        scale: float = 1.0) -> int:
    """Upper bound on T3 speech tokens for `text` (bounds rambling).

    At 25 tokens/s, ~22 tokens/word ~= 0.9s/word and ~13 tokens/CJK-char ~= 0.5s/char
    — above real speech rates (~0.4-0.5s/word) so normal output is not truncated,
    while pathological over-generation (2-4x the content) is capped. `scale`
    (env CHATTERBOX_TOKEN_CAP_SCALE) globally loosens/tightens the bound.
    """
    cjk = sum(
        1 for c in text
        if "぀" <= c <= "ヿ"      # Hiragana/Katakana
        or "㐀" <= c <= "鿿"      # CJK ideographs
        or "가" <= c <= "힯"      # Hangul syllables
        or "豈" <= c <= "﫿"      # CJK compat ideographs
    )
    words = len(text.split())
    return max(floor, round((words * word_rate + cjk * char_rate) * scale))


def format_prompt(text: str, language_id: str, variant: str) -> str:
    """Build the T3 text prompt: [START]<normalized>[STOP] with optional <lang> tag."""
    prompt = "[START]" + punc_norm(text) + "[STOP]"
    if variant == "multilingual":
        prompt = f"<{language_id.lower()}>{prompt}"
    return prompt
