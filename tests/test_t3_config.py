import pytest

from chatterbox_vllm.models.t3.modules.t3_config import T3Config, hf_config


def test_only_the_stop_token_ends_speech():
    """vLLM stops at eos_token_id, which defaults to 2 (a normal speech token) for Llama."""
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(**hf_config())
    generation = transformers.GenerationConfig.from_model_config(config)
    assert generation.to_diff_dict()["eos_token_id"] == T3Config.stop_speech_token
