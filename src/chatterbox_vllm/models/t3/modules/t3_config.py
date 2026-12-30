class T3Config:
    """Constants of the Chatterbox Multilingual V3 checkpoint (t3_mtl23ls_v3)."""

    start_text_token = 255
    stop_text_token = 0
    text_tokens_dict_size = 2454  # V1/V2: 2352
    max_text_tokens = 2048

    start_speech_token = 6561
    stop_speech_token = 6562
    speech_tokens_dict_size = 8194
    max_speech_tokens = 4096

    speech_cond_prompt_len = 150

    # For T3CondEnc
    encoder_type = "voice_encoder"
    speaker_embed_size = 256
    use_perceiver_resampler = True
    emotion_adv = True
    n_channels = 1024


# Never sampled and never spoken; fills the prompt positions whose embeddings
# are supplied from outside (see prompt.py).
PROMPT_PLACEHOLDER_TOKEN = T3Config.speech_tokens_dict_size - 1


def hf_config(num_hidden_layers: int = 30) -> dict:
    """The config.json vLLM needs for the T3 backbone ("Llama_520M")."""
    return {
        "architectures": ["ChatterboxT3"],
        "model_type": "llama",
        "attention_bias": False,
        "attention_dropout": 0.0,
        # Llama's defaults are 1 and 2. Here these are ordinary sounds, and vLLM
        # would end the sentence as soon as sound 2 is drawn.
        "bos_token_id": T3Config.start_speech_token,
        "eos_token_id": T3Config.stop_speech_token,
        "head_dim": 64,
        "hidden_act": "silu",
        # Twice the real width of 1024: every vLLM token carries the conditional
        # and the unconditional half needed for classifier-free guidance.
        "hidden_size": 2 * T3Config.n_channels,
        "initializer_range": 0.02,
        "intermediate_size": 4096,
        "max_position_embeddings": 131072,
        "mlp_bias": False,
        "num_attention_heads": 16,
        "num_hidden_layers": num_hidden_layers,
        "num_key_value_heads": 16,
        "pretraining_tp": 1,
        "rms_norm_eps": 1e-05,
        "rope_scaling": {
            "factor": 8.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "llama3",
        },
        "rope_theta": 500000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "use_cache": True,
        "vocab_size": T3Config.speech_tokens_dict_size,
    }
