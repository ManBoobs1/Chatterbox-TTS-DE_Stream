"""T3 (text -> speech tokens) for Chatterbox Multilingual V3.

vLLM is only imported by `t3.py`. Everything else in this package works, and is
tested, without it.
"""


def register() -> None:
    """vLLM plugin entry point (`vllm.general_plugins`).

    vLLM calls this in every process it starts, including the spawned engine
    process, so the architecture is known there as well.
    """
    from vllm import ModelRegistry

    if "ChatterboxT3" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model("ChatterboxT3", "chatterbox_vllm.models.t3.t3:T3VllmModel")
