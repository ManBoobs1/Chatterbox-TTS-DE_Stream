"""Backwards-compatible re-export.

``ChatterboxTTS`` moved to ``chatterbox_vllm.core.tts``. Keep this shim so
existing scripts (benchmarks, examples) that do
``from chatterbox_vllm.tts import ChatterboxTTS`` keep working.
"""
from chatterbox_vllm.core.tts import ChatterboxTTS, Conditionals

__all__ = ["ChatterboxTTS", "Conditionals"]
