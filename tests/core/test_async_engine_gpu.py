import numpy as np
import pytest
from tests.conftest import requires_gpu


@requires_gpu
@pytest.mark.gpu
@pytest.mark.asyncio
async def test_async_engine_generates_audio():
    from chatterbox_vllm.core.async_tts import ChatterboxTTSEngine
    from chatterbox_vllm.common.definitions.requests import TTSRequest

    engine = ChatterboxTTSEngine.from_pretrained_multilingual(
        scheduler_concurrency=2, max_batch_size=4, max_model_len=400)
    req = TTSRequest(text="مرحبا بالعالم", language="ar", voice="default")
    req._resolved_reference_path = "docs/uae_reference_man1.mp3"
    out = await engine.generate_speech_async(req)
    assert out.array is not None and len(np.asarray(out.array)) > 0
    await engine.shutdown()
