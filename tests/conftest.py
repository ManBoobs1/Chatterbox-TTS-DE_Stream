import os
import pytest

requires_gpu = pytest.mark.skipif(
    os.environ.get("CHATTERBOX_GPU_TEST") != "1",
    reason="Set CHATTERBOX_GPU_TEST=1 to run GPU/vLLM integration tests",
)
