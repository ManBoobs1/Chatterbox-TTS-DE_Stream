import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def reference():
    """The original implementation, from a checkout of resemble-ai/chatterbox.

    Only `chatterbox.models` is imported, so its many dependencies are not needed.
    """
    path = os.environ.get("CHATTERBOX_REFERENCE")
    if not path:
        pytest.skip("CHATTERBOX_REFERENCE=<checkout of resemble-ai/chatterbox> not set")
    package = types.ModuleType("chatterbox")
    package.__path__ = [str(Path(path) / "src" / "chatterbox")]
    sys.modules["chatterbox"] = package
    return package


needs_vllm = pytest.mark.skipif(importlib.util.find_spec("vllm") is None, reason="vLLM not installed")
