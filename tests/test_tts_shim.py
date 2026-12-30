import ast
from pathlib import Path


def test_tts_shim_reexports_chatterboxtts():
    # Parse without importing (importing pulls vllm, unavailable on CPU CI).
    shim = Path("src/chatterbox_vllm/tts.py").read_text()
    tree = ast.parse(shim)
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.extend(alias.name for alias in node.names)
    assert "ChatterboxTTS" in imported
    assert any(
        isinstance(n, ast.ImportFrom) and n.module == "chatterbox_vllm.core.tts"
        for n in ast.walk(tree)
    )
