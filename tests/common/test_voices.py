import base64
import pytest
from chatterbox_vllm.common.voices import VoiceRegistry, VoiceNotFound


def test_default_voice_resolves_to_none():
    reg = VoiceRegistry(manifest={"default": None, "uae_man": "docs/uae_reference_man1.mp3"})
    assert reg.resolve(voice="default", reference_audio=None) is None


def test_preset_resolves_to_path():
    reg = VoiceRegistry(manifest={"uae_man": "docs/uae_reference_man1.mp3"})
    assert reg.resolve(voice="uae_man", reference_audio=None) == "docs/uae_reference_man1.mp3"


def test_unknown_voice_raises():
    reg = VoiceRegistry(manifest={"default": None})
    with pytest.raises(VoiceNotFound):
        reg.resolve(voice="nope", reference_audio=None)


def test_base64_override_writes_tmp_file(tmp_path):
    reg = VoiceRegistry(manifest={"default": None}, tmp_dir=str(tmp_path))
    payload = base64.b64encode(b"RIFFfakewavdata").decode()
    path = reg.resolve(voice="default", reference_audio=payload)
    assert path is not None
    with open(path, "rb") as f:
        assert f.read() == b"RIFFfakewavdata"
