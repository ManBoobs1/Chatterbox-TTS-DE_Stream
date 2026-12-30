import numpy as np
from chatterbox_vllm.common.definitions.output import TTSOutput


def test_tts_output_to_bytes_wav_and_pcm():
    sr = 24000
    wav = (0.1 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)).astype(np.float32)
    out = TTSOutput(array=wav, sample_rate=sr)

    pcm = out.to_bytes("pcm")
    assert isinstance(pcm, (bytes, bytearray)) and len(pcm) == sr * 2  # int16

    wav_bytes = out.to_bytes("wav")
    assert isinstance(wav_bytes, (bytes, bytearray)) and len(wav_bytes) > 44
    assert wav_bytes[:4] == b"RIFF"


def test_tts_output_combine():
    a = TTSOutput(array=np.zeros(100, np.float32), sample_rate=24000)
    b = TTSOutput(array=np.ones(50, np.float32), sample_rate=24000)
    c = TTSOutput.combine_outputs([a, b])
    assert len(c.array) == 150
