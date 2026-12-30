import torch

from chatterbox_vllm.core.vad import SileroVADFilter


def test_vad_keeps_only_speech_segments():
    sr = 24000
    # 3s of audio @ 24k; "speech" in 0.5-1.0s and 2.0-2.5s (in 16k detector space)
    wav = torch.arange(3 * sr, dtype=torch.float32).unsqueeze(0)  # [1, 72000], value = index

    def fake_detector(audio16k, vad_sr):
        # vad_sr=16000; return two speech regions in 16k samples
        return [{"start": int(0.5 * vad_sr), "end": int(1.0 * vad_sr)},
                {"start": int(2.0 * vad_sr), "end": int(2.5 * vad_sr)}]

    vad = SileroVADFilter(detector=fake_detector)
    out = vad.filter(wav, sr)
    # two 0.5s segments @ 24k = 2 * 12000 = 24000 samples
    assert out.shape == (1, 24000)
    # first kept sample should map to ~0.5s in original (value ~12000)
    assert abs(int(out[0, 0].item()) - int(0.5 * sr)) < 50


def test_vad_no_speech_returns_original():
    sr = 24000
    wav = torch.zeros(1, sr)
    vad = SileroVADFilter(detector=lambda a, s: [])
    out = vad.filter(wav, sr)
    assert out.shape == (1, sr)  # unchanged when nothing detected


def test_vad_accepts_1d_input():
    sr = 24000
    wav = torch.zeros(sr)  # 1-D, 1s @ 24k
    # detector returns 0..8000 in 16k space -> 0..12000 in 24k space
    vad = SileroVADFilter(detector=lambda a, s: [{"start": 0, "end": s // 2}])
    out = vad.filter(wav, sr)
    assert out.dim() == 2 and out.shape[1] == 12000
