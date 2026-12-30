"""Silero-VAD post-filter: drop non-speech regions from generated audio.

Chatterbox (like CosyVoice) occasionally hallucinates non-speech (buzz, breaths,
trailing junk). This runs voice-activity detection on the output and keeps only
the speech regions (with small padding), collapsing the rest.

The slicing/concatenation logic is unit-testable on CPU by injecting a detector;
the real Silero model is lazy-loaded on first use (needs torch + the silero-vad
package or torch.hub).
"""
import torch


class SileroVADFilter:
    def __init__(self, threshold: float = 0.5, min_silence_ms: int = 200,
                 speech_pad_ms: int = 100, vad_sr: int = 16000, detector=None):
        self.threshold = threshold
        self.min_silence_ms = min_silence_ms
        self.speech_pad_ms = speech_pad_ms
        self.vad_sr = vad_sr
        self._detector = detector  # callable(audio16k[T], sr) -> [{'start','end'} in samples]

    def _get_detector(self):
        if self._detector is None:
            try:
                from silero_vad import load_silero_vad, get_speech_timestamps
                model = load_silero_vad()
            except Exception:
                model, utils = torch.hub.load(
                    "snakers4/silero-vad", "silero_vad", trust_repo=True)
                get_speech_timestamps = utils[0]

            def _detect(audio, sr):
                return get_speech_timestamps(
                    audio, model, sampling_rate=sr, threshold=self.threshold,
                    min_silence_duration_ms=self.min_silence_ms,
                    speech_pad_ms=self.speech_pad_ms)

            self._detector = _detect
        return self._detector

    def filter(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        """wav: [1, T] or [T] float32 @ sr. Returns [1, T'] keeping speech only."""
        w = wav if wav.dim() == 2 else wav.unsqueeze(0)
        mono = w.mean(0) if w.shape[0] > 1 else w[0]

        if sr != self.vad_sr:
            import torchaudio
            a16 = torchaudio.functional.resample(mono.float().cpu(), sr, self.vad_sr)
        else:
            a16 = mono.float().cpu()

        ts = self._get_detector()(a16, self.vad_sr)
        if not ts:
            return w  # no speech detected -> return original (safer than empty)

        scale = sr / self.vad_sr
        segs = [w[:, int(s["start"] * scale): int(s["end"] * scale)] for s in ts]
        segs = [s for s in segs if s.shape[1] > 0]
        return torch.cat(segs, dim=1) if segs else w
