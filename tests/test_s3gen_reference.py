"""S3Gen must match the original, and the whole pipeline must run, with random weights."""
import json
import wave

import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def s3gens(reference):
    from chatterbox.models.s3gen import S3Gen as Original

    from chatterbox_vllm.models.s3gen import S3Gen
    torch.manual_seed(0)
    original, ours = Original().eval(), S3Gen().eval()
    missing, unexpected = ours.load_state_dict(original.state_dict(), strict=False)
    assert not missing and not unexpected
    return original, ours


@pytest.fixture(scope="module")
def ref_wav():
    t = np.arange(5 * 24000) / 24000
    return (0.3 * np.sin(2 * np.pi * 180 * t) * (1 + np.sin(2 * np.pi * 3 * t)) / 2).astype(np.float32)


def test_voice_and_mel_match_original(s3gens, ref_wav, monkeypatch):
    original, ours = s3gens
    a, b = original.embed_ref(ref_wav, 24000), ours.embed_ref(ref_wav, 24000)
    assert torch.equal(a["prompt_token"], b["prompt_token"])
    assert torch.allclose(a["prompt_feat"], b["prompt_feat"], atol=1e-4)
    assert torch.allclose(a["embedding"], b["embedding"], atol=1e-4)

    # The original draws new noise on every call, ours is fixed: use ours for both.
    noise = ours.flow.decoder.rand_noise
    monkeypatch.setattr(torch, "randn_like", lambda x: noise[:, :, : x.shape[2]].to(x))
    tokens = torch.randint(0, 6561, (1, 20))
    mel_a = original.flow_inference(tokens, ref_dict=dict(a), finalize=True, n_cfm_timesteps=2)
    mel_b = ours.flow_inference(tokens, ref_dict=dict(b), finalize=True, n_timesteps=2)
    assert mel_b.shape[2] == 40
    assert torch.allclose(mel_a, mel_b, atol=1e-3)
    # Padding to the length of a CUDA graph must not change anything (here without CUDA).
    from chatterbox_vllm.models.s3gen.graphs import SolverGraphs
    decoder = ours.flow.decoder
    monkeypatch.setattr(decoder, "graphs", SolverGraphs(decoder, 2, noise, buckets=(192, 384, 512)))
    mel_c = ours.flow_inference(tokens, ref_dict=dict(b), finalize=True, n_timesteps=2)
    assert torch.allclose(mel_b, mel_c, atol=1e-3)
    # Streaming holds back 3 tokens. The original no longer supports this mode.
    assert ours.flow_inference(tokens, ref_dict=dict(b), finalize=False, n_timesteps=1).shape[2] == 34


def test_turbo_decoder_matches_original(reference, s3gens, ref_wav, monkeypatch):
    from chatterbox.models.s3gen import S3Gen as Original

    from chatterbox_vllm.models.s3gen import S3Gen
    from chatterbox_vllm.models.s3gen.graphs import SolverGraphs
    torch.manual_seed(1)
    original, ours = Original(meanflow=True).eval(), S3Gen(meanflow=True).eval()
    mixer = original.flow.decoder.estimator.time_embed_mixer
    torch.nn.init.normal_(mixer.weight, std=0.02)  # its initial value ignores the end of the step
    missing, unexpected = ours.load_state_dict(original.state_dict(), strict=False)
    assert not missing and not unexpected

    ref = s3gens[1].embed_ref(ref_wav, 24000)
    decoder = ours.flow.decoder
    noise, prompt = decoder.rand_noise, ref["prompt_feat"].shape[1]
    monkeypatch.setattr(torch, "randn_like", lambda x: noise[:, :, : x.shape[2]].to(x))
    monkeypatch.setattr(torch, "randn", lambda *size, **_: noise[:, :, prompt: prompt + size[2]].clone())
    tokens = torch.randint(0, 6561, (1, 20))
    mel_a = original.flow_inference(tokens, ref_dict=dict(ref), finalize=True)
    mel_b = ours.flow_inference(tokens, ref_dict=dict(ref), finalize=True, n_timesteps=2)
    assert torch.allclose(mel_a, mel_b, atol=1e-3)
    monkeypatch.setattr(decoder, "graphs", SolverGraphs(decoder, 2, noise, buckets=(192, 384, 512)))
    mel_c = ours.flow_inference(tokens, ref_dict=dict(ref), finalize=True, n_timesteps=2)
    assert torch.allclose(mel_b, mel_c, atol=1e-3)


def test_turbo_checkpoint(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from chatterbox_vllm.config import Settings
    from chatterbox_vllm.core import loader
    from chatterbox_vllm.models.s3gen import S3Gen
    monkeypatch.delenv("CHATTERBOX_TURBO_DECODER", raising=False)  # it is the default
    settings = Settings(model_dir=str(tmp_path), cfm_steps=6)
    assert settings.flow_steps == 2
    with pytest.raises(FileNotFoundError):
        loader.fetch_s3gen(settings, tmp_path)
    save_file(S3Gen(meanflow=True).state_dict(), tmp_path / loader.TURBO_WEIGHTS)
    path = loader.fetch_s3gen(settings, tmp_path)
    assert loader._load_s3gen(path, meanflow=True).flow.decoder.meanflow
    with pytest.raises(RuntimeError):
        loader._load_s3gen(path)  # the normal decoder must not accept these weights silently


async def test_pipeline(s3gens, ref_wav, tmp_path, monkeypatch):
    """Everything except vLLM: checkpoint loading, voice sample, text, streaming."""
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Split

    from chatterbox_vllm.audio import to_pcm16
    from chatterbox_vllm.config import Settings
    from chatterbox_vllm.core.engine import Request, TTSEngine
    from chatterbox_vllm.core.loader import load_components
    from chatterbox_vllm.models.t3.prompt import T3PromptEncoder
    from chatterbox_vllm.models.voice_encoder import VoiceEncoder

    ckpt, voices = tmp_path / "ckpt", tmp_path / "voices"
    ckpt.mkdir(), voices.mkdir()
    save_file({**T3PromptEncoder().state_dict(), "tfmr.layers.2.x": torch.zeros(1)}, ckpt / "t3_mtl23ls_v3.safetensors")
    torch.save(s3gens[0].state_dict(), ckpt / "s3gen.pt")
    torch.save(VoiceEncoder().state_dict(), ckpt / "ve.pt")
    gen = s3gens[1].embed_ref(ref_wav, 24000)
    torch.save({"t3": {"speaker_emb": torch.randn(1, 256), "cond_prompt_speech_tokens": torch.randint(0, 6561, (1, 150))},
                "gen": gen}, ckpt / "conds.pt")
    vocab = {c: i for i, c in enumerate(["[UNK]", "[SPACE]", "[de]", *"abcdefghijklmnopqrstuvwxyzEGCM.,ß\u0308"])}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    from tokenizers import Regex
    tokenizer.pre_tokenizer = Split(Regex(r"\[[A-Za-z]+\]|."), "isolated")
    tokenizer.save(str(ckpt / "grapheme_mtl_merged_expanded_v1.json"))
    with wave.open(str(voices / "ich.wav"), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(24000)
        f.writeframes(to_pcm16(ref_wav))

    class FakeT3:
        max_model_len = 1500

        def __init__(self):
            self.prompts, self.cancelled = [], False

        async def generate(self, ids, embeds, request, max_tokens, stop):
            import asyncio
            self.prompts.append(len(ids))
            try:
                for i in range(30):
                    await asyncio.sleep(0)
                    yield [i * 7], None
                yield [stop], "stop"
            except (asyncio.CancelledError, GeneratorExit):
                self.cancelled = True
                raise

    settings = Settings(model_dir=str(ckpt), voices_dir=voices, turbo_decoder=False, cfm_steps=1, segment_chars=40)
    components = load_components(settings, "cpu")
    assert json.loads((components.t3_model_dir / "config.json").read_text())["num_hidden_layers"] == 3
    monkeypatch.setattr(components.voices, "_speech_spans", lambda wav: [(0, len(wav))])  # a tone is not speech
    engine = TTSEngine(settings, components, FakeT3(), "cpu")

    text = "Es sind 3 °C. Morgen scheint überall die Sonne."
    chunks = [c async for c in engine.stream(Request(text))]
    assert engine.t3.prompts == [34 + 3 + len("Es sind drei Grad Celsius.") + 2,
                                 34 + 3 + len("Morgen scheint überall die Sonne.") + 1 + 2]  # ü = u + diaeresis
    assert sum(map(len, chunks)) == 2 * 29 * 960
    assert all(np.isfinite(c).all() for c in chunks)

    # A listener who leaves stops the generation.
    engine.t3.cancelled = False
    stream = engine.stream(Request(text))
    await anext(stream)
    await stream.aclose()
    for request in (Request("..."), Request("Hallo", language="ja"), Request("Hallo", voice="fehlt")):
        with pytest.raises(ValueError):
            await anext(engine.stream(request))


def test_trim_to_speech():
    from chatterbox_vllm.core.voices import trim_to_speech
    wav = np.ones(24000 * 10, dtype=np.float32)
    wav[24000 * 2: 24000 * 4] = 0  # pause
    spans = [(0, 16000 * 2), (16000 * 4, 16000 * 10)]
    out = trim_to_speech(wav, 24000, 6.0, lambda w: spans)
    assert len(out) == 6 * 24000 and out[0] == 0 and out[-1] == 0
    assert (out == 0).sum() < 0.25 * 24000  # only 100 ms of the pause on each side are left
    assert len(trim_to_speech(wav, 24000, 6.0, lambda w: [])) == 6 * 24000
