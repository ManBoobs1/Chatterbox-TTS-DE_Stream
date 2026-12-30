"""Our T3 on vLLM must produce exactly the tokens of the original implementation.

Uses random weights and three layers, so neither a GPU nor the real model is
needed. Requires vLLM (on a machine without GPU: a CPU build) and
CHATTERBOX_REFERENCE.
"""
import asyncio

import pytest
from conftest import needs_vllm

torch = pytest.importorskip("torch")

LAYERS = 3
STEPS = 60
TEXTS = [list(range(300, 320)), [2450, 7, 9, 700, 696, 695, 697, 12] * 9, [1999, 40, 41]]


@pytest.fixture(scope="module")
def models(reference, tmp_path_factory):
    from safetensors.torch import save_file

    from chatterbox.models.t3 import T3
    from chatterbox.models.t3.llama_configs import LLAMA_CONFIGS
    from chatterbox.models.t3.modules.t3_config import T3Config
    from chatterbox_vllm.models.t3.prompt import T3PromptEncoder

    torch.manual_seed(1)
    LLAMA_CONFIGS["Llama_520M"]["num_hidden_layers"] = LAYERS
    original = T3(T3Config.multilingual()).eval()
    with torch.no_grad():
        # Make text, position and voice matter as much as in a trained model.
        for emb in (original.text_emb, original.speech_emb):
            emb.weight.normal_(0, 0.3)
        for emb in (original.text_pos_emb.emb, original.speech_pos_emb.emb):
            emb.weight.normal_(0, 0.3)
    path = tmp_path_factory.mktemp("t3") / "t3.safetensors"
    weights = {k: v.contiguous().clone() for k, v in original.state_dict().items()}
    save_file(weights, path)
    encoder = T3PromptEncoder().eval()
    encoder.load_t3_weights(weights)
    speaker, prompt = torch.randn(1, 256), torch.randint(0, 6561, (1, 150))
    return original, encoder, path, speaker, prompt


def original_tokens(models, text, cfg=0.5):
    from chatterbox.models.t3.modules.cond_enc import T3Cond
    original, _, _, speaker, prompt = models
    ids = torch.tensor([[255, *text, 0]] * 2)
    cond = T3Cond(speaker_emb=speaker, cond_prompt_speech_tokens=prompt, emotion_adv=0.7 * torch.ones(1, 1, 1))
    # top_p close to 0 keeps only the best token.
    out = original.inference(t3_cond=cond, text_tokens=ids, max_new_tokens=STEPS, temperature=1.0,
                             top_p=1e-6, min_p=0.0, repetition_penalty=1.2, cfg_weight=cfg)
    return out[0].tolist()


def test_prompt_embeddings(models):
    from chatterbox.models.t3.modules.cond_enc import T3Cond
    original, encoder, _, speaker, prompt = models
    cond = T3Cond(speaker_emb=speaker, cond_prompt_speech_tokens=prompt, emotion_adv=0.7 * torch.ones(1, 1, 1))
    ids = torch.tensor([[255, *TEXTS[0], 0]] * 2)
    with torch.inference_mode():
        expected, _ = original.prepare_input_embeds(
            t3_cond=cond, text_tokens=ids, speech_tokens=torch.full((2, 1), 6561), cfg_weight=0.5)
    _, ours = encoder.build(encoder.encode_voice(speaker, prompt, 0.7), TEXTS[0])
    n = expected.shape[1]
    assert len(ours) == n + 1  # second BOS, added later in the original
    assert torch.allclose(ours[:n, :1024], expected[0], atol=1e-5)
    assert torch.allclose(ours[:n, 1024:], expected[1], atol=1e-5)
    assert torch.equal(ours[n], ours[n - 1])


@needs_vllm
def test_same_tokens_as_original(models, monkeypatch):
    from chatterbox_vllm.config import Settings
    from chatterbox_vllm.core.engine import Request, T3Engine
    from chatterbox_vllm.core.loader import make_vllm_model_dir

    overrides = {}
    if not torch.cuda.is_available():
        monkeypatch.setenv("VLLM_CPU_KVCACHE_SPACE", "1")
        overrides["dtype"] = "float32"  # like the original, for an exact comparison

    expected = [original_tokens(models, t) for t in TEXTS]
    without_cfg = original_tokens(models, TEXTS[0], cfg=0.0)
    assert expected[0] != without_cfg, "test would not notice broken guidance"

    _, encoder, path, speaker, prompt = models
    voice = encoder.encode_voice(speaker, prompt, 0.7)

    async def run():
        engine = T3Engine(make_vllm_model_dir(path, LAYERS), Settings(cuda_graphs=False), **overrides)
        try:
            async def one(text):
                ids, embeds = encoder.build(voice, text)
                request = Request("", temperature=0.0, min_p=0.0, repetition_penalty=1.2)
                return [t async for new, _ in engine.generate(ids, embeds, request, STEPS, 6562) for t in new]
            alone = [await one(t) for t in TEXTS]
            together = await asyncio.gather(*map(one, TEXTS))
            return alone, together
        finally:
            engine.shutdown()

    alone, together = asyncio.run(run())
    assert alone == expected
    assert together == expected
