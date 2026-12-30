"""Downloads Chatterbox Multilingual V3 and loads everything except the vLLM part."""
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file

from ..config import Settings
from ..models.s3gen import S3Gen
from ..models.t3.modules.t3_config import T3Config, hf_config
from ..models.t3.prompt import T3PromptEncoder
from ..models.t3.tokenizer import T3Tokenizer
from ..models.voice_encoder import VoiceEncoder
from .voices import Voice, VoiceEncoderPipeline

REPO_ID = "ResembleAI/chatterbox"
TURBO_REPO_ID = "ResembleAI/chatterbox-turbo"
TURBO_WEIGHTS = "s3gen_meanflow.safetensors"
T3_WEIGHTS = "t3_mtl23ls_v3.safetensors"
TOKENIZER = "grapheme_mtl_merged_expanded_v1.json"


@dataclass
class Components:
    prompt_encoder: T3PromptEncoder
    tokenizer: T3Tokenizer
    s3gen: S3Gen
    voices: VoiceEncoderPipeline
    t3_model_dir: Path


def fetch_checkpoint(settings: Settings) -> Path:
    files = [T3_WEIGHTS, TOKENIZER, "ve.pt", "conds.pt"]
    if not settings.turbo_decoder:
        files.append(settings.s3gen_weights)
    if settings.model_dir:
        directory = Path(settings.model_dir)
        missing = [f for f in files if not (directory / f).is_file()]
        if missing:
            raise FileNotFoundError(f"{directory}: missing {', '.join(missing)}")
        return directory
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(REPO_ID, revision=settings.model_revision, allow_patterns=files))


def fetch_s3gen(settings: Settings, ckpt: Path) -> Path:
    if not settings.turbo_decoder:
        return ckpt / settings.s3gen_weights
    if settings.model_dir:
        if not (ckpt / TURBO_WEIGHTS).is_file():
            raise FileNotFoundError(f"{ckpt}: missing {TURBO_WEIGHTS}")
        return ckpt / TURBO_WEIGHTS
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(TURBO_REPO_ID, TURBO_WEIGHTS, revision=settings.turbo_revision))


def make_vllm_model_dir(t3_weights: Path, num_hidden_layers: int = 30) -> Path:
    """vLLM wants a directory with config.json and weights."""
    directory = Path(tempfile.mkdtemp(prefix="chatterbox-t3-"))
    (directory / "config.json").write_text(json.dumps(hf_config(num_hidden_layers)))
    (directory / "model.safetensors").symlink_to(t3_weights.resolve())
    return directory


def _load_s3gen(path: Path, meanflow: bool = False) -> S3Gen:
    s3gen = S3Gen(meanflow=meanflow)
    weights = (load_file(path) if path.suffix == ".safetensors"
               else torch.load(path, map_location="cpu", weights_only=True))
    missing, unexpected = s3gen.load_state_dict(weights, strict=False)
    # The tokenizer buffers are computed at construction and not part of the checkpoint.
    missing = set(missing) - {"tokenizer._mel_filters", "tokenizer.window"}
    if missing or unexpected:
        raise RuntimeError(f"S3Gen checkpoint does not fit: missing {sorted(missing)[:5]}, unexpected {unexpected[:5]}")
    return s3gen


def load_components(settings: Settings, device: str) -> Components:
    ckpt = fetch_checkpoint(settings)

    prompt_encoder = T3PromptEncoder()
    weights = load_file(ckpt / T3_WEIGHTS)
    prompt_encoder.load_t3_weights(weights)
    layers = 1 + max(int(k.split(".")[2]) for k in weights if k.startswith("tfmr.layers."))
    del weights

    tokenizer = T3Tokenizer(ckpt / TOKENIZER)
    tokenizer.check_language(settings.language)

    voice_encoder = VoiceEncoder()
    voice_encoder.load_state_dict(torch.load(ckpt / "ve.pt", map_location="cpu", weights_only=True))
    s3gen = _load_s3gen(fetch_s3gen(settings, ckpt), settings.turbo_decoder).to(device).eval()

    conds = torch.load(ckpt / "conds.pt", map_location="cpu", weights_only=True)
    builtin = Voice(speaker_emb=conds["t3"]["speaker_emb"],
                    prompt_speech_tokens=conds["t3"]["cond_prompt_speech_tokens"],
                    s3gen_ref=conds["gen"])
    voices = VoiceEncoderPipeline(s3gen, voice_encoder.to(device).eval(), builtin,
                                  settings.reference_seconds, T3Config.speech_cond_prompt_len)
    return Components(prompt_encoder.to(device).eval(), tokenizer, s3gen, voices,
                      make_vllm_model_dir(ckpt / T3_WEIGHTS, layers))
