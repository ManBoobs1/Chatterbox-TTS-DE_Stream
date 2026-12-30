"""Voice registry: map a voice name (or inline override) to a reference clip path.

A resolved value of ``None`` means "use the model's built-in default conditionals".
"""
import base64
import json
import os
import uuid
from pathlib import Path
from typing import Dict, Optional


class VoiceNotFound(Exception):
    pass


class VoiceRegistry:
    def __init__(self, manifest: Dict[str, Optional[str]], tmp_dir: str = "/tmp/chatterbox_voices"):
        # name -> reference clip path (or None for model default)
        self.manifest = dict(manifest)
        self.tmp_dir = tmp_dir

    @classmethod
    def from_json(cls, path: str, **kwargs) -> "VoiceRegistry":
        with open(path) as f:
            data = json.load(f)
        # accept either {name: path} or {name: {"path": ...}}
        manifest = {
            name: (v.get("path") if isinstance(v, dict) else v)
            for name, v in data.items()
        }
        return cls(manifest, **kwargs)

    def names(self):
        return sorted(self.manifest.keys())

    def resolve(self, voice: str, reference_audio: Optional[str]) -> Optional[str]:
        """Return a filesystem path to the reference clip, or None for default."""
        if reference_audio:
            return self._materialize_override(reference_audio)
        if voice not in self.manifest:
            raise VoiceNotFound(
                f"Unknown voice '{voice}'. Known: {', '.join(self.names())}"
            )
        return self.manifest[voice]

    def _materialize_override(self, reference_audio: str) -> str:
        os.makedirs(self.tmp_dir, exist_ok=True)
        if reference_audio.startswith("http://") or reference_audio.startswith("https://"):
            import urllib.request
            dst = Path(self.tmp_dir) / f"{uuid.uuid4().hex}.audio"
            urllib.request.urlretrieve(reference_audio, dst)
            return str(dst)
        # else: base64 payload
        raw = base64.b64decode(reference_audio + "=" * (-len(reference_audio) % 4))
        dst = Path(self.tmp_dir) / f"{uuid.uuid4().hex}.audio"
        with open(dst, "wb") as f:
            f.write(raw)
        return str(dst)
