"""Text tokenizer of Chatterbox Multilingual V3.

Port of `MTLTokenizer` from resemble-ai/chatterbox (MIT), reduced to the
languages that need no additional text processing.
"""
from unicodedata import normalize

from tokenizers import Tokenizer

SPACE = "[SPACE]"

# Left out: he, ja, ko, ru, zh. They need extra converters.
SUPPORTED_LANGUAGES = {
    "ar": "Arabic", "da": "Danish", "de": "German", "el": "Greek", "en": "English",
    "es": "Spanish", "fi": "Finnish", "fr": "French", "hi": "Hindi", "it": "Italian",
    "ms": "Malay", "nl": "Dutch", "no": "Norwegian", "pl": "Polish", "pt": "Portuguese",
    "sv": "Swedish", "sw": "Swahili", "tr": "Turkish",
}


def prepare_text(text: str, language: str) -> str:
    # NFKD splits umlauts into base letter + diaeresis. The model was trained this way.
    # Upper case stays: Resemble's V3 demo runs V3 with "NFKD,fullcase". Their GitHub code
    # lowercases for V2 and V3 alike.
    return f"[{language}]{normalize('NFKD', text)}".replace(" ", SPACE)


class T3Tokenizer:
    def __init__(self, vocab_file):
        self._tokenizer = Tokenizer.from_file(str(vocab_file))

    def check_language(self, language: str) -> None:
        if self._tokenizer.token_to_id(f"[{language}]") is None:
            raise ValueError(f"Tokenizer has no language tag [{language}]")

    def encode(self, text: str, language: str) -> list[int]:
        return self._tokenizer.encode(prepare_text(text, language)).ids
