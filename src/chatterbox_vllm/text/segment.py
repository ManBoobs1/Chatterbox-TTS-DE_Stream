"""Punctuation clean-up, splitting into segments, length limit."""
import re

_REPLACEMENTS = [
    ("...", ", "), ("…", ", "), (":", ","), (" - ", ", "), (" – ", ", "), (" — ", ", "),
    (";", ", "), ("—", "-"), ("–", "-"), ("„", '"'), ("“", '"'), ("”", '"'),
    ("‚", "'"), ("‘", "'"), ("’", "'"), ("»", '"'), ("«", '"'),
]
_ENDINGS = (".", "!", "?", "-", ",")


def clean_punctuation(text: str) -> str:
    """`punc_norm` of the reference implementation plus German quotation marks."""
    text = " ".join(text.split())
    for old, new in _REPLACEMENTS:
        text = text.replace(old, new)
    text = re.sub(r"\s+([,.!?])", r"\1", " ".join(text.split()))
    text = re.sub(r",(?:\s*,)+", ",", text)
    if text and not text.rstrip("\"')").endswith(_ENDINGS):
        text += "."
    return text


def _split_long(sentence: str, limit: int) -> list[str]:
    parts = []
    while len(sentence) > limit:
        window = sentence[: limit + 1]
        cut = max(window.rfind(mark) + 1 for mark in (", ", "; ", ": ", " - ", " – "))
        if cut < limit // 3:
            cut = window.rfind(" ")
        if cut <= 0:
            cut = limit
        parts.append(sentence[:cut].strip())
        sentence = sentence[cut:].strip()
    if sentence:
        parts.append(sentence)
    return parts


def split_segments(text: str, limit: int = 220) -> list[str]:
    """Split at sentence ends and join short sentences up to `limit` characters.

    Every streamed chunk decodes its whole segment again, so the limit bounds the
    work per chunk. Very short segments make the model hallucinate, hence joining.
    """
    sentences = [s.strip() for s in re.split(r"(?<=[.!?…])[\"“”'»«)]*\s+|\n+", text)]
    segments: list[str] = []
    for sentence in sentences:
        # Spelled-out numbers start in lower case ("7. Januar" -> "siebter Januar").
        sentence = sentence[:1].upper() + sentence[1:]
        for part in _split_long(sentence, limit):
            if not re.search(r"\w", part):
                continue
            if segments and len(segments[-1]) + 1 + len(part) <= limit:
                joiner = " " if segments[-1].endswith((".", "!", "?", ",", "…")) else ". "
                segments[-1] += joiner + part
            else:
                segments.append(part)
    return [clean_punctuation(s) for s in segments]


# Words whose full stop does not end a sentence, besides numbers and single letters.
_ABBREVIATIONS = set("bzw ca usw etc evtl ggf inkl exkl zzgl max min nr dr prof st str tel mio mrd vgl sog bspw "
                     "std sek jan feb apr jun jul aug sep sept okt nov dez mo di mi do fr sa so".split())
_SENTENCE_END = re.compile(r"[.!?…]+[\"“”'»«)*]*\s+|\n+")


def split_complete(text: str) -> tuple[str, str]:
    """Splits text that is still growing into finished sentences and the rest."""
    end = 0
    for match in _SENTENCE_END.finditer(text):
        if match[0][0] == ".":
            word = re.search(r"[^\W_]*$", text[: match.start()])[0].lower()
            if len(word) == 1 or word.isdigit() or word in _ABBREVIATIONS:
                continue
        end = match.end()
    return text[:end], text[end:]


def max_speech_tokens(text: str) -> int:
    """Upper bound against endless babbling. 25 tokens are one second.

    German is read at about 15 characters per second (1.7 tokens per character),
    so 4 tokens per character plus 3 seconds never cuts normal speech.
    """
    return 75 + 4 * len(text)
