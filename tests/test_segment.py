import pytest

from chatterbox_vllm.text import clean_punctuation, max_speech_tokens, split_complete, split_segments


def test_joins_short_and_respects_limit():
    text = "Ja. Nein. " + "Das ist ein ganz normaler Satz mit etwas Inhalt. " * 10
    parts = split_segments(text, 120)
    assert all(len(p) <= 121 for p in parts)
    assert parts[0].startswith("Ja. Nein. Das ist")
    assert " ".join(parts) == " ".join(text.split())


def test_long_sentence_is_split_without_loss():
    text = "Wort, " * 100 + "Ende"
    parts = split_segments(text, 100)
    assert "".join(parts).replace(" ", "").count("Wort") == 100
    assert max(map(len, parts)) <= 101
    assert "".join(split_segments("A" * 500, 100)).rstrip(".").replace(".", "") == "A" * 500


def test_nothing_to_say():
    assert split_segments(" ... \n - !? ") == []


def test_newlines_separate_sentences():
    assert split_segments("Wetter\nSonnig") == ["Wetter. Sonnig."]


def test_punctuation():
    assert clean_punctuation("„Hallo“ – sagte er: ja…") == '"Hallo", sagte er, ja,'
    assert clean_punctuation("Er sagt „Hallo.“") == 'Er sagt "Hallo."'


def test_token_limit_leaves_room():
    assert max_speech_tokens("x" * 150) >= 2 * 250  # 150 characters take about 10 s = 250 tokens


def test_sentences_start_with_a_capital_letter():
    assert split_segments("siebter Januar. zwei Grad.") == ["Siebter Januar. Zwei Grad."]


@pytest.mark.parametrize("text,complete", [
    ("Hallo Welt. Wie", "Hallo Welt. "),
    ("Hallo Welt.", ""),  # could still become "Welt.de"
    ("Heute ist der 29. Dezember", ""),
    ("Es sind z. B. drei Grad", ""),
    ("Der Wert liegt bei max. 5", ""),
    ("Ja! Der 3. Test: „Gut.“ Und", "Ja! Der 3. Test: „Gut.“ "),
    ("Erste Zeile\nZweite", "Erste Zeile\n"),
])
def test_split_complete(text, complete):
    assert split_complete(text) == (complete, text[len(complete):])
