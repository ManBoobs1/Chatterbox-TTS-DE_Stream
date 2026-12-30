import pytest

from chatterbox_vllm.text import normalize_german
from chatterbox_vllm.text.numbers_de import cardinal, ordinal, year


@pytest.mark.parametrize("n, word", [
    (0, "null"), (1, "eins"), (16, "sechzehn"), (17, "siebzehn"), (21, "einundzwanzig"), (30, "dreißig"),
    (100, "einhundert"), (101, "einhunderteins"), (1000, "eintausend"), (1013, "eintausenddreizehn"),
    (21000, "einundzwanzigtausend"), (1_000_000, "eine Million"), (2_000_001, "zwei Millionen eins"), (-7, "minus sieben"),
])
def test_cardinal(n, word):
    assert cardinal(n) == word


@pytest.mark.parametrize("n, word", [
    (1, "erste"), (3, "dritte"), (7, "siebte"), (8, "achte"), (11, "elfte"), (13, "dreizehnte"), (17, "siebzehnte"),
    (18, "achtzehnte"), (20, "zwanzigste"), (21, "einundzwanzigste"), (28, "achtundzwanzigste"), (31, "einunddreißigste"),
    (100, "einhundertste"), (101, "einhunderterste"),
])
def test_ordinal(n, word):
    assert ordinal(n) == word


def test_year():
    assert year(1999) == "neunzehnhundertneunundneunzig"
    assert year(2026) == "zweitausendsechsundzwanzig"


@pytest.mark.parametrize("text, spoken", [
    # Datum
    ("der 29.12.2026", "der neunundzwanzigste Dezember zweitausendsechsundzwanzig"),
    ("am 1.1.27", "am ersten Januar zweitausendsiebenundzwanzig"),
    ("Dienstag, 29. Dezember", "Dienstag, neunundzwanzigster Dezember"),
    ("vom 29. bis 31. Dezember", "vom neunundzwanzigsten bis einunddreißigsten Dezember"),
    ("am 24.12. abends", "am vierundzwanzigsten Dezember abends"),
    ("am 16.12.26, danach", "am sechzehnten Dezember zweitausendsechsundzwanzig, danach"),
    ("am 2026-01-07", "am siebten Januar zweitausendsechsundzwanzig"),
    ("am 45.13.2026", "am fünfundvierzig Punkt dreizehn Punkt zweitausendsechsundzwanzig"),
    # Uhrzeit
    ("07:05 Uhr", "sieben Uhr fünf"), ("14:00", "vierzehn Uhr"), ("1:30 Uhr", "ein Uhr dreißig"),
    ("14.30 Uhr", "vierzehn Uhr dreißig"), ("0:15 Uhr", "null Uhr fünfzehn"), ("8-12 Uhr", "acht Uhr bis zwölf Uhr"),
    ("9:30-11:00 Uhr", "neun Uhr dreißig bis elf Uhr"),
    # Wetter
    ("-3,5 °C", "minus drei Komma fünf Grad Celsius"), ("1 °C", "ein Grad Celsius"), ("-1°C", "minus ein Grad Celsius"),
    ("3-5 °C", "drei bis fünf Grad Celsius"), ("-5 bis -2 °C", "minus fünf bis minus zwei Grad Celsius"),
    ("zwischen -10 und -5 Grad", "zwischen minus zehn und minus fünf Grad"),
    ("85 % Luftfeuchte", "fünfundachtzig Prozent Luftfeuchte"), ("25 km/h", "fünfundzwanzig Kilometer pro Stunde"),
    ("1013 hPa", "eintausenddreizehn Hektopascal"), ("0,5 l/m²", "null Komma fünf Liter pro Quadratmeter"),
    # Sonstiges
    ("3,50 €", "drei Euro fünfzig"), ("1.234,56 €", "eintausendzweihundertvierunddreißig Euro sechsundfünfzig"),
    ("1 Tag", "ein Tag"), ("5-10 Minuten", "fünf bis zehn Minuten"), ("der 3. Platz", "der dritte Platz"),
    ("RTX3090", "RTX dreitausendneunzig"), ("seit 1985", "seit neunzehnhundertfünfundachtzig"),
    ("z. B. ca. 3", "zum Beispiel circa drei"), ("0171234", "null eins sieben eins zwei drei vier"),
    ("192.168.1.20", "einhundertzweiundneunzig Punkt einhundertachtundsechzig Punkt eins Punkt zwanzig"),
    ("Es sind 5. Morgen mehr.", "Es sind fünf. Morgen mehr."), ("Ohne Zahlen bleibt alles gleich.", "Ohne Zahlen bleibt alles gleich."),
])
def test_normalize(text, spoken):
    assert normalize_german(text) == spoken


def test_no_digits_left():
    import re
    text = "1.2.3 12-34-56 7/8 9:99 25:00 3,14159 x2y 1.000.000 00:00:01 ½ 12.345,6 -0,1 +4 #5 (6) 31.2.2026 1:2"
    assert not re.search(r"[0-9]", normalize_german(text))
