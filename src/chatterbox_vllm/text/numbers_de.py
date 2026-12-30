"""Zahlen als deutsche Wörter."""

_SMALL = ("null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn "
          "vierzehn fünfzehn sechzehn siebzehn achtzehn neunzehn").split()
_TENS = ("", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig")
_BIG = ((10**9, "eine Milliarde", "Milliarden"), (10**6, "eine Million", "Millionen"))


def _below_1000(n: int, final: bool) -> str:
    """`final`: a trailing 1 is spoken "eins", otherwise "ein" (as in "eintausend")."""
    out = ""
    if n >= 100:
        h, n = divmod(n, 100)
        out = ("ein" if h == 1 else _SMALL[h]) + "hundert"
        if n == 0:
            return out
    if n == 1:
        return out + ("eins" if final else "ein")
    if n < 20:
        return out + _SMALL[n]
    t, u = divmod(n, 10)
    unit = "" if u == 0 else ("ein" if u == 1 else _SMALL[u]) + "und"
    return out + unit + _TENS[t]


def cardinal(n: int) -> str:
    if n < 0:
        return "minus " + cardinal(-n)
    if n >= 10**12:
        return digits(str(n))
    parts = []
    for size, one, many in _BIG:
        count, n = divmod(n, size)
        if count:
            parts.append(one if count == 1 else f"{_below_1000(count, True)} {many}")
    thousands, rest = divmod(n, 1000)
    word = (_below_1000(thousands, False) + "tausend") if thousands else ""
    if rest or not (word or parts):
        word += _below_1000(rest, True)
    if word:
        parts.append(word)
    return " ".join(parts)


def year(n: int) -> str:
    if 1100 <= n <= 1999:
        rest = n % 100
        return _below_1000(n // 100, False) + "hundert" + (_below_1000(rest, True) if rest else "")
    return cardinal(n)


def ordinal(n: int, ending: str = "te") -> str:
    """ending: "te", "ten" oder "ter"."""
    stem = cardinal(n)
    last = n % 100
    if 1 <= last <= 19:
        for regular, irregular in (("eins", "ers"), ("drei", "drit"), ("sieben", "sieb"), ("acht", "ach")):
            if last in (1, 3, 7, 8) and stem.endswith(regular):
                stem = stem[: -len(regular)] + irregular
                break
        return stem + ending
    return stem + "s" + ending


def digits(text: str) -> str:
    return " ".join(_SMALL[int(c)] for c in text)
