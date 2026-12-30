"""Schreibt Datum, Uhrzeit, Zahlen und Einheiten so aus, wie man sie spricht.

Das Modell sieht nur Buchstaben. Ziffern und Zeichen wie "14:30" oder "-3 °C"
liest es unzuverlässig vor, ausgeschriebene Wörter nicht.
"""
import re

from .numbers_de import cardinal, digits, ordinal, year

_MONTHS = ("Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August",
           "September", "Oktober", "November", "Dezember")
_MONTH_RE = "|".join(_MONTHS) + "|Jänner|Feber"

# unit -> (singular mit Artikel, plural)
_UNITS = {
    "°C": ("ein Grad Celsius", "Grad Celsius"),
    "°F": ("ein Grad Fahrenheit", "Grad Fahrenheit"),
    "°": ("ein Grad", "Grad"),
    "%": ("ein Prozent", "Prozent"),
    "‰": ("ein Promille", "Promille"),
    "km/h": ("ein Kilometer pro Stunde", "Kilometer pro Stunde"),
    "m/s": ("ein Meter pro Sekunde", "Meter pro Sekunde"),
    "l/m²": ("ein Liter pro Quadratmeter", "Liter pro Quadratmeter"),
    "l/qm": ("ein Liter pro Quadratmeter", "Liter pro Quadratmeter"),
    "µg/m³": ("ein Mikrogramm pro Kubikmeter", "Mikrogramm pro Kubikmeter"),
    "W/m²": ("ein Watt pro Quadratmeter", "Watt pro Quadratmeter"),
    "km²": ("ein Quadratkilometer", "Quadratkilometer"),
    "m²": ("ein Quadratmeter", "Quadratmeter"),
    "m³": ("ein Kubikmeter", "Kubikmeter"),
    "hPa": ("ein Hektopascal", "Hektopascal"),
    "mbar": ("ein Millibar", "Millibar"),
    "km": ("ein Kilometer", "Kilometer"),
    "cm": ("ein Zentimeter", "Zentimeter"),
    "mm": ("ein Millimeter", "Millimeter"),
    "m": ("ein Meter", "Meter"),
    "kg": ("ein Kilogramm", "Kilogramm"),
    "g": ("ein Gramm", "Gramm"),
    "ml": ("ein Milliliter", "Milliliter"),
    "l": ("ein Liter", "Liter"),
    "kWh": ("eine Kilowattstunde", "Kilowattstunden"),
    "kW": ("ein Kilowatt", "Kilowatt"),
    "W": ("ein Watt", "Watt"),
    "V": ("ein Volt", "Volt"),
    "TB": ("ein Terabyte", "Terabyte"),
    "GB": ("ein Gigabyte", "Gigabyte"),
    "MB": ("ein Megabyte", "Megabyte"),
    "GHz": ("ein Gigahertz", "Gigahertz"),
    "MHz": ("ein Megahertz", "Megahertz"),
    "ms": ("eine Millisekunde", "Millisekunden"),
    "Std.": ("eine Stunde", "Stunden"),
    "Std": ("eine Stunde", "Stunden"),
    "Min.": ("eine Minute", "Minuten"),
    "min": ("eine Minute", "Minuten"),
    "Sek.": ("eine Sekunde", "Sekunden"),
    "s": ("eine Sekunde", "Sekunden"),
    "ct": ("ein Cent", "Cent"),
    "€": ("ein Euro", "Euro"),
    "EUR": ("ein Euro", "Euro"),
    "$": ("ein Dollar", "Dollar"),
}
_UNIT_RE = "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))

_ABBREVIATIONS = [
    (r"\bz\.\s?B\.", "zum Beispiel"), (r"\bd\.\s?h\.", "das heißt"),
    (r"\bu\.\s?a\.", "unter anderem"), (r"\bv\.\s?a\.", "vor allem"),
    (r"\bca\.", "circa"), (r"\bbzw\.", "beziehungsweise"), (r"\busw\.", "und so weiter"),
    (r"\bevtl\.", "eventuell"), (r"\bggf\.", "gegebenenfalls"), (r"\binkl\.", "inklusive"),
    (r"\bmax\.", "maximal"), (r"\bmin\.(?=\s*[-−]?\d)", "minimal"), (r"\bNr\.", "Nummer"),
    (r"\bDr\.", "Doktor"), (r"\bProf\.", "Professor"), (r"(?<=[a-zäöüß])str\.(?=\s*\d)", "straße"),
]

# A number: 1.234.567 | 1234, optionally with decimals. No sign.
_NUM = r"(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?"
_SIGN = r"(?:(?<![\w.,)])[-−–+](?=\d))?"
_DASH = r"\s?[-−–]\s?"


def _number(text: str) -> str:
    sign = ""
    if text[0] in "-−–":
        sign, text = "minus ", text[1:]
    elif text[0] == "+":
        sign, text = "plus ", text[1:]
    whole, _, frac = text.partition(",")
    plain = whole.replace(".", "")
    if not frac and "." not in whole and len(plain) > 1 and (plain[0] == "0" or len(plain) > 9):
        return sign + digits(plain)  # Telefonnummern, Postleitzahlen mit 0, Kennungen
    return sign + cardinal(int(plain)) + (f" Komma {digits(frac)}" if frac else "")


def _ending(before: str) -> str:
    """Endung der Ordnungszahl anhand der Wörter davor ("am 3." / "der 3." / "3.")."""
    words = re.findall(r"[A-Za-zÄÖÜäöüß]+", re.split(r"[.!?;]\s", before)[-1].lower())[-3:]
    for word in reversed(words):
        if word in {"am", "vom", "zum", "dem", "den", "beim", "ab", "seit", "bis", "im", "des"}:
            return "ten"
        if word in {"der", "die", "das"}:
            return "te"
    return "ter"


def _date(m: re.Match) -> str:
    day, month, yr = int(m["d"]), int(m["m"]), m["y"]
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return m[0]
    out = f"{ordinal(day, _ending(m.string[: m.start()]))} {_MONTHS[month - 1]}"
    if yr:
        out += " " + year(int(yr) if len(yr) == 4 else 2000 + int(yr))
    return out


def _time(m: re.Match) -> str:
    h, minute, sec = int(m["h"]), int(m["min"]), m["s"]
    if h > 24 or minute > 59:
        return m[0]
    out = ("ein" if h == 1 else cardinal(h)) + " Uhr"
    if minute:
        out += " " + cardinal(minute)
    if sec and int(sec):
        out += f" und {_quantity(str(int(sec)), 's')}"
    return out


def _quantity(num: str, unit: str) -> str:
    one, many = _UNITS[unit]
    if unit in ("€", "EUR") and re.fullmatch(r"[^,]+,\d\d", num):
        euros, cents = num.split(",")
        head = _quantity(euros, unit)
        return head if cents == "00" else f"{head} {cardinal(int(cents))}"
    if num.lstrip("+-−–") == "1":
        return _number(num)[: -len("eins")] + one
    return f"{_number(num)} {many}"


def _day_with_month(m: re.Match) -> str:
    ending = _ending(m.string[: m.start()])
    first = f"{ordinal(int(m['d0']), ending)} {'bis' if m['sep'].strip() in '-−–' else m['sep'].strip()} " if m["d0"] else ""
    out = f"{first}{ordinal(int(m['d']), ending)} {m['month']}"
    return out + (f" {year(int(m['y']))}" if m["y"] else "")


def normalize_german(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u202f", " ").replace("℃", "°C").replace("º", "°")
    text = re.sub(r"°\s+([CF])\b", r"°\1", text)
    for pattern, word in _ABBREVIATIONS:
        text = re.sub(pattern, word, text)

    # Datum
    text = re.sub(r"\b(?P<y>\d{4})-(?P<m>\d\d)-(?P<d>\d\d)\b", _date, text)
    text = re.sub(r"(?<![\d.,])(?P<d>\d{1,2})\.\s?(?P<m>\d{1,2})\.\s?(?P<y>\d{4}|\d\d(?!:|[.,]\d))(?!\d|\s?Uhr)", _date, text)
    text = re.sub(r"(?<![\d.,])(?P<d>\d{1,2})\.(?P<m>0?[1-9]|1[0-2])\.(?P<y>)(?!\d)", _date, text)
    text = re.sub(rf"\b(?:(?P<d0>\d{{1,2}})\.(?P<sep>\s?[-−–]\s?|\s(?:und|bis|oder)\s))?"
                  rf"(?P<d>\d{{1,2}})\.\s?(?P<month>{_MONTH_RE})\b(?:\s(?P<y>\d{{4}})\b)?", _day_with_month, text)

    # Uhrzeit
    text = re.sub(rf"(?<=\d){_DASH}(?=\d{{1,2}}(?:[:.]\d\d)?\sUhr\b)", " Uhr bis ", text)
    text = re.sub(rf"(?<=\d:\d\d){_DASH}(?=\d{{1,2}}:\d\d)", " bis ", text)
    text = re.sub(r"(?<![\d:.,])(?P<h>\d{1,2}):(?P<min>\d\d)(?::(?P<s>\d\d))?(?![\d:])(?:\s?Uhr\b)?", _time, text)
    text = re.sub(r"(?<![\d:.,])(?P<h>\d{1,2})\.(?P<min>\d\d)(?P<s>)\s?Uhr\b", _time, text)
    text = re.sub(r"\b0?1\sUhr\b", "ein Uhr", text)
    text = re.sub(r"\b(\d{1,2})(?=\sUhr\b)", lambda m: cardinal(int(m[1])), text)

    # Bereiche: "3-5 °C", "10 – 15 %"
    text = re.sub(rf"(?<![\w.,/-])({_SIGN}{_NUM})(?:\s?(?:{_UNIT_RE}))?{_DASH}(?=[-−]?{_NUM}\s?(?:{_UNIT_RE})(?!\w))",
                  r"\1 bis ", text)

    text = re.sub(r"(?<![\w.,/:-])(\d{1,4})\s?[-−–]\s?(\d{1,4})(?![\w.,/:-]|\s?[-−–]\s?\d)",
                  lambda m: f"{m[1]} {'bis' if int(m[1]) < int(m[2]) else 'zu'} {m[2]}", text)

    # Menge mit Einheit
    text = re.sub(rf"(?<![\w.,])({_SIGN}{_NUM})\s?({_UNIT_RE})(?![\w²³/])",
                  lambda m: _quantity(m[1], m[2]), text)

    # Jahreszahl und Ordnungszahl im Zusammenhang
    text = re.sub(r"\b(im Jahre?|im|seit|Jahr|Januar|Februar|März|April|Mai|Juni|Juli|August|September|"
                  r"Oktober|November|Dezember)\s(1[1-9]\d\d|20\d\d)\b(?![.,]\d)",
                  lambda m: f"{m[1]} {year(int(m[2]))}", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(der|die|das|am|vom|zum|dem|den|im)\s(\d{1,3})\.(?=\s\w)",
                  lambda m: f"{m[1]} {ordinal(int(m[2]), _ending(m[1]))}", text, flags=re.IGNORECASE)

    # Versionsnummern und IP-Adressen, danach alle übrigen Zahlen
    text = re.sub(r"(?<![\d.,])\d+(?:\.\d+){2,}(?![\d,])",
                  lambda m: m[0] if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", m[0])
                  else " Punkt ".join(cardinal(int(p)) for p in m[0].split(".")), text)
    text = re.sub(r"(?<![\d.,])(\d+)\.(\d{1,2})(?![\d.,]\d|\d)", r"\1,\2", text)  # 3.5 -> 3,5
    text = re.sub(r"(?<![\d.,])1(?=\s[A-ZÄÖÜ][a-zäöü])", "ein", text)
    text = re.sub(rf"(?<=[A-Za-zÄÖÜäöüß])(?=\d)|(?<=\d)(?=[A-Za-zÄÖÜäöüß])", " ", text)
    text = re.sub(rf"{_SIGN}{_NUM}", lambda m: _number(m[0]), text)

    text = text.replace("&", " und ").replace("°", " Grad ").replace("%", " Prozent ").replace("€", " Euro ")
    return re.sub(r"[ \t]+", " ", text).strip()
