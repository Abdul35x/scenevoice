"""Text normaliser: prepares VLM output for a speech synthesiser.

Removes markdown and emoji, expands digits, common units and abbreviations
so the TTS voice reads them the way a person would say them.
"""
import re

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven",
        "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
        "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
        "eighty", "ninety"]

UNITS = {
    "m": "metres", "km": "kilometres", "cm": "centimetres",
    "kg": "kilograms", "mph": "miles per hour", "km/h": "kilometres per hour",
}
ABBREVIATIONS = {
    "Dr.": "Doctor", "Mr.": "Mister", "Mrs.": "Missus", "St.": "Street",
    "e.g.": "for example", "i.e.": "that is", "etc.": "and so on",
}


def number_to_words(n):
    n = int(n)
    if n < 0:
        return "minus " + number_to_words(-n)
    if n < 20:
        return ONES[n]
    if n < 100:
        rest = n % 10
        return TENS[n // 10] + ("-" + ONES[rest] if rest else "")
    if n < 1000:
        rest = n % 100
        return ONES[n // 100] + " hundred" + (" and " + number_to_words(rest) if rest else "")
    return str(n)


def normalise(text):
    text = re.sub(r"[*_#>`\[\]()]", "", text)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    for short, long_form in ABBREVIATIONS.items():
        text = text.replace(short, long_form)
    text = re.sub(
        r"(\d+(?:\.\d+)?)\s*(km/h|mph|km|cm|kg|m)\b",
        lambda m: _expand_number(m.group(1)) + " " + UNITS[m.group(2)],
        text,
    )
    text = re.sub(r"\b\d+\b", lambda m: _expand_number(m.group(0)), text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _expand_number(token):
    if "." in token:
        whole, frac = token.split(".", 1)
        return number_to_words(int(whole)) + " point " + " ".join(
            ONES[int(d)] for d in frac if d.isdigit())
    value = int(token)
    if value > 999:
        return token
    return number_to_words(value)
