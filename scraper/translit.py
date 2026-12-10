"""O'zbek kirill -> lotin o'girish (2023-yilgi rasmiy imlo asosida, apostrof: ʻ -> ')."""
import re

_MAP = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ж": "j", "з": "z", "и": "i",
    "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
    "с": "s", "т": "t", "у": "u", "ф": "f", "х": "x", "ч": "ch", "ш": "sh", "ъ": "'",
    "ь": "", "э": "e", "ю": "yu", "я": "ya", "ў": "o'", "қ": "q", "ғ": "g'", "ҳ": "h",
    "ё": "yo", "ц": "s", "щ": "sh", "ы": "i",
}
_VOWELS = set("аеёиоуэюяўАЕЁИОУЭЮЯЎ")


def _e(prev: str) -> str:
    # "е" so'z boshida yoki unlidan keyin "ye", aks holda "e"
    return "ye" if (not prev or not prev.isalpha() or prev in _VOWELS or prev in "ъьЪЬ") else "e"


def _ts(prev: str) -> str:
    # "ц" unlidan keyin "ts", undoshdan keyin / so'z boshida "s"
    return "ts" if prev and prev in _VOWELS else "s"


def cyr2lat(text: str) -> str:
    out = []
    prev = ""
    for ch in text:
        low = ch.lower()
        if low == "е":
            r = _e(prev)
        elif low == "ц":
            r = _ts(prev)
        elif low in _MAP:
            r = _MAP[low]
        else:
            out.append(ch)
            prev = ch
            continue
        if ch.isupper() and r:
            r = r[0].upper() + r[1:]
        out.append(r)
        prev = ch
    return "".join(out)


_APOS = re.compile(r"[ʻʼ’‘`´ʹ]")


def normalize_apostrophes(text: str) -> str:
    return _APOS.sub("'", text)


def cyrillic_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum("Ѐ" <= c <= "ӿ" for c in letters) / len(letters)


def to_latin(text: str) -> str:
    return normalize_apostrophes(cyr2lat(text))


# kun.uz, qalampir.uz kabi saytlar 2026-yildagi yangi lotin harflarini ishlatadi
_NEW_LATIN = {"ş": "sh", "Ş": "Sh", "ç": "ch", "Ç": "Ch", "ğ": "g'", "Ğ": "G'",
              "ö": "o'", "Ö": "O'", "ñ": "ng", "Ñ": "Ng"}
_NEW_RE = re.compile("|".join(_NEW_LATIN))


def normalize_new_latin(text: str) -> str:
    return _NEW_RE.sub(lambda m: _NEW_LATIN[m.group(0)], text)


def to_latin(text: str) -> str:  # noqa: F811 - yangi harflarni ham qamraydi
    return normalize_new_latin(normalize_apostrophes(cyr2lat(text)))
