"""Shared text and year normalization helpers."""

from __future__ import annotations

import re
import unicodedata

from opencc import OpenCC


_OPENCC = OpenCC("t2s")
_SPACES = re.compile(r" +")
NORMALIZATION_VERSION = "1"


def norm_text(s: str) -> str:
    """Return the canonical, space-delimited representation of *s*."""

    normalized = unicodedata.normalize("NFKC", s)
    normalized = _OPENCC.convert(normalized)
    normalized = normalized.casefold()
    normalized = "".join(
        " " if unicodedata.category(char)[0] in "PSZC" else char
        for char in normalized
    )
    return _SPACES.sub(" ", normalized).strip()


def norm_key(s: str) -> str:
    """Return the space-free canonical matching key for *s*."""

    return norm_text(s).replace(" ", "")


def bigrams(key: str) -> set[str]:
    """Return the set of character bigrams in *key*."""

    if len(key) <= 1:
        return {key} if key else set()
    return {key[index : index + 2] for index in range(len(key) - 1)}


def contains(a: str, b: str) -> bool:
    """Whether the normalized shorter key is a substantial substring."""

    ka, kb = norm_key(a), norm_key(b)
    shorter, longer = (ka, kb) if len(ka) <= len(kb) else (kb, ka)
    return len(shorter) >= 10 and shorter in longer


def sim(a: str, b: str) -> float:
    """Return rounded Dice similarity over normalized character bigrams."""

    ka, kb = norm_key(a), norm_key(b)
    if not ka or not kb:
        return 0.0
    if ka == kb:
        return 1.0

    ba, bb = bigrams(ka), bigrams(kb)
    dice = 2 * len(ba & bb) / (len(ba) + len(bb))
    if contains(a, b):
        dice = max(dice, 0.95)
    return round(dice, 4)


def to_ad_year(y: int | str | None) -> int | None:
    """Convert a Republic-era/academic year to AD, or return ``None``."""

    if y is None or isinstance(y, bool):
        return None
    if isinstance(y, int):
        year = y
    elif isinstance(y, str):
        match = re.fullmatch(r"\s*(?:民國\s*)?(\d+)\s*", y)
        if match is None:
            return None
        year = int(match.group(1))
    else:
        return None

    if 0 <= year < 200:
        return year + 1911
    if 1000 <= year <= 9999:
        return year
    return None


def academic_year_to_ad(y: int) -> tuple[int, int]:
    """Return both AD calendar years spanned by academic year *y*."""

    return y + 1911, y + 1912
