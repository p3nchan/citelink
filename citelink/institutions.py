"""Institution and department canonicalization for thesis venues."""

from __future__ import annotations

import json
import re
import unicodedata
from importlib.resources import files
from typing import Final

from .normalize import norm_key


def _load_data() -> dict:
    resource = files("citelink").joinpath("data/institutions.json")
    with resource.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError("institutions.json must contain a JSON object")
    return value


_DATA: Final = _load_data()
_RULES: Final = _DATA["dept_reduction_rules"]
_DEGREE_SUFFIXES: Final = tuple(
    sorted(_RULES["degree_suffixes"], key=len, reverse=True)
)
_STRUCTURAL_UNITS: Final = tuple(
    sorted(_RULES["structural_units"], key=len, reverse=True)
)
_GROUP_MARKER: Final = re.compile(_RULES["group_strip_pattern"], re.IGNORECASE)
_TRAILING_PARENTHETICAL: Final = re.compile(r"(?:\([^()]*(?:原|formerly)[^()]*\))+$", re.I)


def _alias_lookup(name: str) -> dict[str, str]:
    aliases = _DATA[name]
    lookup: dict[str, str] = {}
    for alias, canonical in aliases.items():
        lookup[norm_key(alias)] = canonical
        lookup.setdefault(norm_key(canonical), canonical)
    return lookup


_OWNERSHIP_PREFIX: Final = re.compile(r"^(?:国立|私立)")


def _school_key(raw: str) -> str:
    # 國立/私立 are often omitted or added in citations, so keys never carry them.
    return _OWNERSHIP_PREFIX.sub("", norm_key(raw))


def _school_lookup() -> dict[str, str]:
    lookup: dict[str, str] = {}
    for alias, canonical in _DATA["school_aliases"].items():
        lookup[_school_key(alias)] = canonical
        lookup.setdefault(_school_key(canonical), canonical)
    # Renamed or merged schools keep the name printed on their theses.
    for rename in _DATA["renames"]:
        for name in (rename.get("from"), rename.get("to")):
            if name:
                lookup.setdefault(_school_key(name), name)
    lookup.pop("", None)
    return lookup


_SCHOOL_LOOKUP: Final = _school_lookup()
_DEPT_LOOKUP: Final = _alias_lookup("dept_aliases")
_FULL_SCHOOL_NAME: Final = re.compile(r"(?:大学|学院|university)$", re.I)
_UNIT_NAME: Final = re.compile(
    r"(?:学系|系|研究所|所|学位学程|学程|专班|组|中心|学院)$"
)
_NON_UNIT_INSTITUTION: Final = re.compile(r"大学|学院|研究院|university", re.I)
_FULL_SCHOOL_PREFIXES: Final = tuple(
    sorted(
        (key for key in _SCHOOL_LOOKUP if _FULL_SCHOOL_NAME.search(key)),
        key=lambda item: (-len(item), item),
    )
)
_SHORT_SCHOOL_PREFIXES: Final = tuple(
    sorted(
        (key for key in _SCHOOL_LOOKUP if not _FULL_SCHOOL_NAME.search(key)),
        key=lambda item: (-len(item), item),
    )
)


def _school_match(key: str) -> tuple[str, str] | None:
    """Return ``(canonical school, remainder)`` for a safe leading match."""

    exact = _SCHOOL_LOOKUP.get(key)
    if exact is not None:
        return exact, ""
    for prefix in _FULL_SCHOOL_PREFIXES:
        if key.startswith(prefix):
            return _SCHOOL_LOOKUP[prefix], key[len(prefix) :]
    for prefix in _SHORT_SCHOOL_PREFIXES:
        if not key.startswith(prefix):
            continue
        remainder = key[len(prefix) :]
        if _UNIT_NAME.search(remainder) and not _NON_UNIT_INSTITUTION.search(remainder):
            return _SCHOOL_LOOKUP[prefix], remainder
    return None


def normalize_dept(raw: str) -> str:
    """Reduce a department/program label while retaining its structural unit."""

    if not isinstance(raw, str):
        raise TypeError("raw must be a string")
    value = "".join(unicodedata.normalize("NFKC", raw).split())
    if not value:
        return ""

    for suffix in _DEGREE_SUFFIXES:
        if value.endswith(suffix):
            value = value[: -len(suffix)]
            break

    first_unit: tuple[int, int] | None = None
    for unit in _STRUCTURAL_UNITS:
        start = value.find(unit)
        if start < 0:
            continue
        if (
            first_unit is None
            or start < first_unit[0]
            or (start == first_unit[0] and len(unit) > first_unit[1])
        ):
            first_unit = (start, len(unit))
    if first_unit is not None:
        start, length = first_unit
        end = start + length
        if end < len(value):
            value = value[:end]

    value = _TRAILING_PARENTHETICAL.sub("", value)
    value = _GROUP_MARKER.sub("", value)
    return value.strip()


def canon_school(raw: str) -> str | None:
    """Return the canonical school for an alias or school-prefixed venue."""

    if not isinstance(raw, str):
        raise TypeError("raw must be a string")
    key = _school_key(raw)
    if not key:
        return None
    match = _school_match(key)
    return match[0] if match is not None else None


def split_school(raw: str) -> tuple[str, str] | None:
    """Return a safely matched canonical school and normalized remainder."""

    if not isinstance(raw, str):
        raise TypeError("raw must be a string")
    key = _school_key(raw)
    return _school_match(key) if key else None


def canon_dept(raw: str) -> str | None:
    """Reduce *raw* and return its canonical department alias, if known."""

    if not isinstance(raw, str):
        raise TypeError("raw must be a string")
    key = norm_key(normalize_dept(raw))
    return _DEPT_LOOKUP.get(key) if key else None


def split_venue(raw: str) -> tuple[str, str] | None:
    """Return canonical ``(school, department)`` parts for a thesis venue."""

    if not isinstance(raw, str):
        raise TypeError("raw must be a string")
    key = _school_key(raw)
    match = _school_match(key)
    if match is None:
        return None
    school, remainder = match
    department = canon_dept(remainder)
    if department is None:
        return None
    return school, department


__all__ = ["canon_dept", "canon_school", "normalize_dept", "split_school", "split_venue"]
