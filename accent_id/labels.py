"""Label normalisation: L1 aliases, sex, birthplace parsing and variety zones."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from accent_id.config import load_yaml


def normalize_text(value) -> str:
    """Lower-case, strip and collapse internal whitespace. None/NaN become ""."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().lower()


# --------------------------------------------------------------------------- L1

@dataclass
class L1Aliases:
    alias_to_canonical: dict[str, str] = field(default_factory=dict)
    exclude: set[str] = field(default_factory=set)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "L1Aliases":
        data = load_yaml(path) or {}
        mapping: dict[str, str] = {}
        for canonical, aliases in (data.get("merges") or {}).items():
            canonical = normalize_text(canonical)
            for alias in aliases or []:
                alias = normalize_text(alias)
                if alias in mapping and mapping[alias] != canonical:
                    raise ValueError(f"L1 alias {alias!r} maps to both {mapping[alias]!r} and {canonical!r}")
                mapping[alias] = canonical
        exclude = {normalize_text(x) for x in data.get("exclude") or []}
        return cls(mapping, exclude)

    def normalize(self, raw) -> str:
        name = normalize_text(raw)
        return self.alias_to_canonical.get(name, name)

    def is_excluded(self, raw) -> bool:
        return self.normalize(raw) in self.exclude


# --------------------------------------------------------------------------- sex

_SEX = {
    "female": "female", "f": "female", "famale": "female", "woman": "female", "w": "female",
    "male": "male", "m": "male", "man": "male",
}


def normalize_sex(raw) -> str | None:
    return _SEX.get(normalize_text(raw))


# --------------------------------------------------------------------------- geography

@dataclass
class Birthplace:
    city: str | None
    region: str | None     # everything between city and country, e.g. "ohio" or "nottinghamshire, england"
    country: str | None


class Geography:
    """Country normalisation, birthplace parsing and variety-zone assignment."""

    def __init__(self, cfg: dict):
        self.default_zone = cfg.get("default_zone", "country")
        self.country_aliases = {normalize_text(k): normalize_text(v) for k, v in (cfg.get("country_aliases") or {}).items()}
        self.subdivisions = {}
        for name, sub in (cfg.get("subdivisions") or {}).items():
            aliases = {normalize_text(k): normalize_text(v) for k, v in (sub.get("aliases") or {}).items()}
            lookup = {}
            for region, members in (sub.get("regions") or {}).items():
                for m in members:
                    m = normalize_text(m)
                    if m in lookup:
                        raise ValueError(f"{name}: {m!r} is listed in two regions")
                    lookup[m] = region
            self.subdivisions[name] = {"country": self.normalize_country(sub.get("country")), "aliases": aliases, "lookup": lookup}
        self.l1_tables = {}
        for l1, entry in (cfg.get("l1") or {}).items():
            zones = entry.get("zones")
            parsed = {"short": entry.get("short") or {}, "subdivide": {}}
            if zones == "country":
                parsed["zones"] = "country"
                parsed["subdivide"] = {self.normalize_country(c): s for c, s in (entry.get("subdivide") or {}).items()}
            else:
                lookup = {}
                for zone, countries in (zones or {}).items():
                    for c in countries:
                        c = self.normalize_country(c)
                        if c in lookup:
                            raise ValueError(f"{l1}: country {c!r} is listed in two zones")
                        lookup[c] = zone
                parsed["zones"] = lookup
                parsed["zone_names"] = list((zones or {}).keys())
            self.l1_tables[normalize_text(l1)] = parsed

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Geography":
        return cls(load_yaml(path) or {})

    def normalize_country(self, raw) -> str | None:
        name = normalize_text(raw)
        if not name:
            return None
        return self.country_aliases.get(name, name)

    def parse_birthplace(self, birthplace, country=None) -> Birthplace:
        """Split "city, region..., country". The metadata country wins when present;
        otherwise the last birthplace field is taken as the country."""
        parts = [p for p in (normalize_text(x) for x in normalize_text(birthplace).split(",")) if p]
        ctry = self.normalize_country(country)
        if ctry is None and parts:
            ctry = self.normalize_country(parts[-1])
        if parts and self.normalize_country(parts[-1]) == ctry:
            last = parts.pop()
            # A sub-national name used as the country ("arlington, virginia") stays as the region.
            if last != ctry and self._is_subdivision_member(ctry, last):
                parts.append(last)
        city = parts[0] if parts else None
        region = ", ".join(parts[1:]) or None
        return Birthplace(city, region, ctry)

    def _is_subdivision_member(self, country: str | None, name: str) -> bool:
        for sub in self.subdivisions.values():
            if sub["country"] == country:
                name = sub["aliases"].get(name, name)
                if name in sub["lookup"]:
                    return True
        return False

    def subdivision_zone(self, name: str, region: str | None) -> str | None:
        sub = self.subdivisions[name]
        region = normalize_text(region)
        if not region:
            return None
        state = normalize_text(region.split(",")[-1])
        state = sub["aliases"].get(state, state)
        reg = sub["lookup"].get(state)
        return f"{sub['country']}/{reg}" if reg else None

    def zone(self, l1: str, country: str | None, region: str | None = None) -> str | None:
        """Dialect zone for a speaker, or None when the configuration cannot place it."""
        country = normalize_text(country) or None
        if not country:
            return None
        table = self.l1_tables.get(normalize_text(l1))
        if table is None:
            return country if self.default_zone == "country" else None
        if table["zones"] == "country":
            sub = table["subdivide"].get(country)
            return self.subdivision_zone(sub, region) if sub else country
        return table["zones"].get(country)

    def short_name(self, l1: str, zone: str) -> str:
        table = self.l1_tables.get(normalize_text(l1)) or {}
        return (table.get("short") or {}).get(zone, zone)


# --------------------------------------------------------------------------- display

_UPPER = {"usa", "uk", "dc", "uae", "us"}


def pretty_words(text) -> str:
    """'buenos aires, argentina' -> 'Buenos Aires, Argentina'; keeps USA/UK upper case."""
    text = normalize_text(text)
    out = []
    for part in text.split(" "):
        out.append(part.upper() if part.strip(",") in _UPPER else part[:1].upper() + part[1:])
    return " ".join(out)


def pretty_zone(zone, geo: "Geography | None" = None, l1: str | None = None) -> str:
    if zone is None or (isinstance(zone, float) and math.isnan(zone)):
        return "(unplaced)"
    if geo is not None and l1 is not None:
        short = geo.short_name(l1, zone)
        if short != zone:
            return short
    if "/" in zone and zone.split("/", 1)[0].islower():
        country, region = zone.split("/", 1)
        return f"{pretty_words(country)} {pretty_words(region.replace('_', ' '))}"
    return pretty_words(zone) if zone.islower() else zone
