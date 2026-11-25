import pytest

from accent_id.labels import Geography, L1Aliases, normalize_sex, normalize_text


@pytest.fixture(scope="module")
def aliases(cfg):
    return L1Aliases.from_yaml(cfg["labels"]["aliases_file"])


@pytest.fixture(scope="module")
def geo(cfg):
    return Geography.from_yaml(cfg["labels"]["zones_file"])


def test_normalize_text():
    assert normalize_text("  Chinese   Mandarin ") == "chinese mandarin"
    assert normalize_text(None) == ""
    assert normalize_text(float("nan")) == ""


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Spanish", "spanish"),
        (" spanish ", "spanish"),
        ("Chinese Mandarin", "mandarin"),
        ("mandarin", "mandarin"),
        ("filipino", "tagalog"),
        ("vlaams", "dutch"),
        ("sinhalese", "sinhala"),
        ("dari", "dari"),  # related, not merged
        ("cantonese", "cantonese"),
    ],
)
def test_l1_aliases(aliases, raw, expected):
    assert aliases.normalize(raw) == expected


def test_l1_exclude(aliases):
    assert aliases.is_excluded("Synthesized")
    assert not aliases.is_excluded("spanish")


def test_l1_alias_conflict(tmp_path):
    p = tmp_path / "a.yaml"
    p.write_text("merges:\n  a: [x]\n  b: [x]\n")
    with pytest.raises(ValueError):
        L1Aliases.from_yaml(p)


@pytest.mark.parametrize("raw,expected", [("male", "male"), ("Female", "female"), ("famale", "female"), ("", None), ("x", None)])
def test_sex(raw, expected):
    assert normalize_sex(raw) == expected


def test_birthplace_us(geo):
    bp = geo.parse_birthplace("pittsburgh, pennsylvania, usa", "usa")
    assert (bp.city, bp.region, bp.country) == ("pittsburgh", "pennsylvania", "usa")


def test_birthplace_state_given_as_country(geo):
    # english418 in the archive: country "virginia", no "usa" in the birthplace
    bp = geo.parse_birthplace("arlington, virginia", "virginia")
    assert (bp.city, bp.region, bp.country) == ("arlington", "virginia", "usa")


def test_birthplace_country_missing(geo):
    bp = geo.parse_birthplace("vientiane, laos, ", "")
    assert (bp.city, bp.region, bp.country) == ("vientiane", None, "laos")


def test_birthplace_country_alias(geo):
    assert geo.parse_birthplace("sarajevo, bosnia", "bosnia").country == "bosnia and herzegovina"
    assert geo.parse_birthplace("edinburgh, scotland, uk", "uk").region == "scotland"


def test_spanish_zones(geo):
    assert geo.zone("spanish", "argentina") == "Rioplatense"
    assert geo.zone("spanish", "uruguay") == "Rioplatense"
    assert geo.zone("spanish", "bolivia") == "Andean"
    assert geo.zone("spanish", "el salvador") == "Mexican/Central American"
    assert geo.zone("spanish", "spain") == "Peninsular"
    assert geo.zone("spanish", "usa") is None  # not in the table: unplaced
    assert geo.zone("spanish", None) is None


def test_english_zones(geo):
    assert geo.zone("english", "usa", "georgia") == "usa/south"
    assert geo.zone("english", "usa", "dc") == "usa/mid_atlantic"
    assert geo.zone("english", "usa", "va") == "usa/south"
    assert geo.zone("english", "usa", None) is None
    assert geo.zone("english", "uk", "scotland") == "uk"
    assert geo.zone("english", "australia") == "australia"


def test_default_zone_is_country(geo):
    assert geo.zone("french", "canada") == "canada"


def test_zone_tables_reject_duplicates(tmp_path):
    p = tmp_path / "z.yaml"
    p.write_text("l1:\n  spanish:\n    zones:\n      A: [chile]\n      B: [chile]\n")
    with pytest.raises(ValueError):
        Geography.from_yaml(p)
