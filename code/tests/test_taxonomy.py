import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import taxonomy as t  # noqa: E402

# Every label observed in cards.csv (26) plus raw-JSON-only labels, with expected
# (canonical, tier). Keeping the full list here means a remap is a deliberate test edit.
OBSERVED = {
    "Common": ("Common", 0),
    "Uncommon": ("Uncommon", 1),
    "Rare": ("Rare", 2),
    "Promo": ("Promo", 2),
    "None": ("None", 2),
    "Holo Rare": ("Holo Rare", 3),
    "Rare Holo": ("Holo Rare", 3),
    "Classic Collection": ("Classic Collection", 3),
    "Double rare": ("Double Rare", 4),
    "Holo Rare V": ("Holo Rare V", 4),
    "Rare Holo LV.X": ("Holo Rare LV.X", 4),
    "Rare PRIME": ("Rare Prime", 4),
    "Radiant Rare": ("Radiant Rare", 4),
    "Holo Rare VMAX": ("Holo Rare VMAX", 5),
    "Holo Rare VSTAR": ("Holo Rare VSTAR", 5),
    "Amazing Rare": ("Amazing Rare", 5),
    "ACE SPEC Rare": ("ACE SPEC Rare", 5),
    "LEGEND": ("Legend", 5),
    "Shiny rare": ("Shiny Rare", 5),
    "Ultra Rare": ("Ultra Rare", 6),
    "Illustration rare": ("Illustration Rare", 6),
    "Secret Rare": ("Secret Rare", 7),
    "Shiny Ultra Rare": ("Shiny Ultra Rare", 7),
    "Special illustration rare": ("Special Illustration Rare", 8),
    "Hyper rare": ("Hyper Rare", 9),
    "Mega Hyper Rare": ("Mega Hyper Rare", 10),
    "Black White Rare": ("Black White Rare", 10),
    # raw-JSON-only
    "Shiny rare V": ("Shiny Rare V", 6),
    "Shiny rare VMAX": ("Shiny Rare VMAX", 7),
    "Full Art Trainer": ("Full Art Trainer", 6),
    "Pikachu Rare": ("Pikachu Rare", 6),
    "Futuristic Rare": ("Futuristic Rare", 8),
}


@pytest.mark.parametrize("label,expected", OBSERVED.items())
def test_canonical_and_tier(label, expected):
    assert t.canonical_rarity(label) == expected[0]
    assert t.rarity_tier(label) == expected[1]


def test_every_canonical_has_tier():
    assert set(t._CANONICAL.values()) == set(t.TIER)
    assert min(t.TIER.values()) == 0 and t.MAX_TIER == 10


def test_casing_whitespace_and_missing():
    assert t.canonical_rarity("  illustration RARE ") == "Illustration Rare"
    assert t.canonical_rarity(None) == "None"
    assert t.canonical_rarity(float("nan")) == "None"
    assert t.canonical_rarity("") == "None"


def test_unknown_label_raises():
    with pytest.raises(ValueError):
        t.canonical_rarity("Mythic Rare")


def test_tier_order_sanity():
    order = ["Common", "Uncommon", "Rare", "Holo Rare", "Double rare", "Ultra Rare",
             "Secret Rare", "Special illustration rare", "Hyper rare", "Mega Hyper Rare"]
    tiers = [t.rarity_tier(x) for x in order]
    assert tiers == sorted(tiers)


FLAG_KEYS = {"is_foil", "is_full_art_rule", "is_special_illustration", "is_secret",
             "is_shiny", "is_gold_hyper", "is_ace_spec", "is_promo"}


@pytest.mark.parametrize("label", OBSERVED)
def test_flags_shape_for_every_label(label):
    f = t.rarity_flags(label, "none", 10, 100, "Pokemon", "none")
    assert set(f) == FLAG_KEYS
    assert all(v in (0, 1) for v in f.values())


def test_foil():
    assert t.rarity_flags("Common")["is_foil"] == 0
    assert t.rarity_flags("Rare")["is_foil"] == 0
    assert t.rarity_flags("Rare Holo")["is_foil"] == 1
    assert t.rarity_flags("Double rare")["is_foil"] == 1


def test_secret_by_number_and_label():
    assert t.rarity_flags("Rare", number=120, set_official=100)["is_secret"] == 1
    assert t.rarity_flags("Rare", number=100, set_official=100)["is_secret"] == 0
    assert t.rarity_flags("Secret Rare", number=50, set_official=100)["is_secret"] == 1
    # Letter-numbered cards (TG01, SV1) parse to NaN and must not crash.
    assert t.rarity_flags("Ultra Rare", number=math.nan, set_official=30)["is_secret"] == 0


def test_full_art_rules():
    sv = dict(number=200, set_official=190, category="Pokemon", trainer_type="none", series="sv")
    assert t.rarity_flags("Ultra Rare", **sv)["is_full_art_rule"] == 1
    assert t.rarity_flags("Double rare", **sv)["is_full_art_rule"] == 0
    assert t.rarity_flags("Illustration rare", **sv)["is_full_art_rule"] == 1
    assert t.rarity_flags("Ultra Rare", number=180, set_official=202, series="swsh")["is_full_art_rule"] == 1
    # SM: regular GX mid-set vs full-art GX at the end of the main set.
    assert t.rarity_flags("Ultra Rare", number=66, set_official=149, series="sm")["is_full_art_rule"] == 0
    assert t.rarity_flags("Ultra Rare", number=143, set_official=149, series="sm")["is_full_art_rule"] == 1
    # Gold item secret is gold, not full art; rainbow Pokemon secret is full art.
    item = t.rarity_flags("Secret Rare", "none", 160, 149, "Trainer", "Item", series="sm")
    assert item["is_full_art_rule"] == 0 and item["is_gold_hyper"] == 1
    sup = t.rarity_flags("Secret Rare", "none", 160, 149, "Trainer", "Supporter", series="sm")
    assert sup["is_full_art_rule"] == 1 and sup["is_gold_hyper"] == 0
    mon = t.rarity_flags("Secret Rare", "GX", 160, 149, "Pokemon", "none", series="sm")
    assert mon["is_full_art_rule"] == 1 and mon["is_gold_hyper"] == 0


def test_special_flags():
    assert t.rarity_flags("Special illustration rare")["is_special_illustration"] == 1
    assert t.rarity_flags("Hyper rare")["is_gold_hyper"] == 1
    assert t.rarity_flags("Mega Hyper Rare")["is_gold_hyper"] == 1
    assert t.rarity_flags("Shiny rare")["is_shiny"] == 1
    assert t.rarity_flags("Shiny Ultra Rare")["is_shiny"] == 1
    assert t.rarity_flags("Rare", name="Shining Charizard")["is_shiny"] == 1
    assert t.rarity_flags("ACE SPEC Rare")["is_ace_spec"] == 1
    assert t.rarity_flags("Uncommon", name="Computer Search", series="bw")["is_ace_spec"] == 1
    # Base Set Computer Search was an ordinary trainer.
    assert t.rarity_flags("Rare", name="Computer Search", series="base")["is_ace_spec"] == 0
    assert t.rarity_flags("Promo")["is_promo"] == 1
    assert t.rarity_flags("None", series="mc")["is_promo"] == 1
    assert t.rarity_flags("None", series="tk")["is_promo"] == 0


@pytest.mark.parametrize("suffix,name,rarity,kw,expected", [
    ("none", "Pikachu", "Common", {}, "none"),
    ("ex", "Charizard ex", "Double rare", {"series": "sv"}, "ex_sv"),
    ("EX", "Beedrill ex", "Double rare", {"series": "me"}, "ex_sv"),  # TCGdex case error
    ("ex", "Mewtwo ex", "Rare", {"series": "ex"}, "ex_old"),
    ("none", "Kyogre ex", "Common", {"series": "pop"}, "ex_old"),
    ("ex", "Latias ex", "Rare", {"series": "tk", "release_year": 2004}, "ex_old"),
    ("EX", "Venusaur EX", "Ultra Rare", {"series": "xy"}, "EX_bw_xy"),
    ("ex", "Pikachu ex", "Double rare", {}, "ex_sv"),  # no era info: SV-only label decides
    ("ex", "Mewtwo ex", "Rare", {}, "ex_old"),
    ("EX", "M Charizard EX", "Ultra Rare", {"series": "xy"}, "Mega"),
    ("ex", "Mega Gardevoir ex", "Mega Hyper Rare", {"series": "me"}, "Mega"),
    ("none", "Meganium", "Rare", {}, "none"),
    ("GX", "Tauros GX", "Ultra Rare", {}, "GX"),
    ("none", "Tauros GX", "Secret Rare", {}, "GX"),
    ("TAG TEAM-GX", "Mega Sableye & Tyranitar GX", "Ultra Rare", {}, "TAG_TEAM"),
    ("none", "Pikachu & Zekrom GX", "Secret Rare", {}, "TAG_TEAM"),
    ("V", "Zacian V", "Holo Rare V", {}, "V"),
    ("V", "Pikachu V-UNION", "Promo", {}, "V"),
    ("none", "Snorlax VMAX", "Holo Rare VMAX", {}, "VMAX"),
    ("V", "Origin Forme Palkia VSTAR", "Holo Rare VSTAR", {}, "VSTAR"),
    ("none", "Empoleon", "Rare Holo LV.X", {}, "LV.X"),
    ("SP", "Dialga G LV.X", "Rare Holo LV.X", {}, "LV.X"),
    ("none", "Typhlosion", "Rare PRIME", {}, "Prime"),
    ("none", "Primeape", "Uncommon", {}, "none"),
    ("Legend", "Ho-Oh LEGEND", "LEGEND", {}, "LEGEND"),
    ("none", "Radiant Greninja", "Radiant Rare", {}, "Radiant"),
    ("none", "Delphox BREAK", "Rare", {}, "BREAK"),
    ("none", "Entei ☆", "Rare", {}, "GoldStar"),
    ("none", "Groudon Star", "Rare", {}, "GoldStar"),
    ("none", "Shining Gyarados", "Rare", {}, "other"),
    ("SP", "Palkia G", "Holo Rare", {}, "other"),
    ("none", "Pikachu δ", "Common", {}, "other"),
    ("none", "Mega Signal", "Uncommon", {"category": "Trainer"}, "none"),
])
def test_mechanic_family(suffix, name, rarity, kw, expected):
    fam = t.mechanic_family(suffix, name, rarity, **kw)
    assert fam == expected
    assert fam in t.MECHANIC_FAMILIES
