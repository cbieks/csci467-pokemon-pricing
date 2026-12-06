"""Rarity taxonomy (decision 4): canonical label, ordinal tier, attribute flags, mechanic family.

Pure functions, no I/O, so build/feature code and tests can import them freely.

TCGdex rarity labels mean different things in different eras, so the raw string alone is a
poor feature: "Ultra Rare" is a regular GX in Sun & Moon but a full-art ex in Scarlet & Violet;
"Holo Rare" and "Rare Holo" are the same thing spelled two ways. This module turns the label
(plus a few printed fields) into structure the models can share across eras.

Canonical label and tier (tier ~ pull rarity, NOT price; the model learns price):

    raw TCGdex label            canonical                  tier  meaning
    --------------------------  -------------------------  ----  -----------------------------------------
    Common                      Common                       0
    Uncommon                    Uncommon                     1
    Rare                        Rare                         2   non-holo rare (pre-2003 sets: incl. some holos)
    Promo                       Promo                        2   unranked; is_promo carries the signal
    None                        None                         2   unranked (McDonald's, trainer kits, misc)
    Holo Rare / Rare Holo       Holo Rare                    3   holo in the rare slot
    Classic Collection          Classic Collection           3   Celebrations reprints of classic holos
    Double rare                 Double Rare                  4   SV/ME regular (non-full-art) ex
    Holo Rare V                 Holo Rare V                  4   SWSH regular V
    Rare Holo LV.X              Holo Rare LV.X               4   DP/Pt LV.X level-up
    Rare PRIME                  Rare Prime                   4   HGSS Prime
    Radiant Rare                Radiant Rare                 4   SWSH Radiant (shiny, one per deck)
    Holo Rare VMAX              Holo Rare VMAX               5   SWSH regular VMAX
    Holo Rare VSTAR             Holo Rare VSTAR              5   SWSH regular VSTAR
    Amazing Rare                Amazing Rare                 5   SWSH rainbow-energy-background
    ACE SPEC Rare               ACE SPEC Rare                5   SV ACE SPEC (one per deck)
    LEGEND                      Legend                       5   HGSS two-card LEGEND
    Shiny rare                  Shiny Rare                   5   shiny-vault regular Pokemon (SM/SWSH/SV)
    Ultra Rare                  Ultra Rare                   6   pre-SV: EX/GX/V full arts & regular GX/EX;
                                                                 SV/ME: full-art ex / supporter
    Illustration rare           Illustration Rare            6   SV/ME full-art regular Pokemon
    Secret Rare                 Secret Rare                  7   pre-SV, number > set size (rainbow/gold/FA)
    Shiny Ultra Rare            Shiny Ultra Rare             7   SV shiny full-art ex
    Special illustration rare   Special Illustration Rare    8   SV/ME full-art ex/supporter scene art
    Hyper rare                  Hyper Rare                   9   SV/ME gold
    Mega Hyper Rare             Mega Hyper Rare             10   ME gold Mega ex (~1 in 1000+ packs)
    Black White Rare            Black White Rare            10   Black Bolt / White Flare chase (~1 in 150+)
    -- raw-JSON-only labels (no priced printing in the snapshot) --
    Shiny rare V                Shiny Rare V                 6   SWSH Shining Fates shiny-vault full-art V
    Full Art Trainer            Full Art Trainer             6   SWSH Trainer Gallery full-art supporter
    Pikachu Rare                Pikachu Rare                 6   30th-anniversary Pikachu slot
    Shiny rare VMAX             Shiny Rare VMAX              7   SWSH Shining Fates shiny VMAX
    Futuristic Rare             Futuristic Rare              8   30th-anniversary Mew/Mewtwo ex chase

Mechanic families (mechanic_family): none, ex_old (2003-07 ex), EX_bw_xy (2011-16 EX),
ex_sv (2023+ ex), Mega (XY "M ... EX" and ME "Mega ... ex"), GX, TAG_TEAM, V, VMAX, VSTAR,
LV.X, Prime, LEGEND, Radiant, BREAK, GoldStar (ex-era Star / "☆"), other (Shining, Pt SP
G/GL/FB/C/E4, delta species).
"""

from __future__ import annotations

import math
import re

# Keyed by lowercased raw label so casing drift in TCGdex ("Illustration rare" vs
# "Illustration Rare") does not create a new category.
_CANONICAL: dict[str, str] = {
    "common": "Common",
    "uncommon": "Uncommon",
    "rare": "Rare",
    "promo": "Promo",
    "none": "None",
    "holo rare": "Holo Rare",
    "rare holo": "Holo Rare",
    "classic collection": "Classic Collection",
    "double rare": "Double Rare",
    "holo rare v": "Holo Rare V",
    "rare holo v": "Holo Rare V",
    "rare holo lv.x": "Holo Rare LV.X",
    "holo rare lv.x": "Holo Rare LV.X",
    "rare prime": "Rare Prime",
    "radiant rare": "Radiant Rare",
    "holo rare vmax": "Holo Rare VMAX",
    "rare holo vmax": "Holo Rare VMAX",
    "holo rare vstar": "Holo Rare VSTAR",
    "rare holo vstar": "Holo Rare VSTAR",
    "amazing rare": "Amazing Rare",
    "ace spec rare": "ACE SPEC Rare",
    "legend": "Legend",
    "shiny rare": "Shiny Rare",
    "ultra rare": "Ultra Rare",
    "illustration rare": "Illustration Rare",
    "secret rare": "Secret Rare",
    "shiny ultra rare": "Shiny Ultra Rare",
    "special illustration rare": "Special Illustration Rare",
    "hyper rare": "Hyper Rare",
    "mega hyper rare": "Mega Hyper Rare",
    "black white rare": "Black White Rare",
    # Present in raw JSON but unpriced in the 2026-11-02 snapshot; mapped so the
    # per-printing build never trips on them.
    "shiny rare v": "Shiny Rare V",
    "shiny rare vmax": "Shiny Rare VMAX",
    "full art trainer": "Full Art Trainer",
    "pikachu rare": "Pikachu Rare",
    "futuristic rare": "Futuristic Rare",
}

TIER: dict[str, int] = {
    "Common": 0,
    "Uncommon": 1,
    "Rare": 2,
    "Promo": 2,
    "None": 2,
    "Holo Rare": 3,
    "Classic Collection": 3,
    "Double Rare": 4,
    "Holo Rare V": 4,
    "Holo Rare LV.X": 4,
    "Rare Prime": 4,
    "Radiant Rare": 4,
    "Holo Rare VMAX": 5,
    "Holo Rare VSTAR": 5,
    "Amazing Rare": 5,
    "ACE SPEC Rare": 5,
    "Legend": 5,
    "Shiny Rare": 5,
    "Ultra Rare": 6,
    "Illustration Rare": 6,
    "Shiny Rare V": 6,
    "Full Art Trainer": 6,
    "Pikachu Rare": 6,
    "Shiny Rare VMAX": 7,
    "Secret Rare": 7,
    "Shiny Ultra Rare": 7,
    "Special Illustration Rare": 8,
    "Futuristic Rare": 8,
    "Hyper Rare": 9,
    "Mega Hyper Rare": 10,
    "Black White Rare": 10,
}
MAX_TIER = max(TIER.values())

# Labels without a holo treatment. Promo/None are mixed, so they get 0 here and the
# printing (holofoil vs normal) column carries foil-ness for them.
_NON_FOIL = {"Common", "Uncommon", "Rare", "Promo", "None"}

# Labels that are always full-art by definition.
_FULL_ART_LABELS = {
    "Illustration Rare",
    "Special Illustration Rare",
    "Shiny Ultra Rare",
    "Hyper Rare",
    "Mega Hyper Rare",
    "Black White Rare",
    "Shiny Rare V",
    "Shiny Rare VMAX",
    "Full Art Trainer",
    "Futuristic Rare",
}

_SV_ERA_SERIES = {"sv", "me"}
# In these series "Ultra Rare" means full art (regular V/ex have their own label).
_ULTRA_IS_FULL_ART_SERIES = {"sv", "me", "swsh"}
# SM/XY/BW put full arts at the end of the main set rather than as secrets. On cards.csv,
# the first copy of a duplicated Ultra Rare name never exceeds 0.89 of the set size in
# SM/XY and the full-art copy is never below 0.877, so 0.87 splits them with few errors.
_FULL_ART_RATIO = 0.87

# BW-era ACE SPECs predate the "ACE SPEC Rare" label; they were printed as Uncommon/Rare.
_BW_ACE_SPEC_NAMES = {
    "computer search", "crystal edge", "crystal wall", "dowsing machine", "g booster",
    "g scope", "gold potion", "life dew", "master ball", "rock guard", "scoop up cyclone",
    "scramble switch", "victory piece",
}

_GOLD_CATEGORIES = {"Trainer", "Energy"}


def _is_missing(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x)) or (isinstance(x, str) and x.strip() == "")


def canonical_rarity(label) -> str:
    """Merge spelling variants and normalise casing. Unknown labels raise, so a new TCGdex
    label fails loudly instead of silently becoming its own tier."""
    if _is_missing(label):
        return "None"
    key = str(label).strip().lower()
    if key not in _CANONICAL:
        raise ValueError(f"unknown rarity label: {label!r} (add it to taxonomy._CANONICAL)")
    return _CANONICAL[key]


def rarity_tier(label) -> int:
    """Ordinal pull-rarity tier, 0 (Common) .. MAX_TIER. See module docstring table."""
    return TIER[canonical_rarity(label)]


def _num(x):
    if _is_missing(x):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def rarity_flags(label, suffix=None, number=None, set_official=None, category=None,
                 trainer_type=None, *, name=None, series=None) -> dict[str, int]:
    """0/1 attribute flags derived from the printed rarity and number.

    Heuristics (documented because they are rules, not ground truth):
    - is_secret: collector number above the printed set size, or the "Secret Rare" label.
    - is_full_art_rule: always-full-art labels; "Ultra Rare" in SV/ME/SWSH; in older eras
      "Ultra Rare" only when secret or in the last 13% of the set (where SM/XY/BW put full
      arts); "Secret Rare" except gold Trainer/Energy, which are gold not full-art.
    - is_gold_hyper: Hyper/Mega Hyper Rare, plus pre-SV secret Trainer/Energy (printed gold).
      Gold secret Pokemon (e.g. gold VSTARs) are indistinguishable from rainbow here; CLIP
      features are meant to pick those up (decision 5).
    - is_ace_spec: the SV label, or a BW-era ACE SPEC name when series == "bw".
    """
    canon = canonical_rarity(label)
    num, off = _num(number), _num(set_official)
    is_secret = int((num is not None and off is not None and off > 0 and num > off)
                    or canon == "Secret Rare")
    ratio = num / off if (num is not None and off) else None
    ser = None if _is_missing(series) else str(series).strip().lower()
    is_gold_category = (not _is_missing(category)) and category in _GOLD_CATEGORIES
    # Supporters were printed full-art (not gold) as secrets, so treat them like Pokemon.
    is_gold_trainer = is_gold_category and trainer_type != "Supporter"

    if canon in _FULL_ART_LABELS:
        full_art = 1
    elif canon == "Ultra Rare":
        if ser in _ULTRA_IS_FULL_ART_SERIES:
            full_art = 1
        else:
            full_art = int(bool(is_secret) or (ratio is not None and ratio > _FULL_ART_RATIO))
    elif canon == "Secret Rare":
        full_art = int(not is_gold_trainer)
    else:
        full_art = 0

    gold = int(canon in {"Hyper Rare", "Mega Hyper Rare"}
               or (canon == "Secret Rare" and is_gold_trainer))

    nm = "" if _is_missing(name) else str(name).strip()
    shiny = int(canon in {"Shiny Rare", "Shiny Ultra Rare", "Shiny Rare V", "Shiny Rare VMAX",
                         "Radiant Rare"}
                or nm.startswith("Shining "))

    ace = int(canon == "ACE SPEC Rare"
              or (ser == "bw" and nm.lower() in _BW_ACE_SPEC_NAMES))

    return {
        "is_foil": int(canon not in _NON_FOIL),
        "is_full_art_rule": full_art,
        "is_special_illustration": int(canon == "Special Illustration Rare"),
        "is_secret": is_secret,
        "is_shiny": shiny,
        "is_gold_hyper": gold,
        "is_ace_spec": ace,
        "is_promo": int(canon == "Promo" or ser == "mc"),
    }


MECHANIC_FAMILIES = (
    "none", "ex_old", "EX_bw_xy", "ex_sv", "Mega", "GX", "TAG_TEAM", "V", "VMAX", "VSTAR",
    "LV.X", "Prime", "LEGEND", "Radiant", "BREAK", "GoldStar", "other",
)

_PT_SP_TAGS = re.compile(r"\s(G|GL|FB|C|E4|4)(\s+LV\.X)?$")


def _ex_era(suffix: str, series, release_year, canon: str) -> str:
    """Lowercase "ex" was used 2003-07 and again from 2023; uppercase "EX" 2011-16.
    TCGdex sometimes mislabels the suffix case (ME cards tagged "EX"), so series/year win."""
    ser = None if _is_missing(series) else str(series).strip().lower()
    if ser in _SV_ERA_SERIES:
        return "ex_sv"
    if ser in {"bw", "xy"}:
        return "EX_bw_xy"
    if ser is not None and ser in {"ex", "pop"}:
        return "ex_old"
    yr = _num(release_year)
    if yr is not None:
        if yr >= 2023:
            return "ex_sv"
        if 2011 <= yr <= 2017:
            return "EX_bw_xy"
        return "ex_old"
    if suffix == "EX":
        return "EX_bw_xy"
    # Without era info, SV-only rarity labels are the best hint.
    if canon in {"Double Rare", "Illustration Rare", "Special Illustration Rare", "Hyper Rare",
                 "Mega Hyper Rare", "Shiny Ultra Rare", "Black White Rare", "Ultra Rare"}:
        return "ex_sv"
    return "ex_old"


def mechanic_family(suffix, name, rarity=None, *, series=None, release_year=None,
                    category=None) -> str:
    """Single game-mechanic family for a card. Precedence matters for overlaps:
    TAG TEAM > VMAX > VSTAR > V > GX > LV.X > LEGEND > Prime > Radiant > BREAK > Mega > ex/EX.
    Mega beats ex so XY "M Charizard EX" and ME "Mega Gardevoir ex" share a level."""
    if not _is_missing(category) and category != "Pokemon":
        return "none"
    sfx = "" if _is_missing(suffix) else str(suffix).strip()
    if sfx.lower() == "none":
        sfx = ""
    nm = "" if _is_missing(name) else str(name).strip()
    canon = canonical_rarity(rarity)

    if sfx == "TAG TEAM-GX" or ("&" in nm and nm.endswith(" GX")):
        return "TAG_TEAM"
    if nm.endswith(" VMAX"):
        return "VMAX"
    if nm.endswith(" VSTAR"):
        return "VSTAR"
    if sfx == "V" or nm.endswith(" V") or nm.endswith(" V-UNION"):
        return "V"
    if sfx == "GX" or nm.endswith(" GX") or nm.endswith("-GX"):
        return "GX"
    if canon == "Holo Rare LV.X" or "LV.X" in nm:
        return "LV.X"
    if canon == "Legend" or sfx == "Legend" or nm.endswith(" LEGEND"):
        return "LEGEND"
    if canon == "Rare Prime" or sfx == "Prime":
        return "Prime"
    if canon == "Radiant Rare" or nm.startswith("Radiant "):
        return "Radiant"
    if nm.endswith(" BREAK"):
        return "BREAK"
    is_ex = sfx in {"ex", "EX"} or nm.endswith(" ex") or nm.endswith(" EX")
    if is_ex and (nm.startswith("M ") or nm.startswith("Mega ")):
        return "Mega"
    if is_ex:
        return _ex_era(sfx, series, release_year, canon)
    if "☆" in nm or nm.endswith(" Star"):
        return "GoldStar"
    if nm.startswith("Shining ") or sfx == "SP" or _PT_SP_TAGS.search(nm) or "δ" in nm:
        return "other"
    return "none"
