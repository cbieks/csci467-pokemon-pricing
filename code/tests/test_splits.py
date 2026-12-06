"""Split leakage (decisions 3, 10, 11)."""

import pandas as pd
import pytest

from build_dataset_v2 import OOD_CUTOFF, TIME_DEV_START


def test_split_id_name_grouped(raw_printings):
    sides = raw_printings.groupby("name")["split_id"].nunique()
    assert sides.max() == 1, f"names on several split_id sides: {sides[sides > 1].index[:10].tolist()}"


def test_midterm_split_id_name_grouped(cards):
    assert cards.groupby("name")["split_id"].nunique().max() == 1


@pytest.mark.parametrize("col", ["split_id", "split_ood", "split_time"])
def test_printings_of_card_share_split(raw_printings, col):
    assert raw_printings.groupby("card_id")[col].nunique().max() == 1


@pytest.mark.parametrize("col", ["split_ood", "split_time"])
def test_sets_are_not_split(raw_printings, col):
    # Date-based splits must keep a whole set on one side.
    assert raw_printings.groupby("set_id")[col].nunique().max() == 1


def test_split_values(raw_printings):
    assert set(raw_printings.split_id) == {"train", "dev", "test"}
    assert set(raw_printings.split_ood) == {"train", "test"}
    assert set(raw_printings.split_time) == {"train", "dev", "test"}


def test_split_time_ordered_by_release_date(raw_printings):
    d = pd.to_datetime(raw_printings["release_date"])
    s = raw_printings["split_time"]
    assert d[s == "train"].max() < TIME_DEV_START <= d[s == "dev"].min()
    assert d[s == "dev"].max() < OOD_CUTOFF <= d[s == "test"].min()


def test_ood_split_by_cutoff(raw_printings):
    d = pd.to_datetime(raw_printings["release_date"])
    assert ((d >= OOD_CUTOFF) == (raw_printings.split_ood == "test")).all()
    # The temporal test set is the OOD test set, row for row.
    assert ((raw_printings.split_time == "test") == (raw_printings.split_ood == "test")).all()


def test_ood_sets_absent_from_date_based_training(raw_printings):
    """OOD-test sets must not appear in any training or tuning split of the
    date-based protocol. split_id is the in-distribution split and by design
    (midterm protocol) mixes OOD-period cards into its train side, which is why
    predict.py's ID-trained model must never be used to score OOD test."""
    ood_sets = set(raw_printings.loc[raw_printings.split_ood == "test", "set_id"])
    assert ood_sets
    for col, vals in [("split_ood", ["train"]), ("split_time", ["train", "dev"])]:
        seen = set(raw_printings.loc[raw_printings[col].isin(vals), "set_id"])
        assert not ood_sets & seen, f"OOD sets in {col} {vals}: {sorted(ood_sets & seen)[:5]}"


def test_split_id_matches_midterm(raw_printings, cards):
    """v2 split_id reuses the midterm name assignment, so ID numbers stay comparable."""
    mid = cards.groupby("name")["split_id"].first()
    v2 = raw_printings.groupby("name")["split_id"].first()
    common = mid.index.intersection(v2.index)
    assert (mid[common] == v2[common]).all()


def test_test_rows_guarded():
    import train_v2
    df = pd.DataFrame({"split_id": ["train", "test"]})
    assert train_v2.ALLOW_TEST is False
    with pytest.raises(RuntimeError):
        train_v2.select(df, "split_id", "test")


# Inherited from the midterm split (kept so the midterm numbers reproduce):
# these card names are spelled two ways in TCGdex and the two spellings landed
# on different split_id sides (15 ID-dev rows). Nothing else may join them.
KNOWN_SPELLING_IMPURITY = {"moomoo milk", "nidoran♂", "rocket's mewtwo"}


def test_split_id_spelling_variants_known(raw_printings):
    from build_dataset_v2 import name_key
    assert (raw_printings["name"].map(name_key) == raw_printings["name_key"]).all()
    # Case-folded EX/ex pairs are different cards; compare case-sensitive keys.
    key = raw_printings["name"].map(name_key) + "|" + raw_printings["name"].str.contains(r"\bEX\b").astype(str)
    sides = raw_printings.groupby(key)["split_id"].nunique()
    impure = {k.split("|")[0] for k in sides[sides > 1].index}
    assert impure == KNOWN_SPELLING_IMPURITY, impure
