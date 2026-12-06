"""Price-column ban (decision 8): no Cardmarket field and no TCGplayer field
other than the target may reach a model, checked on matrices built through
the real training code path."""

import re

import numpy as np
import pandas as pd
import pytest

import features as F

BANNED = re.compile(r"price|cardmarket|low|mid|high|market|trend|avg", re.I)
# Engineered columns that are allowed to be derived from the target: the
# out-of-fold target encodings (tested separately in test_features.py).
WHITELIST = {"te_species", "te_set", "te_illustrator"}


def _source_columns(fb: F.FeatureBuilder) -> list[str]:
    return fb.num + fb.cat


def _check_matrix(fb: F.FeatureBuilder, X: pd.DataFrame, frame: pd.DataFrame):
    sources = _source_columns(fb)
    banned = [c for c in sources if BANNED.search(c) and c not in WHITELIST]
    assert not banned, f"banned source columns: {banned}"
    # Every matrix column must trace back to a whitelisted source column, so a
    # one-hot level name (e.g. a type called 'Yellow') cannot hide a raw field.
    allowed_exact = set(fb.num) | {f"{c}_isna" for c in fb.na_cols} | {f"pca_{i}" for i in range(fb.pca_k)}
    for col in X.columns:
        assert col in allowed_exact or any(col.startswith(f"{c}_") for c in fb.cat), col
    # No column may simply be the target in disguise.
    y = frame["log_price"].to_numpy()
    for col in X.columns:
        v = X[col].to_numpy(dtype=float)
        if np.ptp(v) > 0:
            assert abs(np.corrcoef(v, y)[0, 1]) < 0.99, f"{col} ~ target"


def test_groups_declare_no_banned_columns():
    for name, g in F.ALL_GROUPS.items():
        for c in g["cat"] + g["num"]:
            assert c not in ("price", "log_price"), (name, c)
            assert not BANNED.search(c) or c in WHITELIST, (name, c)


def test_dataset_has_no_price_like_columns(raw_printings):
    from build_dataset_v2 import ALL_COLUMNS, TARGET_COLUMNS
    assert list(raw_printings.columns) == ALL_COLUMNS
    banned = [c for c in raw_printings.columns if c not in TARGET_COLUMNS and BANNED.search(c)]
    assert not banned


@pytest.mark.parametrize("groups", [
    "tabular_no_set",  # the chosen feature set (train_v2 TABULAR_OPTIONS)
    "all_tabular",
    "midterm",
    "all_with_images",
])
def test_training_matrix_has_no_price_columns(small_id, groups):
    import train_v2
    tr, dv = small_id
    group_list = {"tabular_no_set": train_v2.TABULAR_OPTIONS["no_set_illustrator"],
                  "all_tabular": train_v2.TABULAR_OPTIONS["all_tabular"],
                  "midterm": ["midterm"],
                  "all_with_images": train_v2.TABULAR_GROUPS + train_v2.IMAGE_GROUPS}[groups]
    fb = F.FeatureBuilder(group_list, pca_k=8)
    Xtr, Xdv = fb.fit_transform(tr), fb.transform(dv)
    _check_matrix(fb, Xtr, tr)
    _check_matrix(fb, Xdv, dv)


def test_builder_never_reads_price_columns(small_id):
    """Scrambling price/log_price on the input frame must leave the dev matrix
    untouched except through the documented target encodings."""
    tr, dv = small_id
    groups = [g for g in F.TABULAR_GROUPS if g not in ("species", "set_illustrator")]
    fb = F.FeatureBuilder(groups)
    fb.fit(tr)
    X1 = fb.transform(dv)
    dv2 = dv.assign(price=-1.0, log_price=99.0)
    X2 = fb.transform(dv2)
    pd.testing.assert_frame_equal(X1, X2)
    # And for the train side: target-free groups do not depend on train labels.
    fb2 = F.FeatureBuilder(groups)
    Xa = fb2.fit_transform(tr)
    Xb = F.FeatureBuilder(groups).fit_transform(tr.assign(log_price=np.random.default_rng(0).normal(size=len(tr))))
    pd.testing.assert_frame_equal(Xa, Xb)


def test_midterm_design_has_no_price_columns(cards):
    import train
    df = train.base_features(cards)
    tr, dv = df[df.split_id == "train"], df[df.split_id == "dev"]
    Xtr, (Xdv,) = train.design(tr, [dv], train.CAT_COLS + train.XGB_EXTRA_CAT,
                               train.NUM_COLS + train.XGB_EXTRA_NUM, te_cols=("illustrator", "set_id"))
    sources = train.CAT_COLS + train.XGB_EXTRA_CAT + train.NUM_COLS + train.XGB_EXTRA_NUM
    assert not [c for c in sources if BANNED.search(c) and c not in WHITELIST]
    assert list(Xtr.columns) == list(Xdv.columns)


def test_no_tcgplayer_derived_counts():
    """n_printings_of_card counted priced TCGplayer printings (a listing
    artifact, decision 8); it must not come back as a column or a feature."""
    from build_dataset_v2 import ALL_COLUMNS
    assert "n_printings_of_card" not in ALL_COLUMNS
    for g in F.ALL_GROUPS.values():
        assert "n_printings_of_card" not in g["cat"] + g["num"]


def test_reprint_count_asof_never_counts_later_sets(raw_printings):
    cards = raw_printings.drop_duplicates("card_id").copy()
    cards["release_date"] = pd.to_datetime(cards["release_date"])
    sample = cards.sample(400, random_state=0)
    for r in sample.itertuples():
        same = cards[(cards.name_key == r.name_key) & (cards.release_date <= r.release_date)]
        assert r.reprint_count_asof == len(same), r.card_id
    # The model groups use the as-of count; only the midterm group keeps the old one.
    for name, g in F.GROUPS.items():
        assert "log_reprint" not in g["num"], name
