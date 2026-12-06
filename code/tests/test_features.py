"""Out-of-fold encodings, train-only fitting, shapes/NaNs, unit conversions."""

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

import features as F

TE_COLS = ["te_species", "te_set", "te_illustrator"]
TE_GROUPS = ["species", "set_illustrator"]


# ---------- out-of-fold target encodings ----------

def test_name_folds_group_names(printings):
    folds = F.name_fold(printings["name_key"])
    for col in ("name", "name_key"):
        assert pd.Series(folds).groupby(printings[col].to_numpy()).nunique().max() == 1
    assert set(folds) == set(range(F.N_FOLDS))
    # Spelling variants of one card share a fold.
    from build_dataset_v2 import name_key
    assert name_key("Moo-Moo Milk") == name_key("Moomoo Milk")
    assert name_key("Nidoran♂") == name_key("Nidoran ♂")
    assert name_key("Rocket's Mewtwo") == name_key("Rocket’s Mewtwo")


def _perturb(tr: pd.DataFrame, rows: np.ndarray, delta: float) -> pd.DataFrame:
    out = tr.copy()
    out.iloc[rows, out.columns.get_loc("log_price")] += delta
    out.iloc[rows, out.columns.get_loc("price")] = 10 ** out.iloc[rows]["log_price"]
    return out


def test_oof_encoding_ignores_own_label(small_id):
    """Perturbing the labels of every printing of one card name must not move
    that name's own training-row encodings (they are out-of-fold), but must
    move some other rows' encodings (otherwise the test proves nothing)."""
    tr, _ = small_id
    tr = tr.reset_index(drop=True)
    # A name with a species, an illustrator and a set shared with other names.
    counts_set = tr["set_id"].map(tr["set_id"].value_counts())
    cand = tr[(tr.dex_id >= 0) & (counts_set > 20)]
    name = cand["name"].value_counts().index[0]
    rows = np.flatnonzero(tr["name"].to_numpy() == name)

    X1 = F.FeatureBuilder(TE_GROUPS).fit_transform(tr)
    X2 = F.FeatureBuilder(TE_GROUPS).fit_transform(_perturb(tr, rows, 3.0))
    for c in TE_COLS:
        np.testing.assert_array_equal(X1[c].to_numpy()[rows], X2[c].to_numpy()[rows], err_msg=c)
        others = np.setdiff1d(np.arange(len(tr)), rows)
        assert (X1[c].to_numpy()[others] != X2[c].to_numpy()[others]).any(), f"{c}: perturbation had no effect"


def test_oof_encoding_ignores_own_label_single_row(small_id):
    """Same property for one random row per name-fold."""
    tr, _ = small_id
    tr = tr.reset_index(drop=True)
    rng = np.random.default_rng(1)
    rows = rng.choice(len(tr), size=10, replace=False)
    X1 = F.FeatureBuilder(TE_GROUPS).fit_transform(tr)
    for r in rows:
        X2 = F.FeatureBuilder(TE_GROUPS).fit_transform(_perturb(tr, np.array([r]), -2.0))
        for c in TE_COLS:
            assert X1[c].iloc[r] == X2[c].iloc[r], (r, c)


def test_dev_encodings_ignore_dev_labels(small_id):
    tr, dv = small_id
    fb = F.FeatureBuilder(F.TABULAR_GROUPS)
    fb.fit(tr)
    X1 = fb.transform(dv)
    X2 = fb.transform(dv.assign(log_price=0.0, price=1.0))
    pd.testing.assert_frame_equal(X1, X2)


def test_finalized_builder_matches_unfinalized(small_id):
    """predict.py uses the frozen TE tables; they must equal the live ones."""
    tr, dv = small_id
    fb = F.FeatureBuilder(F.TABULAR_GROUPS)
    fb.fit(tr)
    X1 = fb.transform(dv)
    fb.finalize()
    pd.testing.assert_frame_equal(X1, fb.transform(dv))


def test_oof_baseline_ignores_own_label(small_id):
    tr, _ = small_id
    tr = tr.reset_index(drop=True)
    b1 = F.oof_baseline(tr)
    name = tr["name"].value_counts().index[0]
    rows = np.flatnonzero(tr["name"].to_numpy() == name)
    b2 = F.oof_baseline(_perturb(tr, rows, 3.0))
    np.testing.assert_array_equal(b1[rows], b2[rows])


def test_midterm_target_encoding_is_oof(cards):
    """The midterm encoding is out-of-fold except for its smoothing prior, which
    is the full-train mean and so includes the row's own label. Kept as is to
    keep the midterm numbers reproducible (v2's _encode takes the prior from the
    fit fold); this test bounds that leak to the prior's own shift."""
    import train
    df = train.base_features(cards)
    tr = df[df.split_id == "train"].reset_index(drop=True)
    oof1, _ = train.target_encode(tr, tr, "illustrator")
    tr2 = tr.copy()
    delta = 5.0
    tr2.loc[7, "log_price"] += delta
    oof2, _ = train.target_encode(tr2, tr2, "illustrator")
    assert abs(oof2[7] - oof1[7]) <= delta / len(tr) + 1e-12


# ---------- fitted on train only ----------

def test_builder_state_from_train_only(small_id):
    tr, dv = small_id
    fb = F.FeatureBuilder(F.TABULAR_GROUPS)
    fb.fit(tr)
    assert fb.age_bounds == (tr["age_years"].min(), tr["age_years"].max())
    for c in fb.cat:
        assert fb.levels[c] == sorted(tr[c].astype(str).unique())
    # Refitting with a wildly different dev set cannot change anything: fit only sees train.
    X1 = fb.transform(dv)
    fb2 = F.FeatureBuilder(F.TABULAR_GROUPS)
    fb2.fit(tr)
    pd.testing.assert_frame_equal(X1, fb2.transform(dv))


def test_pca_fitted_on_train_cards_only(small_id):
    tr, dv = small_id
    fb = F.FeatureBuilder(["rarity_basic", "image_clip_pca"], pca_k=8)
    fb.fit(tr)
    cards = tr.drop_duplicates("card_id")
    cards = cards[fb.clip.has(cards["card_id"]) == 1]["card_id"].tolist()
    ref = PCA(8, random_state=F.SEED).fit(fb.clip.embeddings(cards))
    np.testing.assert_allclose(fb.pca.mean_, ref.mean_, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.abs(fb.pca.components_), np.abs(ref.components_), atol=1e-4)
    # Sanity: train+dev would give a different centre.
    both = pd.concat([tr, dv]).drop_duplicates("card_id")
    both = both[fb.clip.has(both["card_id"]) == 1]["card_id"].tolist()
    assert not np.allclose(fb.pca.mean_, fb.clip.embeddings(both).mean(0), atol=1e-6)


def test_mlp_standardizer_from_train_only():
    from models_mlp import MLPRegressor
    rng = np.random.default_rng(0)
    Xtr = rng.normal(size=(64, 5)).astype(np.float32)
    Xdv = rng.normal(loc=10, size=(32, 5)).astype(np.float32)
    m = MLPRegressor(hidden=8, max_epochs=1, batch_size=32).fit(Xtr, Xtr[:, 0], Xdv, Xdv[:, 0])
    np.testing.assert_allclose(m.mu, Xtr.mean(0), rtol=1e-6)
    np.testing.assert_allclose(m.sd, Xtr.std(0), rtol=1e-6)


def test_ridge_standardizer_from_train_only():
    import train_v2
    rng = np.random.default_rng(0)
    Xtr = pd.DataFrame(rng.normal(size=(50, 3)), columns=list("abc"))
    f = train_v2.fit_ridge(Xtr, rng.normal(size=50), 1.0)
    closure = dict(zip(f.__code__.co_freevars, (c.cell_contents for c in f.__closure__)))
    pd.testing.assert_series_equal(closure["mu"], Xtr.mean())
    pd.testing.assert_series_equal(closure["sd"], Xtr.std())


# ---------- shapes / NaNs ----------

def test_matrix_shapes_and_nans(small_id):
    import train_v2
    tr, dv = small_id
    fb = F.FeatureBuilder(F.TABULAR_GROUPS + F.IMAGE_GROUPS, pca_k=8)
    Xtr, Xdv = fb.fit_transform(tr), fb.transform(dv)
    assert Xtr.shape[0] == len(tr) and Xdv.shape[0] == len(dv)
    assert list(Xtr.columns) == list(Xdv.columns)
    assert Xtr.columns.is_unique
    for X in (Xtr, Xdv):
        assert X.dtypes.eq(np.float32).all()
        assert np.isfinite(X.to_numpy()).all()
    M = train_v2.mlp_inputs(Xdv, dv, fb.clip)
    assert M.shape == (len(dv), Xdv.shape[1] + 512 + 1)
    assert np.isfinite(M).all()


def test_baseline_never_nan(small_id):
    tr, dv = small_id
    unseen = dv.head(5).assign(rarity_canon="no-such-rarity", serie="x", printing="y")
    for keys in (F.BASELINE_KEYS, [["rarity_canon"]]):
        for mc in (1, 20):
            p = F.MedianBaseline(keys, mc).fit(tr).predict(pd.concat([dv, unseen]))
            assert np.isfinite(p).all()
    p_unseen = F.MedianBaseline(F.BASELINE_KEYS).fit(tr).predict(unseen)
    assert np.allclose(p_unseen, np.median(tr["log_price"]))


def test_printings_no_missing_core_fields(raw_printings):
    for c in ["printing_id", "card_id", "printing", "price", "log_price", "name", "rarity",
              "release_date", "set_id", "split_id", "split_ood", "split_time", "rarity_tier"]:
        assert raw_printings[c].notna().all(), c
    assert raw_printings["printing_id"].is_unique
    assert (raw_printings.groupby("card_id")["is_primary_printing"].sum() == 1).all()


# ---------- dollar <-> log10 ----------

def test_log_price_round_trip(raw_printings, cards):
    for df in (raw_printings, cards):
        assert (df["price"] > 0).all()
        np.testing.assert_allclose(np.log10(df["price"]), df["log_price"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(10 ** df["log_price"], df["price"], rtol=1e-12)


def test_metrics_dollar_conversion():
    import train_v2
    y = np.log10([1.0, 10.0, 100.0])
    pred = np.log10([3.0, 10.0, 40.0])
    m = train_v2.metrics(y, pred)
    assert m["mae_usd"] == pytest.approx((2 + 0 + 60) / 3)
    assert m["rmse_log"] == pytest.approx(np.sqrt((np.log10(3) ** 2 + np.log10(0.4) ** 2) / 3))
    assert m["within_2x"] == pytest.approx(1 / 3)
    assert train_v2.metrics(y, y + np.log10(1.9))["within_2x"] == 1.0
    # Exactly 2x counts as within 2x, whatever float noise log10 adds.
    y2, p2 = np.log10([0.1, 0.15, 1.0, 3.0]), np.log10([0.2, 0.3, 0.5, 1.5])
    assert train_v2.metrics(y2, p2)["within_2x"] == 1.0
    assert train_v2.metrics(y, y + np.log10(2.01))["within_2x"] == 0.0
