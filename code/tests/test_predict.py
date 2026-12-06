"""predict.py smoke test: dollars are 10**log prediction and the interval brackets it."""

import numpy as np
import pytest

from conftest import CODE


def test_predict_card(printings):
    if not (CODE / "results" / "v2" / "models" / "best.pkl").exists():
        pytest.skip("best.pkl missing: run train_v2.py")
    import predict as P
    bundle = P.load_bundle()
    rows, _ = P.rows_from_card("base1-4", None)
    out = P.predict(bundle, rows, None)
    assert len(out) == len(rows) > 0
    assert np.isfinite(out[["pred_usd", "lo_usd", "hi_usd"]].to_numpy()).all()
    assert (out.lo_usd <= out.pred_usd).all() and (out.pred_usd <= out.hi_usd).all()
    assert (out.pred_usd > 0).all()


def test_predict_without_raw_cache(printings, monkeypatch, tmp_path):
    """A fresh clone has no data/raw: --card-id falls back to printings.csv and
    gives the same prediction as the raw path."""
    if not (CODE / "results" / "v2" / "models" / "best.pkl").exists():
        pytest.skip("best.pkl missing: run train_v2.py")
    import predict as P
    bundle = P.load_bundle()
    monkeypatch.setattr(P, "RAW", tmp_path / "no_raw")
    rows, prices = P.rows_from_card("base1-4", "holofoil")
    out = P.predict(bundle, rows, None)
    assert list(out.printing) == ["holofoil"] and prices["holofoil"] > 0
    monkeypatch.undo()
    if (P.RAW / "cards" / "base1-4.json").exists():
        rows_raw, _ = P.rows_from_card("base1-4", "holofoil")
        ref = P.predict(bundle, rows_raw, None)
        np.testing.assert_allclose(out.pred_usd, ref.pred_usd, rtol=1e-5)
