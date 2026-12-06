"""Shared fixtures. CUDA is hidden before anything imports torch/xgboost so the
suite never touches the NVIDIA GPU (it may be busy with games)."""

import os

# "-1", not "": on Windows an empty value deletes the variable and CUDA stays visible.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))

import torch  # noqa: E402

torch.set_num_threads(4)

DATA = CODE / "data"


def _require(path: Path):
    if not path.exists():
        pytest.skip(f"{path} missing (build it first)")


@pytest.fixture(scope="session")
def printings() -> pd.DataFrame:
    """Full printings.csv after features.prepare (no fitting involved)."""
    _require(DATA / "printings.csv")
    from features import load_printings
    return load_printings()


@pytest.fixture(scope="session")
def raw_printings() -> pd.DataFrame:
    _require(DATA / "printings.csv")
    return pd.read_csv(DATA / "printings.csv", keep_default_na=False, na_values=[""])


@pytest.fixture(scope="session")
def cards() -> pd.DataFrame:
    _require(DATA / "cards.csv")
    return pd.read_csv(DATA / "cards.csv", keep_default_na=False, na_values=[""])


@pytest.fixture(scope="session")
def small_id(printings):
    """~3k split_id train rows sampled by name (so OOF folds stay meaningful)
    plus ~500 dev rows; enough for real feature matrices in a few seconds."""
    rng = np.random.default_rng(0)
    tr = printings[printings.split_id == "train"]
    names = tr["name"].unique()
    keep = rng.choice(names, size=len(names) // 8, replace=False)
    tr = tr[tr["name"].isin(keep)]
    dv = printings[printings.split_id == "dev"].sample(500, random_state=0)
    return tr, dv
