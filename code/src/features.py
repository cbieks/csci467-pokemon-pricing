"""Feature groups and the train-fitted feature builder for printings.csv.

Everything that learns from data (one-hot levels, target encodings, fill
values, age bounds, CLIP PCA) is fitted on the training frame only and then
applied to dev/test, so the same builder can be pickled for predict.py.

GROUPS maps group name -> columns so ablations (workflow 2) can drop or add a
group without touching model code.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PRINTINGS_CSV = DATA / "printings.csv"
POPULARITY_CSV = DATA / "external" / "popularity.csv"
CLIP_NPZ = DATA / "features" / "clip_vitb32.npz"
ZEROSHOT_CSV = DATA / "features" / "clip_zeroshot.csv"

SEED = 0
TE_SMOOTHING = 10
N_FOLDS = 5

# Same list as the midterm (train.py); copied so this module does not import
# matplotlib/xgboost through train.py.
CHASE = {
    "Charizard", "Pikachu", "Eevee", "Vaporeon", "Jolteon", "Flareon", "Espeon",
    "Umbreon", "Leafeon", "Glaceon", "Sylveon", "Mew", "Mewtwo", "Lugia",
    "Rayquaza", "Gengar",
}

ZS_COLS = ["zs_full_art", "zs_alt_art", "zs_standard", "zs_gold", "zs_rainbow", "zs_holo",
           "zs_trainer_person", "full_art_prob"]
RARITY_FLAGS = ["is_foil", "is_full_art_rule", "is_special_illustration", "is_secret_tax",
                "is_shiny", "is_gold_hyper", "is_ace_spec", "is_promo"]

# cat = one-hot with training levels; num = numeric (NaN -> train median + indicator).
GROUPS: dict[str, dict[str, list[str]]] = {
    "rarity_basic": {"cat": ["rarity_canon"], "num": []},
    "rarity_structure": {"cat": ["mechanic_family"], "num": ["rarity_tier"] + RARITY_FLAGS},
    "printing": {"cat": ["printing"],
                 "num": ["is_first_edition", "is_reverse", "is_holo_printing",
                         "var_normal", "var_holo", "var_reverse", "var_first_edition", "var_wpromo"]},
    "era": {"cat": ["serie"], "num": ["age_clipped"]},
    "card_basic": {"cat": ["category", "stage", "suffix", "trainer_type", "energy_type", "type"],
                   "num": ["hp", "has_hp", "number_ratio", "is_secret", "log_reprint_asof"]},
    "product": {"cat": ["product_type"], "num": ["is_promo_set", "is_special_product"]},
    "playability": {"cat": ["regulation_mark", "trainer_subtype"],
                    "num": ["legal_standard", "legal_expanded", "n_attacks", "max_damage",
                            "dmg_per_energy", "has_damage_modifier", "retreat", "has_ability",
                            "n_weaknesses", "n_resistances"]},
    "species": {"cat": [], "num": ["dex_id", "has_species", "is_chase", "te_species"]},
    "popularity": {"cat": [], "num": ["pop_score", "pop_reddit2019", "pop_missing"]},
    "set_illustrator": {"cat": [], "num": ["te_illustrator", "te_set"]},
    "image_zeroshot": {"cat": [], "num": ZS_COLS + ["has_image"]},
    "image_clip_pca": {"cat": [], "num": ["has_image"]},  # + pca_* added by the builder
}
IMAGE_GROUPS = ["image_zeroshot", "image_clip_pca"]
TABULAR_GROUPS = [g for g in GROUPS if g not in IMAGE_GROUPS]

# Midterm XGBoost inputs (train.py) plus the printing one-hot: without it the
# model cannot tell apart the rows of one card, which would be a strawman.
# log_reprint keeps the midterm definition (whole-catalogue count, including
# later sets) on purpose: this group reproduces the midterm model.
MIDTERM_GROUPS = {
    "midterm": {"cat": ["rarity", "category", "suffix", "stage", "serie", "trainer_type",
                        "energy_type", "type", "printing"],
                "num": ["age_years", "hp", "has_hp", "number_ratio", "is_secret", "log_reprint",
                        "dex_id", "is_chase", "te_illustrator", "te_set"]},
}
ALL_GROUPS = {**GROUPS, **MIDTERM_GROUPS}

BASELINE_KEYS = [["rarity_canon", "serie", "printing"], ["rarity_canon", "printing"], ["rarity_canon"]]


# ---------- loading ----------

def load_printings(path: Path = PRINTINGS_CSV) -> pd.DataFrame:
    # "None" is a real rarity label; default NA parsing would erase it.
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    return prepare(df)


class ClipStore:
    """Frozen CLIP embeddings and zero-shot scores keyed by card_id."""

    def __init__(self, npz: Path = CLIP_NPZ, zs: Path = ZEROSHOT_CSV):
        z = np.load(npz)
        self.index = {cid: i for i, cid in enumerate(z["card_id"])}
        self.emb = z["emb"].astype(np.float32)
        self.zs = pd.read_csv(zs).set_index("card_id")

    def add(self, card_id: str, emb: np.ndarray, zs_row: dict) -> None:
        """Register an embedding computed on the fly (predict.py, local image)."""
        self.index[card_id] = len(self.emb)
        self.emb = np.vstack([self.emb, emb.reshape(1, -1).astype(np.float32)])
        self.zs.loc[card_id] = pd.Series(zs_row)

    def has(self, card_ids) -> np.ndarray:
        return np.array([c in self.index for c in card_ids], dtype=int)

    def embeddings(self, card_ids) -> np.ndarray:
        """(N, 512); zeros for cards without an image (has_image carries the signal)."""
        out = np.zeros((len(card_ids), self.emb.shape[1]), np.float32)
        for row, c in enumerate(card_ids):
            i = self.index.get(c)
            if i is not None:
                out[row] = self.emb[i]
        return out


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise derived columns that need no fitting."""
    df = df.copy()
    for c in ["rarity", "category", "suffix", "stage", "serie", "trainer_type", "energy_type",
              "type", "illustrator", "set_id", "rarity_canon", "mechanic_family", "printing",
              "regulation_mark", "trainer_subtype", "product_type"]:
        df[c] = df[c].fillna("none").astype(str)
    df["has_hp"] = df["hp"].notna().astype(int)
    df["hp"] = df["hp"].fillna(0)
    df["number_ratio"] = df["number_ratio"].clip(0, 3)
    df["log_reprint"] = np.log1p(df["reprint_count"])
    df["log_reprint_asof"] = np.log1p(df["reprint_count_asof"])
    df["has_species"] = df["dex_id"].notna().astype(int)
    species = df["name"].str.replace(r"^(Radiant|Shining|Dark|Light|Mega|M)\s+", "", regex=True)
    df["is_chase"] = species.str.split().str[0].str.replace("'s", "").isin(CHASE).astype(int)

    pop = pd.read_csv(POPULARITY_CSV).set_index("dex_id")
    dex = df["dex_id"].astype("Int64")
    df["pop_score"] = dex.map(pop["score"]).astype(float)
    df["pop_reddit2019"] = dex.map(pop["score_reddit2019"]).astype(float)
    df["pop_missing"] = df["pop_score"].isna().astype(int)
    df["dex_id"] = df["dex_id"].fillna(-1)
    return df


def name_fold(names: pd.Series, k: int = N_FOLDS) -> np.ndarray:
    """Deterministic name-grouped folds: all printings and reprints of a name
    share a fold, so out-of-fold encodings never see the row's own card. Pass
    name_key, not name, so spelling variants of one card share a fold too."""
    return np.array([int(hashlib.sha256(n.encode()).hexdigest(), 16) % k for n in names])


# ---------- baseline ----------

class MedianBaseline:
    """Median training log price per key, backing off to coarser keys. A key
    needs min_count training rows, so a lone card cannot set its own group."""

    def __init__(self, keys, min_count: int = 1):
        self.keys, self.min_count = keys, min_count

    def fit(self, df: pd.DataFrame, y: np.ndarray | None = None):
        y = df["log_price"] if y is None else pd.Series(y, index=df.index)
        self.tables = []
        for k in self.keys:
            g = y.groupby([df[c] for c in k])
            stats = g.agg(["median", "count"])
            self.tables.append(stats.loc[stats["count"] >= self.min_count, "median"])
        self.global_ = float(np.median(y))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        pred = pd.Series(np.nan, index=df.index)
        for k, table in zip(self.keys, self.tables):
            idx = pd.MultiIndex.from_frame(df[k]) if len(k) > 1 else df[k[0]]
            pred = pred.fillna(pd.Series(table.reindex(idx).to_numpy(), index=df.index))
        return pred.fillna(self.global_).to_numpy()


def oof_baseline(train: pd.DataFrame, keys=BASELINE_KEYS, min_count: int = 1) -> np.ndarray:
    """Out-of-fold baseline for training rows. In-sample medians would make the
    residual of a small group ~0 and teach the residual model to trust the
    baseline more than it deserves on unseen cards."""
    folds = name_fold(train["name_key"])
    out = np.zeros(len(train))
    for f in range(N_FOLDS):
        m = folds == f
        out[m] = MedianBaseline(keys, min_count).fit(train[~m]).predict(train[m])
    return out


# ---------- target encoding ----------

def _te_table(keys: pd.Series, target: np.ndarray, prior: float) -> pd.Series:
    stats = pd.Series(target, index=keys.index).groupby(keys).agg(["sum", "count"])
    return (stats["sum"] + TE_SMOOTHING * prior) / (stats["count"] + TE_SMOOTHING)


def _species_target(fit: pd.DataFrame) -> np.ndarray:
    # Residual from rarity x printing so the encoding measures the species
    # premium, not the fact that Charizard tends to be printed as a chase rare.
    base = MedianBaseline([["rarity_canon", "printing"], ["rarity_canon"]]).fit(fit).predict(fit)
    return fit["log_price"].to_numpy() - base


TE_SPECS = {
    # name -> (key column, target function, rows the key is defined on)
    "te_illustrator": ("illustrator", lambda d: d["log_price"].to_numpy(), None),
    "te_set": ("set_id", lambda d: d["log_price"].to_numpy(), None),
    "te_species": ("dex_id", _species_target, lambda d: d["dex_id"] >= 0),
}


def _encode(fit: pd.DataFrame, apply: pd.DataFrame, spec) -> np.ndarray:
    key, target_fn, valid = spec
    t = target_fn(fit)
    if valid is not None:
        mask = valid(fit).to_numpy()
        fit_keys, t = fit.loc[mask, key], t[mask]
    else:
        fit_keys = fit[key]
    prior = float(np.mean(t)) if len(t) else 0.0
    table = _te_table(fit_keys, t, prior)
    out = apply[key].map(table).fillna(prior).to_numpy(dtype=float)
    if valid is not None:
        out = np.where(valid(apply).to_numpy(), out, 0.0)  # no species: neutral; has_species flags it
    return out


# ---------- builder ----------

class FeatureBuilder:
    """fit(train) learns everything; transform(df) applies it.

    Training rows get out-of-fold target encodings (via fit_transform), other
    rows get encodings fitted on the full training frame."""

    def __init__(self, groups: list[str], pca_k: int = 32, clip: ClipStore | None = None):
        unknown = set(groups) - set(ALL_GROUPS)
        assert not unknown, f"unknown feature groups {unknown}"
        self.groups, self.pca_k = list(groups), pca_k
        self.cat = list(dict.fromkeys(c for g in groups for c in ALL_GROUPS[g]["cat"]))
        self.num = list(dict.fromkeys(c for g in groups for c in ALL_GROUPS[g]["num"]))
        self.te = [c for c in self.num if c in TE_SPECS]
        self.use_pca = "image_clip_pca" in groups
        self.needs_clip = self.use_pca or "image_zeroshot" in groups
        self._clip = clip

    @property
    def clip(self) -> ClipStore:
        if self._clip is None:
            self._clip = ClipStore()
        return self._clip

    def __getstate__(self):
        # The embedding store is data, not model state; it is reloaded on demand.
        return {**self.__dict__, "_clip": None}

    def _add_image_cols(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.needs_clip and "has_image" not in self.num:
            return df
        df = df.copy()
        # has_image means "has a CLIP embedding" so it agrees with the features.
        df["has_image"] = self.clip.has(df["card_id"])
        if "image_zeroshot" in self.groups:
            zs = self.clip.zs.reindex(df["card_id"])
            for c in ZS_COLS:
                df[c] = zs[c].to_numpy()
        return df

    def fit(self, train: pd.DataFrame) -> "FeatureBuilder":
        train = self._add_image_cols(train)
        self.train_ = train  # needed for TE at transform time; dropped before pickling
        self.age_bounds = (float(train["age_years"].min()), float(train["age_years"].max()))
        self.levels = {c: sorted(train[c].astype(str).unique()) for c in self.cat}
        raw = self._raw(train, oof=True)
        self.fill = raw.median(numeric_only=True).to_dict()
        self.na_cols = [c for c in self.num if raw[c].isna().any()]
        if self.use_pca:
            has = train.drop_duplicates("card_id")
            has = has[self.clip.has(has["card_id"]) == 1]
            self.pca = PCA(self.pca_k, random_state=SEED).fit(self.clip.embeddings(has["card_id"].tolist()))
        self._train_raw = raw
        return self

    def finalize(self) -> "FeatureBuilder":
        """Precompute full-train TE tables so the builder no longer needs the
        training frame (smaller pickle for predict.py)."""
        train = self.train_
        self.te_frozen = {}
        for name in self.te:
            key, target_fn, valid = TE_SPECS[name]
            t = target_fn(train)
            keys = train[key]
            if valid is not None:
                m = valid(train).to_numpy()
                keys, t = keys[m], t[m]
            prior = float(np.mean(t))
            self.te_frozen[name] = (_te_table(keys, t, prior), prior)
        del self.train_, self._train_raw
        return self

    def _te_values(self, df: pd.DataFrame, name: str, oof: bool) -> np.ndarray:
        spec = TE_SPECS[name]
        if oof:
            folds = name_fold(df["name_key"])
            out = np.zeros(len(df))
            for f in range(N_FOLDS):
                m = folds == f
                out[m] = _encode(df[~m], df[m], spec)
            return out
        if hasattr(self, "te_frozen"):
            table, prior = self.te_frozen[name]
            out = df[spec[0]].map(table).fillna(prior).to_numpy(dtype=float)
            return out if spec[2] is None else np.where(spec[2](df).to_numpy(), out, 0.0)
        return _encode(self.train_, df, spec)

    def _raw(self, df: pd.DataFrame, oof: bool) -> pd.DataFrame:
        df = df.copy()
        df["age_clipped"] = df["age_years"].clip(*self.age_bounds)
        for name in self.te:
            df[name] = self._te_values(df, name, oof)
        return df[self.num + self.cat]

    def _matrix(self, df: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
        parts = [raw[self.num].astype(float).fillna(self.fill)]
        if self.na_cols:
            parts.append(raw[self.na_cols].isna().astype(float).add_suffix("_isna"))
        for c in self.cat:
            # Levels unseen in training become all-zero rows.
            cat = pd.Categorical(raw[c].astype(str).where(raw[c].astype(str).isin(self.levels[c])),
                                 categories=self.levels[c])
            parts.append(pd.get_dummies(cat, prefix=c, dtype=float).set_index(raw.index))
        if self.use_pca:
            emb = self.clip.embeddings(df["card_id"].tolist())
            pcs = self.pca.transform(emb)
            pcs[df["has_image"].to_numpy() == 0] = 0.0  # no image: neutral, flagged by has_image
            parts.append(pd.DataFrame(pcs, index=raw.index,
                                      columns=[f"pca_{i}" for i in range(self.pca_k)]))
        X = pd.concat(parts, axis=1)
        X.columns = X.columns.str.replace(r"[\[\]<]", "_", regex=True)  # XGBoost name rules
        return X.astype(np.float32)

    def fit_transform(self, train: pd.DataFrame) -> pd.DataFrame:
        self.fit(train)
        return self._matrix(self._add_image_cols(train), self._train_raw)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._add_image_cols(df)
        return self._matrix(df, self._raw(df, oof=False))
