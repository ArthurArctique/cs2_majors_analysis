"""Data loading, auditing, anti-leakage checks, CV splitting, and fold preprocessing."""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import polars as pl
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import QuantileTransformer, RobustScaler

# Chronological order of CS2 Majors in the dataset
MAJOR_CHRONOLOGICAL_ORDER: List[str] = [
    "copenhague_2024",
    "shanghai_2024",
    "austin_2025",
    "budapest_2025",
    "cologne_2026",
    "singapour_2026",
]

ID_COLS: List[str] = ["match", "major", "round"]
TARGET_COLS: List[str] = ["vainqueur", "site"]

BASE_CAT_COLS: List[str] = [
    "carte",
    "equipe_T",
    "equipe_CT",
    "awper_T",
    "awper_CT",
    "type_achat_T",
    "type_achat_CT",
]

# Columns with structural NAs in the 84-column schema (40 _prec/AWPer + momentum_T = 41)
STRUCTURAL_NA_NUM_COLS: List[str] = [
    "momentum_T",
    "grenades_T_prec", "grenades_CT_prec",
    "flash_T_prec", "flash_CT_prec",
    "smoke_T_prec", "smoke_CT_prec",
    "he_T_prec", "he_CT_prec",
    "molotov_T_prec", "molotov_CT_prec",
    "kills_utilitaires_T_prec", "kills_utilitaires_CT_prec",
    "aveuglements_T_prec", "aveuglements_CT_prec",
    "temps_aveugle_T_prec", "temps_aveugle_CT_prec",
    "gain_T_prec", "gain_CT_prec",
    "rating_awp_T_prec", "rating_awp_CT_prec",
    "duree_aveuglement_T_prec", "duree_aveuglement_CT_prec",
    "molotov_rate_T_prec", "molotov_rate_CT_prec",
    "smoke_ratee_T_prec", "smoke_ratee_CT_prec",
    "flash_ratee_T_prec", "flash_ratee_CT_prec",
    "flash_zone_tenue_T_prec", "flash_zone_tenue_CT_prec",
    "entry_vengee_T_prec", "entry_vengee_CT_prec",
    "hp_avant_fin_T_prec", "hp_avant_fin_CT_prec",
    "zone_T_prec",
    "entry_T_prec", "entry_CT_prec",
    "adr_T_prec", "adr_CT_prec",
    "awper_comp_T", "awper_comp_CT",
    "diff_adr_prec", "diff_grenades_prec",
]

IDENTITY_CAT_COLS: List[str] = ["equipe_T", "equipe_CT", "awper_T", "awper_CT"]

DIFF_FEATURE_PAIRS: List[Tuple[str, str, str]] = [
    ("diff_equip_debut", "equip_debut_T", "equip_debut_CT"),
    ("diff_valeur_equip", "valeur_equip_T", "valeur_equip_CT"),
    ("diff_argent", "argent_T", "argent_CT"),
    ("diff_armure", "armure_T", "armure_CT"),
    ("diff_casques", "casques_T", "casques_CT"),
    ("diff_armes_principales", "armes_principales_T", "armes_principales_CT"),
    ("diff_awp", "awp_T", "awp_CT"),
    ("diff_molotov_en_main", "molotov_en_main_T", "molotov_en_main_CT"),
    ("diff_flash_en_main", "flash_en_main_T", "flash_en_main_CT"),
    ("diff_he_en_main", "he_en_main_T", "he_en_main_CT"),
    ("diff_smoke_en_main", "smoke_en_main_T", "smoke_en_main_CT"),
    ("diff_adr_prec", "adr_T_prec", "adr_CT_prec"),
    ("diff_grenades_prec", "grenades_T_prec", "grenades_CT_prec"),
]


def resolve_data_path(data_path: Optional[str] = None) -> Path:
    """Locate tous_les_rounds.parquet in the provided path or common locations."""
    candidates: List[Path] = []
    if data_path:
        candidates.append(Path(data_path))
    cwd = Path.cwd()
    candidates.extend([
        cwd / "tous_les_rounds.parquet",
        cwd.parent / "tous_les_rounds.parquet",
        cwd / "data" / "tous_les_rounds.parquet",
        Path(
            r"C:/Users/Malek/.gemini/antigravity/brain/e0e57c36-fc3c-49e8-8277-1cab4447342e/.user_uploaded/media_1797530440320_57001cf8.parquet"
        ),
    ])
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    raise FileNotFoundError(
        "Impossible de localiser 'tous_les_rounds.parquet'. "
        "Passez le chemin explicitement via --data_path."
    )


def load_and_clean_raw_df(data_path: Optional[str] = None) -> pl.DataFrame:
    """Load the parquet file with Polars and strip leading/trailing whitespace on string columns."""
    path = resolve_data_path(data_path)
    df = pl.read_parquet(path)

    str_cols = [c for c, dt in df.schema.items() if dt == pl.String or dt == pl.Utf8]
    strip_exprs = [
        pl.col(c).str.strip_chars().alias(c)
        for c in str_cols
    ]
    if strip_exprs:
        df = df.with_columns(strip_exprs)

    return df


def run_data_audit(df: pl.DataFrame) -> None:
    """Print dataset distributions, awper whitespace check, site mapping, and anti-leakage checks."""
    print("=" * 80)
    print(f"AUDIT DES DONNÉES : {df.shape[0]} lignes × {df.shape[1]} colonnes")
    print("=" * 80)

    print("\n[1] Répartition par major :")
    print(df["major"].value_counts().sort("major"))

    print("\n[2] Répartition par carte :")
    print(df["carte"].value_counts().sort("carte"))

    print("\n[3] Croisement site × vainqueur :")
    print(df.group_by(["site", "vainqueur"]).len().sort(["site", "vainqueur"]))

    print("\n[4] Contrôle site (1 vs 2) × preference_A_T (rounds avec pose) :")
    site_pref = (
        df.filter(pl.col("site").is_in([1, 2]))
        .group_by("site")
        .agg([
            pl.len().alias("n"),
            pl.col("preference_A_T").mean().alias("pref_A_T_mean"),
            pl.col("preference_A_T").median().alias("pref_A_T_med"),
        ])
        .sort("site")
    )
    print(site_pref)
    print("  -> Confirmation causale : site == 1 correspond à Site A, site == 2 correspond à Site B.")

    print("\n[5] Valeurs nulles sur les catégorielles (après strip()) :")
    for c in ["awper_T", "awper_CT"]:
        n_null = df[c].null_count()
        n_uniq = df[c].drop_nulls().n_unique()
        print(f"  {c}: {n_null} nulls, {n_uniq} joueurs uniques (nettoyés)")

    print("\n[6] Vérification anti-leakage rapide :")
    print(
        f"  depense_T < 0 : {df.filter(pl.col('depense_T') < 0).height} rounds | "
        f"depense_CT < 0 : {df.filter(pl.col('depense_CT') < 0).height} rounds"
    )
    print(
        f"  defaite_vs_eco_T corr(vainqueur==T) : "
        f"{df.select(pl.corr((pl.col('vainqueur') == 'T').cast(pl.Float64), 'defaite_vs_eco_T')).item():.4f}"
    )
    print(
        f"  awper_comp_T corr(vainqueur==T)     : "
        f"{df.drop_nulls('awper_comp_T').select(pl.corr((pl.col('vainqueur') == 'T').cast(pl.Float64), 'awper_comp_T')).item():.4f}"
    )
    print("=" * 80)


def ensure_diff_features_pd(df: pd.DataFrame) -> pd.DataFrame:
    """Compute T - CT differential features on a pandas DataFrame if source columns exist."""
    out = df.copy()
    for name, c_t, c_ct in DIFF_FEATURE_PAIRS:
        if name not in out.columns and c_t in out.columns and c_ct in out.columns:
            out[name] = out[c_t].astype(np.float64) - out[c_ct].astype(np.float64)
    return out


def prepare_task_dataframe(
    df: pl.DataFrame,
    task: str,
    exclude_ot: bool = False,
    exclude_round1: bool = False,
    map_filter: Optional[str] = None,
    include_major_feature: bool = False,
    include_round_feature: bool = False,
    exclude_cols: Optional[Sequence[str]] = None,
    cv_mode: str = "group_kfold",
    add_diff_features: bool = False,
    drop_identity_cols: bool = False,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, List[str], List[str], Dict[str, str]]:
    """Filter rows for the chosen task and return (X_df, y, groups, majors, cat_cols, num_cols, label_map)."""
    work = df

    if add_diff_features:
        diff_exprs = [
            (pl.col(c_t).cast(pl.Float64) - pl.col(c_ct).cast(pl.Float64)).alias(name)
            for name, c_t, c_ct in DIFF_FEATURE_PAIRS
            if c_t in work.columns and c_ct in work.columns
        ]
        if diff_exprs:
            work = work.with_columns(diff_exprs)
            print(f"[Features diff] {len(diff_exprs)} écarts T - CT ajoutés.")

    if map_filter:
        work = work.filter(pl.col("carte") == map_filter)
        print(f"[Filtre carte] {map_filter} -> {work.height} rounds conservés.")

    if exclude_ot:
        before = work.height
        work = work.filter(pl.col("round") <= 24)
        print(f"[Filtre --exclude_ot] {before - work.height} rounds OT (>24) exclus -> {work.height} conservés.")

    if exclude_round1:
        before = work.height
        work = work.filter(pl.col("round") > 1)
        print(f"[Filtre --exclude_round1] {before - work.height} rounds d'ouverture (round==1) exclus -> {work.height} conservés.")

    if task == "site":
        excluded = work.filter(pl.col("site") == 0)
        print(f"[Tâche 'site'] {excluded.height} rounds avec site == 0 exclus.")
        if excluded.height > 0:
            dist = excluded.group_by("vainqueur").len().sort("vainqueur")
            print(f"  Répartition vainqueur des rounds exclus (site==0) : {dist.to_dicts()}")
        work = work.filter(pl.col("site").is_in([1, 2]))
        # Remap: 1 (Site A) -> 1, 2 (Site B) -> 0
        y = (work["site"].to_numpy() == 1).astype(np.int64)
        label_map = {"0": "Site B (site=2)", "1": "Site A (site=1)"}
        print(f"[Tâche 'site'] {work.height} rounds conservés | Site A (1): {y.sum()} ({y.mean():.2%}) | Site B (0): {(1 - y).sum()} ({1 - y.mean():.2%})")

    elif task == "no_plant_winner":
        work = work.filter(pl.col("site") == 0)
        # CT -> 0, T -> 1
        y = (work["vainqueur"].to_numpy() == "T").astype(np.int64)
        label_map = {"0": "CT", "1": "T"}
        n_ct = int((y == 0).sum())
        n_t = int((y == 1).sum())
        print(
            f"[Tâche 'no_plant_winner'] {work.height} rounds (site==0) | "
            f"CT (0): {n_ct} ({n_ct / len(y):.2%}) | T (1): {n_t} ({n_t / len(y):.2%}) | "
            f"ratio CT/T = {n_ct / max(n_t, 1):.2f}"
        )

    elif task == "all_rounds_winner":
        y = (work["vainqueur"].to_numpy() == "T").astype(np.int64)
        label_map = {"0": "CT", "1": "T"}
        n_ct = int((y == 0).sum())
        n_t = int((y == 1).sum())
        print(
            f"[Tâche 'all_rounds_winner'] {work.height} rounds | "
            f"CT (0): {n_ct} ({n_ct / len(y):.2%}) | T (1): {n_t} ({n_t / len(y):.2%})"
        )
    else:
        raise ValueError(f"Tâche inconnue: {task}. Choisir parmi: site, no_plant_winner, all_rounds_winner.")

    # Group key: (major, match)
    groups = (work["major"] + "::" + work["match"]).to_numpy()
    majors = work["major"].to_numpy()

    excluded_set = set(ID_COLS) | set(TARGET_COLS)
    if drop_identity_cols:
        excluded_set |= set(IDENTITY_CAT_COLS)
        print(f"[Ablation identité] Colonnes exclues : {IDENTITY_CAT_COLS}")
    if exclude_cols:
        excluded_set |= set(exclude_cols)
        print(f"[Exclusion manuelle] Colonnes retirées des features : {sorted(exclude_cols)}")

    cat_cols = [c for c in BASE_CAT_COLS if c not in excluded_set]
    if include_major_feature and cv_mode != "temporal_major" and "major" not in (exclude_cols or []):
        cat_cols.append("major")
    elif cv_mode == "temporal_major":
        print("[CV temporelle] 'major' automatiquement retiré des features actives.")

    all_cols = work.columns
    num_cols = [
        c for c in all_cols
        if c not in excluded_set and c not in BASE_CAT_COLS
    ]
    if include_round_feature and "round" not in (exclude_cols or []):
        num_cols.append("round")

    pdf = work.select(cat_cols + num_cols + ID_COLS).to_pandas()
    # Clean string nulls in categoricals
    for c in cat_cols:
        pdf[c] = pdf[c].fillna("<MISSING>").astype(str).str.strip()

    return pdf, y, groups, majors, cat_cols, num_cols, label_map


def build_cv_splits(
    y: np.ndarray,
    groups: np.ndarray,
    majors: np.ndarray,
    cv_mode: str = "group_kfold",
    n_splits: int = 5,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray, str]]:
    """Build leakage-free CV splits grouped by (major, match) or chronological by major."""
    splits: List[Tuple[np.ndarray, np.ndarray, str]] = []

    if cv_mode == "group_kfold":
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        dummy_x = np.zeros((len(y), 1), dtype=np.float32)
        for fold_idx, (tr_idx, val_idx) in enumerate(sgkf.split(dummy_x, y, groups)):
            splits.append((tr_idx, val_idx, f"fold_{fold_idx}"))
        return splits

    if cv_mode == "temporal_major":
        present_majors = [m for m in MAJOR_CHRONOLOGICAL_ORDER if m in set(majors)]
        if len(present_majors) < 3:
            raise ValueError(f"Pas assez de majors pour une validation temporelle : {present_majors}")
        # Expanding window: start validating from the 3rd major (or last 3 majors)
        start_val_idx = max(2, len(present_majors) - 3)
        for i in range(start_val_idx, len(present_majors)):
            train_majors = set(present_majors[:i])
            val_major = present_majors[i]
            tr_idx = np.where(np.isin(majors, list(train_majors)))[0]
            val_idx = np.where(majors == val_major)[0]
            splits.append((tr_idx, val_idx, f"temporal_{val_major}"))
        return splits

    raise ValueError(f"cv_mode inconnu: {cv_mode}. Choisir 'group_kfold' ou 'temporal_major'.")


@dataclass
class FoldPreprocessor:
    """Fold-isolated tabular preprocessor: NA indicators, median imputation, scaling, and cat vocab."""

    cat_cols: List[str]
    num_cols: List[str]
    scaler_type: str = "quantile"
    min_cat_freq: int = 1
    seed: int = 42

    na_indicator_cols: List[str] = field(default_factory=list)
    medians: Dict[str, float] = field(default_factory=dict)
    clip_low: Dict[str, float] = field(default_factory=dict)
    clip_high: Dict[str, float] = field(default_factory=dict)
    scaler: Optional[object] = None
    cat_vocabs: Dict[str, Dict[str, int]] = field(default_factory=dict)
    feature_names_out: List[str] = field(default_factory=list)

    def fit(self, df_train: pd.DataFrame) -> "FoldPreprocessor":
        # 1. Fixed list of numerical columns that carry structural NAs
        self.na_indicator_cols = [c for c in STRUCTURAL_NA_NUM_COLS if c in self.num_cols]
        # Also include any other num_col that happens to have NAs in train
        for c in self.num_cols:
            if c not in self.na_indicator_cols and df_train[c].isna().any():
                self.na_indicator_cols.append(c)

        # 2. Compute train-only medians and optional quantile bounds
        num_mat = df_train[self.num_cols].astype(np.float64).copy()
        for c in self.num_cols:
            med = float(num_mat[c].median()) if not np.isnan(num_mat[c].median()) else 0.0
            self.medians[c] = med
            num_mat[c] = num_mat[c].fillna(med)
            if self.scaler_type == "robust":
                lo = float(np.quantile(num_mat[c], 0.005))
                hi = float(np.quantile(num_mat[c], 0.995))
                self.clip_low[c] = lo
                self.clip_high[c] = hi
                num_mat[c] = num_mat[c].clip(lo, hi)

        # 3. Fit scaler on train fold only
        if self.scaler_type == "quantile":
            n_q = min(1000, max(10, len(df_train)))
            self.scaler = QuantileTransformer(
                n_quantiles=n_q,
                output_distribution="normal",
                random_state=self.seed,
            )
        elif self.scaler_type == "robust":
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"scaler_type inconnu: {self.scaler_type}")

        self.scaler.fit(num_mat.values)

        # 4. Build categorical vocabularies with <UNK>=0
        self.cat_vocabs = {}
        for c in self.cat_cols:
            counts = df_train[c].fillna("<MISSING>").astype(str).str.strip().value_counts()
            vocab = {"<UNK>": 0}
            for val, cnt in counts.items():
                if cnt >= self.min_cat_freq and val != "<UNK>":
                    vocab[val] = len(vocab)
            self.cat_vocabs[c] = vocab

        self.feature_names_out = list(self.num_cols) + [f"{c}__isna" for c in self.na_indicator_cols]
        return self

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Transform DataFrame into (x_num [N, D_num], x_cat [N, D_cat])."""
        # Missingness indicators
        if self.na_indicator_cols:
            na_flags = df[self.na_indicator_cols].isna().astype(np.float32).values
        else:
            na_flags = np.empty((len(df), 0), dtype=np.float32)

        num_mat = df[self.num_cols].astype(np.float64).copy()
        for c in self.num_cols:
            num_mat[c] = num_mat[c].fillna(self.medians[c])
            if self.scaler_type == "robust":
                num_mat[c] = num_mat[c].clip(self.clip_low[c], self.clip_high[c])

        scaled_num = self.scaler.transform(num_mat.values).astype(np.float32)
        x_num = np.hstack([scaled_num, na_flags]).astype(np.float32)

        # Categorical indices
        cat_arrays = []
        for c in self.cat_cols:
            vocab = self.cat_vocabs[c]
            vals = df[c].fillna("<MISSING>").astype(str).str.strip()
            ids = vals.map(lambda v: vocab.get(v, 0)).astype(np.int64).values
            cat_arrays.append(ids[:, None])

        if cat_arrays:
            x_cat = np.hstack(cat_arrays).astype(np.int64)
        else:
            x_cat = np.empty((len(df), 0), dtype=np.int64)

        return x_num, x_cat

    def get_cat_cardinalities(self) -> List[int]:
        return [len(self.cat_vocabs[c]) for c in self.cat_cols]

    def save(self, path: Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "FoldPreprocessor":
        with open(path, "rb") as f:
            return pickle.load(f)
