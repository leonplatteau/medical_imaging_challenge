import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score



NUM_COLS = [
    "age_approx", "clin_size_long_diam_mm",
    "tbp_lv_A", "tbp_lv_Aext", "tbp_lv_B", "tbp_lv_Bext",
    "tbp_lv_C", "tbp_lv_Cext", "tbp_lv_H", "tbp_lv_Hext",
    "tbp_lv_L", "tbp_lv_Lext", "tbp_lv_areaMM2", "tbp_lv_area_perim_ratio",
    "tbp_lv_color_std_mean", "tbp_lv_deltaA", "tbp_lv_deltaB", "tbp_lv_deltaL",
    "tbp_lv_deltaLBnorm", "tbp_lv_eccentricity", "tbp_lv_minorAxisMM",
    "tbp_lv_nevi_confidence", "tbp_lv_norm_border", "tbp_lv_norm_color",
    "tbp_lv_perimeterMM", "tbp_lv_radial_color_std_max", "tbp_lv_stdL",
    "tbp_lv_stdLExt", "tbp_lv_symm_2axis", "tbp_lv_symm_2axis_angle",
    "tbp_lv_x", "tbp_lv_y", "tbp_lv_z",
]

CAT_COLS = [
    "sex", "anatom_site_general", "tbp_tile_type",
    "tbp_lv_location", "tbp_lv_location_simple", "attribution",
]

LGB_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    verbose=-1,
)


def get_categories(metadata):
    """Vaste lijst van categorieen per kolom, zodat train en test dezelfde codes krijgen."""
    return {
        c: sorted(metadata[c].dropna().astype(str).unique())
        for c in CAT_COLS if c in metadata.columns
    }


def make_features(df, categories):
    """ ('ugly duckling')"""
    num_cols = [c for c in NUM_COLS if c in df.columns]
    X = df[num_cols].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    groups = df["patient_id"].reset_index(drop=True)

    # Patientcontext: hoe sterk wijkt deze vlek af van de andere vlekken
    # van dezelfde patient? (z-score per patient)
    for c in num_cols:
        mean = X[c].groupby(groups).transform("mean")
        std = X[c].groupby(groups).transform("std")
        X[c + "_patient_z"] = (X[c] - mean) / (std + 1e-6)
    X["patient_n_lesions"] = groups.groupby(groups).transform("count").values

    # Categorische kolommen met dezelfde categorieen in train en test
    for c, cats in categories.items():
        values = df[c].reset_index(drop=True)
        X[c] = pd.Categorical(values.astype(str).where(values.notna()), categories=cats)
    return X


def train_metadata_model(metadata, categories):
    """Train LightGBM op de metadata en geef het getrainde model terug."""
    model = lgb.LGBMClassifier(**LGB_PARAMS)
    model.fit(make_features(metadata, categories), metadata["target"].values)
    return model


def predict_metadata_model(model, metadata, categories):
    """Kans op kwaadaardig per rij van metadata (numpy-array, zelfde volgorde)."""
    return model.predict_proba(make_features(metadata, categories))[:, 1]


def rank_average(*predictions):
    """Combineer voorspellingen via het gemiddelde van hun rangen.

    pAUC kijkt alleen naar de volgorde, en de modellen geven kansen op een
    verschillende schaal. Met rangen tellen beide modellen even zwaar.
    """
    ranks = [rankdata(np.asarray(p)) / len(p) for p in predictions]
    return np.mean(ranks, axis=0)


def pauc_above_tpr(y_true, y_pred, max_fpr=0.2):
    """pAUC boven 80% TPR (zelfde formule als in main.py), tussen 0 en 0.2."""
    auc = roc_auc_score(1 - np.asarray(y_true), -np.asarray(y_pred), max_fpr=max_fpr)
    return 0.5 * max_fpr**2 + (max_fpr - 0.5 * max_fpr**2) / 0.5 * (auc - 0.5)
