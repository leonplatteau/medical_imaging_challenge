
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_curve, auc

from dataset import read_metadata, split_metadata


DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(exist_ok=True)
excluded_columns = [
    "isic_id",
    "patient_id",
    "target",
    "copyright_license",
    "lesion_id",
    "iddx_full",
    "iddx_1",
    "iddx_2",
    "iddx_3",
    "iddx_4",
    "iddx_5",
    "mel_mitotic_index",
    "mel_thick_mm",
    "tbp_lv_dnn_lesion_confidence",   # NIEUW: tov model Rhianna want staat alleen in train, niet in test
]

def calculate_pauc(y_true, y_prob, min_tpr=0.80):
    y_true = 1 - np.asarray(y_true)
    y_prob = 1 - np.asarray(y_prob)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    max_fpr = 1 - min_tpr
    stop = np.searchsorted(fpr, max_fpr, side="right")

    tpr_at_max_fpr = np.interp(
        max_fpr,
        fpr[stop - 1:stop + 1],
        tpr[stop - 1:stop + 1],
    )

    partial_fpr = np.append(fpr[:stop], max_fpr)
    partial_tpr = np.append(tpr[:stop], tpr_at_max_fpr)

    return auc(partial_fpr, partial_tpr)


class OfficialPaucMetric:
    def is_max_optimal(self):
        return True

    def evaluate(self, approxes, target, weight):
        logits = np.asarray(approxes[0])
        probabilities = 1 / (1 + np.exp(-logits))

        score = calculate_pauc(target, probabilities)

        return score, 1.0

    def get_final_error(self, error, weight):
        return error

def prepare_features(data, feature_columns, categorical_features):
    """Selecteer de features; ontbrekende categorische waarden -> 'Missing'.

    NIEUW: patientcontext ('ugly duckling') per numerieke kolom.
    """
    missing = [c for c in feature_columns if c not in data.columns]
    if missing:
        raise ValueError(f"Kolommen ontbreken in de data: {missing}")

    X = data[feature_columns].copy()
    for column in categorical_features:
        X[column] = X[column].fillna("Missing").astype(str)

    # Patientcontext: hoe sterk wijkt deze vlek af van de andere vlekken
    # van dezelfde patient? (z-score per patient)
    patients = data["patient_id"]
    numeric_columns = [c for c in feature_columns if c not in categorical_features]
    for column in numeric_columns:
        values = pd.to_numeric(X[column], errors="coerce")
        mean = values.groupby(patients).transform("mean")
        std = values.groupby(patients).transform("std")
        X[column + "_patient_z"] = (values - mean) / (std + 1e-6)
    X["patient_n_lesions"] = patients.groupby(patients).transform("count")

    return X


def train_catboost_model(train_data, valid_data=None, iterations=500, verbose=100):   
    """Train CatBoost met een vast aantal iteraties (voor gebruik vanuit main.py)."""
    feature_columns = [
        column for column in train_data.columns
        if column not in excluded_columns
    ]
    categorical_features = train_data[feature_columns].select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    model = CatBoostClassifier(
        iterations=iterations,
        depth=7,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric=OfficialPaucMetric(),
        auto_class_weights="Balanced",
        random_seed=42,
        verbose=verbose,
        allow_writing_files=False,
        thread_count=-1,
    )
    model.fit(
        prepare_features(train_data, feature_columns, categorical_features),
        train_data["target"],
        cat_features=categorical_features,
        eval_set=(prepare_features(valid_data, feature_columns, categorical_features), valid_data["target"]) if valid_data is not None else None,
        early_stopping_rounds=75 if valid_data is not None else None,
    )
    return {
        "model": model,
        "feature_columns": feature_columns,
        "categorical_features": categorical_features,
        "best_iteration": model.best_iteration_,
    }


def predict_catboost_model(catboost, data):
    """Kans op kwaadaardig per rij van data (zelfde volgorde)."""
    X = prepare_features(
        data, catboost["feature_columns"], catboost["categorical_features"]
    )
    return catboost["model"].predict_proba(X)[:, 1]

def train_catboost():
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Metadata inlezen en dezelfde patiënt-gebaseerde split gebruiken
    metadata = read_metadata(DATA_DIR / "train-metadata.csv")
    train_data, valid_data = split_metadata(metadata)


    feature_columns = [
        column for column in metadata.columns
        if column not in excluded_columns
    ]

    X_train = train_data[feature_columns].copy()
    X_valid = valid_data[feature_columns].copy()

    y_train = train_data["target"]
    y_valid = valid_data["target"]

    # Categorische kolommen automatisch herkennen
    categorical_features = X_train.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    # CatBoost kan ontbrekende numerieke waarden verwerken.
    # Categorische ontbrekende waarden vervangen we door een tekstwaarde.
    for column in categorical_features:
        X_train[column] = X_train[column].fillna("Missing").astype(str)
        X_valid[column] = X_valid[column].fillna("Missing").astype(str)

    print("Aantal trainingsrijen:", len(X_train))
    print("Aantal validatierijen:", len(X_valid))
    print("Aantal features:", len(feature_columns))
    print("Categorische features:", categorical_features)
    print("Positieve trainingsgevallen:", int(y_train.sum()))
    print("Positieve validatiegevallen:", int(y_valid.sum()))

    model = CatBoostClassifier(
        iterations=500,
        depth=7,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric=OfficialPaucMetric(),
        auto_class_weights="Balanced",
        random_seed=42,
        verbose=100,
        allow_writing_files=False,
        thread_count=-1,
    )

    model.fit(
        X_train,
        y_train,
        cat_features=categorical_features,
        eval_set=(X_valid, y_valid),
        early_stopping_rounds=75,
        verbose=100,
    )

    # Evaluatie met de officiële pAUC-berekening
    probabilities = model.predict_proba(X_valid)[:, 1]
    score = calculate_pauc(y_valid, probabilities)

    print("\nBeste iteratie:", model.best_iteration_)
    print("Validatie pAUC:", score)

    model.save_model(OUTPUT_DIR / "catboost_model.cbm")
    print("Model opgeslagen in outputs/catboost_model.cbm")


if __name__ == "__main__":
    train_catboost()
