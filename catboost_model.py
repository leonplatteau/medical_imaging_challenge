
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_curve, auc

from dataset import read_metadata, split_metadata


DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")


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


def train_catboost():
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Metadata inlezen en dezelfde patiënt-gebaseerde split gebruiken
    metadata = read_metadata(DATA_DIR / "train-metadata.csv")
    train_data, valid_data = split_metadata(metadata)

    # Kolommen verwijderen die niet als modelinput mogen dienen
    excluded_columns = [
        "isic_id",
        "patient_id",
        "target",
        "attribution",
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
    ]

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
