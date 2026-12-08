
import pandas as pd
import numpy as np
from pathlib import Path

OUTPUT_DIR = Path("/kaggle/working/outputs")

# Beide validatievoorspellingen inladen
resnet = pd.read_csv(OUTPUT_DIR / "resnet_validation_predictions.csv")
catboost = pd.read_csv(OUTPUT_DIR / "catboost_validation_predictions.csv")

# Voorspellingen combineren op basis van isic_id
combined = resnet.merge(
    catboost,
    on="isic_id",
    suffixes=("_resnet", "_catboost"),
    validate="one_to_one"
)

# Beste ensembleverhouding zoeken
best_pauc = -1
best_resnet_weight = 0
best_catboost_weight = 0

for resnet_weight in np.arange(0, 1.01, 0.01):
    catboost_weight = 1 - resnet_weight

    ensemble_predictions = (
        resnet_weight * combined["resnet_probability"]
        + catboost_weight * combined["catboost_probability"]
    )

    score = calculate_pauc(
        combined["target_resnet"].values,
        ensemble_predictions.values
    )

    if score > best_pauc:
        best_pauc = score
        best_resnet_weight = resnet_weight
        best_catboost_weight = catboost_weight

# Ensemble maken met de beste verhouding
combined["target"] = (
    best_resnet_weight * combined["resnet_probability"]
    + best_catboost_weight * combined["catboost_probability"]
)

# Resultaat opslaan
combined[["isic_id", "target"]].to_csv(
    OUTPUT_DIR / "ensemble_validation_predictions.csv",
    index=False
)

print("Ensemble aangemaakt!")
print(f"Beste ResNet-verhouding: {best_resnet_weight:.0%}")
print(f"Beste CatBoost-verhouding: {best_catboost_weight:.0%}")
print(f"Beste validatie-pAUC: {best_pauc:.6f}")
print(combined.head())
print("Aantal gecombineerde voorspellingen:", len(combined))
