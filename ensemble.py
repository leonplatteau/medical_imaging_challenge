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

# Ensemble: gewogen gemiddelde
combined["target"] = (
    0.5 * combined["resnet_probability"]
    + 0.5 * combined["catboost_probability"]
)

# Resultaat opslaan
combined[["isic_id", "target"]].to_csv(
    OUTPUT_DIR / "ensemble_validation_predictions.csv",
    index=False
)

print("Ensemble aangemaakt!")
print(combined.head())
print("Aantal gecombineerde voorspellingen:", len(combined))