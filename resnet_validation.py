import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from pathlib import Path

from dataset import read_metadata, split_metadata, build_transforms, ISICDataset
from model import SkinLesionClassifier

# Paden
DATA_DIR = Path("/kaggle/input/competitions/isic-2024-challenge")
OUTPUT_DIR = Path("/kaggle/working/outputs")

# GPU selecteren
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# 1. Exact dezelfde validatiesplit maken
metadata = read_metadata(DATA_DIR / "train-metadata.csv", training=True)
_, val_metadata = split_metadata(metadata, seed=42)

print("Validatieafbeeldingen:", len(val_metadata))
print("Positieve gevallen:", int(val_metadata["target"].sum()))

# 2. Opgeslagen ResNet18-model laden
checkpoint = torch.load(
    OUTPUT_DIR / "model.pt",
    map_location=device
)

model = SkinLesionClassifier().to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# 3. Validatiedataset aanmaken
transform = build_transforms(
    image_size=checkpoint["image_size"],
    training=False
)

val_dataset = ISICDataset(
    val_metadata,
    DATA_DIR / "train-image.hdf5",
    transform,
    training=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

# 4. Voorspellingen maken
all_ids = []
all_probabilities = []

with torch.no_grad():
    for batch in val_loader:
        images = batch["image"].to(device)
        logits = model(images)
        probabilities = torch.sigmoid(logits).cpu().numpy()

        all_ids.extend(batch["isic_id"])
        all_probabilities.extend(probabilities)

# 5. Voorspellingen en echte labels opslaan
resnet_predictions = pd.DataFrame({
    "isic_id": all_ids,
    "resnet_probability": all_probabilities
})

resnet_predictions = resnet_predictions.merge(
    val_metadata[["isic_id", "target"]],
    on="isic_id",
    how="left",
    validate="one_to_one"
)

resnet_predictions.to_csv(
    OUTPUT_DIR / "resnet_validation_predictions.csv",
    index=False
)

print("ResNet18-validatievoorspellingen opgeslagen!")
print(resnet_predictions.head())
print("Aantal voorspellingen:", len(resnet_predictions))