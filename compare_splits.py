import pandas as pd
from dataset import read_metadata, split_metadata

metadata = read_metadata("data/train-metadata.csv", training=True)


# Dezelfde split opnieuw maken
_, validation = split_metadata(metadata, seed=42)

# Resultaat controleren
print("Aantal validatieafbeeldingen:", len(validation))
print("Aantal positieve gevallen:", int(validation["target"].sum()))
print("Eerste 5 validatie-ID's:")
print(validation["isic_id"].head().tolist())