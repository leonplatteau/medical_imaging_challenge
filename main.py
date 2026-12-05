import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from dataset import (
    read_metadata,
    split_metadata,
    build_transforms,
    ISICDataset,
)
from model import SkinLesionClassifier, predict


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(args):
    set_seed(42)

    data_dir = Path(args.data_dir)
    output_dir = Path("/kaggle/working/outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. GPU selecteren
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 2. Volledige metadata inlezen en splitsen
    metadata = read_metadata(data_dir / "train-metadata.csv", training=True)
    train_metadata, val_metadata = split_metadata(metadata, seed=42)

    print("Training images:", len(train_metadata))
    print("Validation images:", len(val_metadata))
    print("Training class distribution:")
    print(train_metadata["target"].value_counts())

    # Ondersampling: alle kwaadaardige + 20x zoveel goedaardige (veel sneller)
    pos = train_metadata[train_metadata["target"] == 1]
    neg = train_metadata[train_metadata["target"] == 0].sample(n=len(pos) * 20, random_state=42)
    train_metadata = pd.concat([pos, neg]).sample(frac=1, random_state=42)
    print("After undersampling:", len(train_metadata))

    # 3. Afbeeldingen verkleinen naar 128 x 128
    train_transform = build_transforms(image_size=128, training=True)
    val_transform = build_transforms(image_size=128, training=False)

    # 4. Datasets
    train_dataset = ISICDataset(
        train_metadata,
        data_dir / "train-image.hdf5",
        train_transform,
        training=True,
    )

    val_dataset = ISICDataset(
        val_metadata,
        data_dir / "train-image.hdf5",
        val_transform,
        training=True,
    )

    # 5. DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

   # 6. Model laden (bevriezen gebeurt in model.py)
    model = SkinLesionClassifier(freeze_backbone=False).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print("Trainable parameters:", sum(p.numel() for p in trainable_params))

    # 7. Class imbalance verwerken
    negatives = (train_metadata["target"] == 0).sum()
    positives = (train_metadata["target"] == 1).sum()

    pos_weight = torch.tensor(
        [negatives / positives],
        dtype=torch.float32,
        device=device,
    )

    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.Adam([
        {"params": model.backbone.parameters(), "lr": 1e-5},
        {"params": model.head.parameters(), "lr": 1e-3},
    ])

    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # 8. Eén training epoch
    model.train()

    train_loss = 0.0

    for batch_number, batch in enumerate(train_loader):
        images = batch["image"].to(device)
        targets = batch["target"].to(device)

        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item()

        if (batch_number + 1) % 100 == 0:
            print(
                f"Training batch {batch_number + 1}/{len(train_loader)}"
            )

    average_train_loss = train_loss / len(train_loader)

    # 9. Validatie
    print("\nStarting validation...")

    model.eval()
    all_targets = []
    all_probabilities = []
    val_loss = 0.0

    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            targets = batch["target"].to(device)

            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            probabilities = torch.sigmoid(logits)

            val_loss += loss.item()
            all_targets.extend(targets.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

    average_val_loss = val_loss / len(val_loader)

    targets_array = np.array(all_targets)
    probabilities_array = np.array(all_probabilities)

    max_fpr = 0.2
    auc = roc_auc_score(1 - targets_array, -probabilities_array, max_fpr=max_fpr)
    val_pauc = 0.5 * max_fpr**2 + (max_fpr - 0.5 * max_fpr**2) / 0.5 * (auc - 0.5)

    print("\nTraining completed!")
    print("Training loss:", round(average_train_loss, 4))
    print("Validation loss:", round(average_val_loss, 4))
    print("Validation pAUC:", round(val_pauc, 4))

    # 10. Model opslaan
    checkpoint_path = output_dir / "model.pt"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "image_size": 128,
        },
        checkpoint_path,
    )

    print("Model saved:", checkpoint_path)


def make_submission(args):
    data_dir = Path(args.data_dir)
    output_dir = Path("/kaggle/working/outputs")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 1. Opgeslagen model laden
    checkpoint = torch.load(
        output_dir / "model.pt",
        map_location=device,
    )

    model = SkinLesionClassifier().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 2. Testmetadata en dataset
    test_metadata = read_metadata(
        data_dir / "test-metadata.csv",
        training=False,
    )

    transform = build_transforms(
        image_size=checkpoint["image_size"],
        training=False,
    )

    test_dataset = ISICDataset(
        test_metadata,
        data_dir / "test-image.hdf5",
        transform,
        training=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    # 3. Voorspellingen maken
    print("Generating predictions...")

    isic_ids, probabilities = predict(model, test_loader, device)

    predictions = pd.DataFrame({
        "isic_id": isic_ids,
        "target": probabilities,
    })

    # 4. Volgorde van sample submission behouden
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    submission = sample[["isic_id"]].merge(
        predictions,
        on="isic_id",
        how="left",
    )

    if submission["target"].isna().any():
        raise ValueError("Some test images have no prediction.")

    submission.to_csv(
        output_dir / "submission.csv",
        index=False,
    )

    print("Submission saved:", output_dir / "submission.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["train", "predict"],
        default="train",
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/kaggle/input/competitions/isic-2024-challenge"),
    )

    args = parser.parse_args()

    if args.mode == "train":
        train(args)
    else:
        make_submission(args)
