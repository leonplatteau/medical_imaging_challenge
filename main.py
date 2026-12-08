import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, auc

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

def calculate_pauc(y_true, y_prob, min_tpr=0.80):
    # Keer zowel de labels als de voorspellingen om
    y_true = 1 - np.asarray(y_true)
    y_prob = 1 - np.asarray(y_prob)

    # Bereken de ROC-curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)

    # We berekenen de oppervlakte tot FPR = 0.20
    max_fpr = 1 - min_tpr

    # Zoek het punt waar FPR = 0.20 wordt bereikt
    stop = np.searchsorted(fpr, max_fpr, side="right")

    # Interpoleer het laatste punt
    tpr_at_max_fpr = np.interp(
        max_fpr,
        fpr[stop - 1:stop + 1],
        tpr[stop - 1:stop + 1],
    )

    partial_fpr = np.append(fpr[:stop], max_fpr)
    partial_tpr = np.append(tpr[:stop], tpr_at_max_fpr)

    # Ruwe partial AUC volgens de officiële metric
    return auc(partial_fpr, partial_tpr)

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

    # Bewaar de volledige trainingsset voor nieuwe sampling per epoch
    train_all = train_metadata.copy()


    print("Training images:", len(train_metadata))
    print("Validation images:", len(val_metadata))
    print("Training class distribution:")
    print(train_metadata["target"].value_counts())

    # 3. Afbeeldingen verkleinen naar 224 x 224
    train_transform = build_transforms(image_size=224, training=True)
    val_transform = build_transforms(image_size=224, training=False)

    # 4. Datasets

    val_dataset = ISICDataset(
        val_metadata,
        data_dir / "train-image.hdf5",
        val_transform,
        training=True,
    )

    # 5. DataLoaders

    val_loader = DataLoader(
        val_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    # 6. Model laden en backbone bevriezen
    model = SkinLesionClassifier().to(device)

    for parameter in model.backbone.parameters():
        parameter.requires_grad = False

    for parameter in model.backbone.fc.parameters():
        parameter.requires_grad = True

    # 7. Class imbalance verwerken
    pos_weight = torch.tensor(
    [20.0],
    dtype=torch.float32,
    device=device,
    )

    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.Adam(
        model.backbone.fc.parameters(),
        lr=0.001,
    )

    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    
    # 8. Meerdere training epochs
    epochs = 3
    best_val_pauc = -float("inf")

    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    for epoch in range(epochs):
        print(f"\n========== Epoch {epoch + 1}/{epochs} ==========")
        pos = train_all[train_all["target"] == 1]

        neg = train_all[train_all["target"] == 0].sample(
            n=len(pos) * 20,
            random_state=42 + epoch,
        )

        epoch_metadata = pd.concat([pos, neg]).sample(
            frac=1,
            random_state=42 + epoch,
        )

        train_dataset = ISICDataset(
            epoch_metadata,
            data_dir / "train-image.hdf5",
            train_transform,
            training=True,
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=64,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
        )
        model.train()
        model.backbone.eval()
        model.backbone.fc.train()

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
        print("Starting validation...")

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

        val_pauc = calculate_pauc(
            targets_array,
            probabilities_array,
            min_tpr=0.80,
        )

        print(f"Epoch {epoch + 1} completed!")
        print("Training loss:", round(average_train_loss, 4))
        print("Validation loss:", round(average_val_loss, 4))
        print("Validation pAUC:", round(val_pauc, 4))

        # 10. Beste model opslaan
        if val_pauc > best_val_pauc:
            best_val_pauc = val_pauc

            checkpoint_path = output_dir / "model.pt"

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "image_size": 224,
                    "best_val_pauc": best_val_pauc,
                    "epoch": epoch + 1,
                },
                checkpoint_path,
            )

            print("Nieuw beste model opgeslagen!")

    print("\nTraining volledig afgerond.")
    print("Beste validatie-pAUC:", best_val_pauc)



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

    args, unknown = parser.parse_known_args()

    if args.mode == "train":
        train(args)
    else:
        make_submission(args)
