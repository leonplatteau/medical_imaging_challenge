import argparse
import random
import math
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

    # 3. Afbeeldingen verkleinen naar 128 x 128
    train_transform = build_transforms(image_size=128, training=True)
    val_transform = build_transforms(image_size=128, training=False)

    # 4. Datasets
    train_dataset = ISICDataset(
        train_metadata,
        Path("/kaggle/temp/train-image.hdf5"),
        train_transform,
        training=True,
    )

    val_dataset = ISICDataset(
        val_metadata,
        Path("/kaggle/temp/train-image.hdf5"),
        val_transform,
        training=True,
    )

    # 5. DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=64,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )

    # 6. Model laden en backbone bevriezen
    if args.version == "v1":
        model = SkinLesionClassifier().to(device)

        for parameter in model.backbone.parameters():
            parameter.requires_grad = False

        for parameter in model.backbone.fc.parameters():
            parameter.requires_grad = True
    else:
        model = SkinLesionClassifier(
            variant=args.variant,
            drop_path=args.drop_path,
            weights_source=args.weights_source,
            head_dropout=args.head_dropout,
        ).to(device)          # backbone blijft ontdooid
        if args.freeze_backbone:                      # NIEUW: controle-experiment
            for parameter in model.backbone.parameters():
                 parameter.requires_grad = False
        
            for parameter in model.backbone.fc.parameters():
                parameter.requires_grad = True
    # 7. Class imbalance verwerken
    negatives = (train_metadata["target"] == 0).sum()
    positives = (train_metadata["target"] == 1).sum()

    pos_weight = torch.tensor(
        [negatives / positives],
        dtype=torch.float32,
        device=device,
    )

    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    scheduler = None
    if args.version == "v1":
        optimizer = torch.optim.Adam(
            model.backbone.fc.parameters(),
            lr=0.001,
        )
    else:
        optimizer = torch.optim.AdamW(
            model.param_groups(
                lr_head=args.lr_head,
                lr_backbone=args.lr_backbone,
                weight_decay=args.weight_decay,
                layer_decay=args.layer_decay,
            )
        )
        # warmup (5%) + cosine, per stap. Werkt nu voor 1 epoch; bij een epoch-loop
        # wordt total_steps = epochs * len(train_loader).
        total_steps = len(train_loader)
        warmup_steps = max(1, int(0.05 * total_steps))

        def lr_lambda(step):
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return max(0.01, 0.5 * (1 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # 8. Eén training epoch
    print("\nStarting training...")

    model.train()
    if args.version == "v1":
        model.backbone.eval()
        model.backbone.fc.train()

    elif args.freeze_backbone:                            # NIEUW
        model.backbone.eval()                             # geen drop-path in bevroren features
        model.backbone.fc.train()
        for module in model.backbone.modules():           # head-dropout moet actief blijven
            if isinstance(module, torch.nn.Dropout):
                module.train()

    train_loss = 0.0
    skipped_steps = 0        # NIEUW
    positives_seen = 0       # NIEUW
    recent_loss = 0.0        # NIEUW

    for batch_number, batch in enumerate(train_loader):
        images = batch["image"].to(device)
        targets = batch["target"].to(device)

        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scale_before = scaler.get_scale()                 # NIEUW
        scaler.update()
        if scaler.get_scale() < scale_before:             # NIEUW: scaler halveert bij inf/nan
            skipped_steps += 1
        if scheduler is not None:
            scheduler.step()

        loss_value = loss.item()                          # was: train_loss += loss.item()
        train_loss += loss_value
        recent_loss += loss_value                         # NIEUW
        positives_seen += int(targets.sum().item())       # NIEUW

        if (batch_number + 1) % 10 == 0:
            print(
                f"Training batch {batch_number + 1}/{len(train_loader)}"
                f" | avg loss {train_loss / (batch_number + 1):.4f}"
                f" | last 10: {recent_loss / 10:.4f}"
                f" | scale {scaler.get_scale():.0f}"
                f" | skipped {skipped_steps}"
                f" | positives seen {positives_seen}"
            )
            recent_loss = 0.0                             # NIEUW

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

            probabilities = torch.sigmoid(logits.float())

            val_loss += loss.item()
            all_targets.extend(targets.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

    average_val_loss = val_loss / len(val_loader)

    targets_array = np.array(all_targets)
    probabilities_array = np.array(all_probabilities)
    np.save(output_dir / "val_targets.npy", targets_array)
    np.save(output_dir / "val_probabilities.npy", probabilities_array)

    # Labels omkeren EN scores omkeren: benigne wordt de "positieve" klasse
    sklearn_value = roc_auc_score(
        1 - targets_array.astype(int),
        -probabilities_array,
        max_fpr=0.20,
    )

    # Omrekening naar de competitieschaal (0 tot 0,2), zoals de officiële metriek
    val_pauc = 0.02 + 0.36 * (sklearn_value - 0.5)

    print("\nTraining completed!")
    print("Training loss:", round(average_train_loss, 4))
    print("Validation loss:", round(average_val_loss, 4))
    print("Validation pAUC:", round(val_pauc, 4))
    print("Validation sklearn value:", round(sklearn_value, 4))

    # 10. Model opslaan
    checkpoint_path = output_dir / "model.pt"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "image_size": 128,
            "model_config": model.config,
            "version": args.version,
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

    model = SkinLesionClassifier(
        **checkpoint.get("model_config", {}), pretrained=False
    ).to(device)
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
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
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
    parser.add_argument("--version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--variant", choices=["tiny", "small", "base"], default="tiny")
    parser.add_argument("--weights-source", choices=["torchvision", "timm_in22k"], default="timm_in22k")
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--layer-decay", type=float, default=None)   # bv. 0.8
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--drop-path", type=float, default=0.1)
    parser.add_argument("--head-dropout", type=float, default=0.2)
    parser.add_argument("--freeze-backbone", action="store_true")

    args = parser.parse_args()

    if args.mode == "train":
        train(args)
    else:
        make_submission(args)
