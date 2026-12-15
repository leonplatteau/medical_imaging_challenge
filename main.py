from scipy.stats import rankdata
import argparse
import random
from pathlib import Path
from catboost_model import train_catboost_model, predict_catboost_model
import pickle
from LGBM  import (
    get_categories,
    train_metadata_model,
    predict_metadata_model,
    rank_average,
    pauc_above_tpr,
)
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

IMAGE_WEIGHT = 0.2   # gewicht van EfficientNet in het ensemble
CAT_WEIGHT = 0.3   # gewicht van CatBoost binnen het metadatadeel


def weighted_rank_average(image_preds, tab_preds, image_weight):
    r_img = rankdata(np.asarray(image_preds)) / len(image_preds)
    r_tab = rankdata(np.asarray(tab_preds)) / len(tab_preds)
    return image_weight * r_img + (1 - image_weight) * r_tab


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

    EPOCHS = 10
    NEG_RATIO = 20
    train_all = train_metadata   

    # 3. Afbeeldingen verkleinen naar 224 x 224 (EfficientNet is voorgetraind op 224 px, en details van rand en kleur blijven beter bewaard.)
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

   # 6. Model laden (bevriezen gebeurt in model.py)
    model = SkinLesionClassifier(freeze_backbone=False).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print("Trainable parameters:", sum(p.numel() for p in trainable_params))

    # 7. Class imbalance verwerken
    pos_weight = torch.tensor([float(NEG_RATIO)], device=device)

    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.Adam([
        {"params": model.backbone.parameters(), "lr": 1e-5},
        {"params": model.head.parameters(), "lr": 1e-3},
    ])

    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # 8. Meerdere epochs, elke epoch een nieuwe steekproef goedaardige vlekken
    for epoch in range(1, EPOCHS + 1):
        pos = train_all[train_all["target"] == 1]
        neg = train_all[train_all["target"] == 0].sample(
            n=len(pos) * NEG_RATIO, random_state=42 + epoch)
        epoch_meta = pd.concat([pos, neg]).sample(frac=1, random_state=42 + epoch)

        train_loader = DataLoader(
            ISICDataset(epoch_meta, data_dir / "train-image.hdf5", train_transform, training=True),
            batch_size=64, shuffle=True, num_workers=2, pin_memory=True,
        )

        model.train()
        train_loss = 0.0
        for batch in train_loader:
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

        average_train_loss = train_loss / len(train_loader)
        print(f"Epoch {epoch}/{EPOCHS}: train loss {average_train_loss:.4f}")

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
            "image_size": 224,
        },
        checkpoint_path,
    )

    print("Model saved:", checkpoint_path)

    # 11. Metadata-model (LightGBM) trainen en combineren met het beeldmodel
    print("\nTraining metadata model...")
    categories = get_categories(metadata)
    tab_train, tab_val = split_metadata(metadata, seed=42)   
    tab_model = train_metadata_model(tab_train, categories)

    tab_val_all = pd.Series(
        predict_metadata_model(tab_model, tab_val, categories),
        index=tab_val["isic_id"].values,
    )
    tab_val_preds = tab_val_all.loc[val_metadata["isic_id"].values].values

    # CatBoost (code Rhianna) op dezelfde split
    print("\nTraining CatBoost...")
    cat_model = train_catboost_model(tab_train, tab_val, verbose=0)
    cat_val_all = pd.Series(
        predict_catboost_model(cat_model, tab_val),
        index=tab_val["isic_id"].values,
    )
    cat_val_preds = cat_val_all.loc[val_metadata["isic_id"].values].values
    meta_val = weighted_rank_average(cat_val_preds, tab_val_preds, CAT_WEIGHT)
    print("pAUC EfficientNet:", round(pauc_above_tpr(targets_array, probabilities_array), 4))
    print("pAUC LightGBM    :", round(pauc_above_tpr(targets_array, tab_val_preds), 4))
    print("pAUC CatBoost    :", round(pauc_above_tpr(targets_array, cat_val_preds), 4))
    for cw in [0.0, 0.3, 0.5]:
        meta_val = weighted_rank_average(cat_val_preds, tab_val_preds, cw)
        for w in [0.0, 0.2]:
            combined = weighted_rank_average(probabilities_array, meta_val, w)
            print(f"CatBoost {cw:.0%} in metadata, beeld {w:.0%}: "
                  f"{pauc_above_tpr(targets_array, combined):.4f}")

    # Eindmodel op alle trainingsdata, opslaan voor de submission
    final_tab_model = train_metadata_model(metadata, categories)
    final_cat_model = train_catboost_model(metadata, iterations=cat_model["best_iteration"] + 1, verbose=0)    
    with open(output_dir / "metadata_model.pkl", "wb") as f:
        pickle.dump({
            "model": final_tab_model,
            "categories": categories,
            "catboost": final_cat_model,
        }, f)
    print("Metadata models saved")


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

    # 5. Combineren met het metadata-model
    with open(output_dir / "metadata_model.pkl", "rb") as f:
        saved = pickle.load(f)
    tab_test = pd.Series(
        predict_metadata_model(saved["model"], test_metadata, saved["categories"]),
        index=test_metadata["isic_id"].values,
    )
    ids = submission["isic_id"].values
    cat_test = pd.Series(
        predict_catboost_model(saved["catboost"], test_metadata),
        index=test_metadata["isic_id"].values,
    )
    meta_test = weighted_rank_average(cat_test.loc[ids].values, tab_test.loc[ids].values, CAT_WEIGHT)    
    submission["target"] = weighted_rank_average(
        submission["target"].values, meta_test, IMAGE_WEIGHT
    )
    
    submission.to_csv(output_dir / "submission.csv", index=False)
    submission.to_csv("/kaggle/working/submission.csv", index=False)
    print("Submission saved (image + metadata)")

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
