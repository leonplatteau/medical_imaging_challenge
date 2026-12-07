from pathlib import Path
import os
import pandas as pd
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedGroupKFold
from torchvision import transforms
import io
import h5py
import torch
from PIL import Image

def read_metadata(path, training=True):
    """Read metadata and return a pandas DataFrame.

    Required columns:
        Training: isic_id, patient_id, target
        Test: isic_id
    """
    # TODO: Read the CSV file.
    metadata = pd.read_csv(path)
    # TODO: Check required columns and missing identifiers.
    if training:
        required_columns = ["isic_id", "patient_id", "target"]
        identifier_columns = ["isic_id", "patient_id"]
    else:
        required_columns = ["isic_id"]
        identifier_columns = ["isic_id"]

    for column in required_columns:
        if column not in metadata.columns:
            raise ValueError(f"Missing required column: {column}")

    for column in identifier_columns:
        if metadata[column].isna().any():
            raise ValueError(f"Missing identifier in column: {column}")


    
    # TODO: Check that training targets contain only 0 and 1.
    if training:
        if metadata["target"].isna().any():
            raise ValueError("Training targets contain missing values")
    
        for target in metadata["target"]:
            if target != 0 and target != 1:
                raise ValueError("Training targets must contain only 0 and 1")
    return metadata

def split_metadata(metadata, seed=42):
    """Return training and validation DataFrames.

    Requirements:
        - No patient appears in both splits.
        - Both splits contain both target classes.
        - Every input row belongs to exactly one split.
        - The split is reproducible.
    """
    # TODO: Split the data using patient_id as the grouping variable.
    # Hint: Consider sklearn.model_selection.StratifiedGroupKFold.

    splitter = StratifiedGroupKFold(
        n_splits=5, #split data in 5 folds
        shuffle=True,
        random_state=seed,) #split reproducible

    training_indices, validation_indices = next(
        splitter.split(
            metadata,
            metadata["target"],
            groups=metadata["patient_id"],)) 

    training = metadata.iloc[training_indices].copy()
    validation = metadata.iloc[validation_indices].copy()

    # TODO: Check patient overlap and class distributions.
    training_patients = set(training["patient_id"])
    validation_patients = set(validation["patient_id"])

    if training_patients.intersection(validation_patients):
        raise RuntimeError("A patient appears in both splits") #check overlap

    if training["target"].nunique() != 2: #check if train split contain both classes 
        raise RuntimeError("Training split does not contain both target classes")

    if validation["target"].nunique() != 2: #check if val split contain both classes 
        raise RuntimeError("Validation split does not contain both target classes")

    if len(training) + len(validation) != len(metadata):
        raise RuntimeError("The splits do not contain every input row exactly once")
    
    return training, validation




def build_transforms(image_size=224, training=True):
    """Return a transform mapping an RGB PIL image to a tensor [3, H, W]."""
    # TODO: Resize the image.
    transform_steps = [transforms.Resize((image_size, image_size))]
    # TODO: Apply augmentation only during training.
    if training:
            transform_steps.append(transforms.RandomHorizontalFlip()) #flips image horizontally with 50% probability
            transform_steps.append(transforms.RandomVerticalFlip()) #flips image vertically (50% probability)
            transform_steps.append(transforms.RandomRotation(20)) #rotates image in random angle between -20 and 20 degrees 

    # TODO: Convert to a tensor and normalize.
    transform_steps.extend([transforms.ToTensor(),transforms.Normalize(
            mean=(0.485, 0.456, 0.406), #RGB mean values for normalization
            std=(0.229, 0.224, 0.225),),])
    return transforms.Compose(transform_steps)


class ISICDataset(Dataset):
    """Load images from a competition HDF5 file.

    Each item must contain:
        image: float32 tensor with shape [3, H, W]
        isic_id: string

    Training items must also contain:
        target: scalar float32 tensor

    After batching, images have shape [B, 3, H, W] and targets have
    shape [B].
"""


    def __init__(self, metadata, image_path, transform, training=True):
        self.metadata = metadata.reset_index(drop=True).copy()
        self.image_path = Path(image_path)
        self.transform = transform
        self.training = training

        self._h5_file = None
        self._h5_pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5_file"] = None
        state["_h5_pid"] = None
        return state

    def __len__(self):
        return len(self.metadata)

    def _get_h5_file(self):
        pid = os.getpid()

        # Open het bestand alleen bij de eerste afbeelding van deze worker.
        if self._h5_file is None or self._h5_pid != pid:
            self._h5_file = h5py.File(self.image_path, "r")
            self._h5_pid = pid

        return self._h5_file
    
    def __getitem__(self, index):
        row = self.metadata.iloc[index]
        isic_id = str(row["isic_id"])

        # TODO: Open the HDF5 file using h5py.File.
        # TODO: Read the encoded image bytes using isic_id as the key.

        image_bytes = self._get_h5_file()[isic_id][()]
        if not isinstance(image_bytes, bytes):
            image_bytes = image_bytes.tobytes()

        # Hint: Decode the bytes using io.BytesIO and PIL.Image.
        # TODO: Convert the image to RGB and apply self.transform.
        with Image.open(io.BytesIO(image_bytes)) as pil_image:
                image = pil_image.convert("RGB")
        image = self.transform(image)
        # TODO: Return a dictionary following the contract above.
        item = {"image": image,"isic_id": isic_id}
        # Include target only when self.training is True.
        if self.training==True:
            item["target"] = torch.tensor(row["target"],dtype=torch.float32)
            
        # Use a context manager for the HDF5 file. Do not share an
        # open file handle between DataLoader workers.
        return item

   

