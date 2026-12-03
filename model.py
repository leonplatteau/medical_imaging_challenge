from unittest import loader

import torch
from torch import device, nn
from torchgen import model
from torchvision.models import resnet18, ResNet18_Weights

class SkinLesionClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        # TODO: Define a small CNN or adapt a torchvision backbone.
        # TODO: Define a classification head with one output per image.
        # Load pretrained ResNet18 model
        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT)

        # Replace the original classification layer
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, 1)  # Binary classification


    def forward(self, images):
        """Return raw logits.

        Args:
            images: float tensor with shape [B, 3, H, W].

        Returns:
            Float tensor with shape [B], including when B equals 1.
        """
        # TODO: Extract image features.
        # TODO: Apply the classification head.
        # TODO: Return logits with the required shape.
        #
        # Do not apply sigmoid here when using BCEWithLogitsLoss.
        logits = self.backbone(images)

        return logits.squeeze(1)  # Ensure output shape is [B]


def predict(model, loader, device):
    """Generate predictions.

    Returns:
        A tuple (isic_ids, probabilities) containing aligned lists.
        Each probability must be a finite number in [0, 1].
    """
    # TODO: Enable evaluation mode and disable gradient computation.
    # TODO: Compute logits and convert them to probabilities.
    # TODO: Preserve the association between image IDs and predictions.

    # Set model to evaluation mode
    model.eval()

    # Storee image IDs and predictions
    isic_ids = []
    probabilities = []

    # Disable gradient computation
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            ids = batch["isic_id"]
    
            # Compute logits
            logits = model(images)
    
            # Convert logits to probabilities using sigmoid
            probs = torch.sigmoid(logits).cpu().numpy()
    
            # Append results
            isic_ids.extend(ids)
            probabilities.extend(probs)
    return isic_ids, probabilities