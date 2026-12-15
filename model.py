import torch
from torch import nn
from torchvision import models

import torch
from torch import device, nn
from torchgen import model
from torchvision.models import resnet18, ResNet18_Weights

class SkinLesionClassifier(nn.Module):
    def __init__(self, pretrained=True, freeze_backbone=True):
        super().__init__()
        self.freeze_backbone = freeze_backbone

        # TODO: Define a small CNN or adapt a torchvision backbone.
        # EfficientNet-B0, voorgetraind op ImageNet
        net = models.efficientnet_b0(weights=None)
        if pretrained:
            net.load_state_dict(torch.load("/kaggle/input/datasets/larsblondeel/efficientnet/efficientnet_b0_rwightman-7f5810bc.pth", map_location="cpu"))  

        self.backbone = nn.Sequential(
            net.features,    # convolutieblokken     -> [B, 1280, h, w]
            net.avgpool,     # gemiddelde per kanaal -> [B, 1280, 1, 1]
            nn.Flatten(1),   # platslaan             -> [B, 1280]
        )
        num_features = net.classifier[1].in_features  # = 1280

        # TODO: Define a classification head with one output per image.
        self.head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(num_features, 1),
        )

        # Backbone bevriezen: enkel de head wordt getraind
        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def train(self, mode=True):
        # Bevroren backbone altijd in eval-modus houden,
        # zodat BatchNorm-statistieken niet aangepast worden
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, images):
        """Return raw logits.

        Args:
            images: float tensor with shape [B, 3, H, W].

        Returns:
            Float tensor with shape [B], including when B equals 1.
        """
        # TODO: Extract image features.
        features = self.backbone(images)   # [B, 3, H, W] -> [B, 1280]

        # TODO: Apply the classification head.
        logits = self.head(features)       # [B, 1280] -> [B, 1]

        # TODO: Return logits with the required shape.
        # Do not apply sigmoid here when using BCEWithLogitsLoss.
        return logits.squeeze(1)           # [B, 1] -> [B]


def predict(model, loader, device):
    """Generate predictions.

    Returns:
        A tuple (isic_ids, probabilities) containing aligned lists.
        Each probability must be a finite number in [0, 1].
    """
    # TODO: Enable evaluation mode and disable gradient computation.
    model.eval()
    isic_ids = []
    probabilities = []

    with torch.no_grad():
        for batch in loader:
            # TODO: Compute logits and convert them to probabilities.
            images = batch["image"].to(device)
            logits = model(images)
            probs = torch.sigmoid(logits)

            # TODO: Preserve the association between image IDs and predictions.
            isic_ids.extend(batch["isic_id"])
            probabilities.extend(probs.float().cpu().numpy().tolist())

    return isic_ids, probabilities
