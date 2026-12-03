import torch
from torch import nn
from torchvision import models

# Supported ConvNeXt variants (torchvision builders).
_VARIANTS = {
    "tiny": models.convnext_tiny,
    "small": models.convnext_small,
    "base": models.convnext_base,
}

class SkinLesionClassifier(nn.Module):
    """ConvNeXt backbone with a single-logit head for malignant vs benign.

    All arguments have defaults, so SkinLesionClassifier() keeps working
    exactly as the other files call it.

    Args:
        variant: "tiny", "small" or "base". - "tiny" should be the first attempt 
        and only if decided that we're optimising with this backbone, "small" or "base" should be called
        pretrained: load ImageNet-1k weights (needs internet the first time).
        drop_path: stochastic depth probability (regularisation).
    """
    def __init__(self):
        super().__init__()

        # TODO: Define a small CNN or adapt a torchvision backbone.
        # TODO: Define a classification head with one output per image.
        if variant not in _VARIANTS:
            raise ValueError(f"Unknown variant '{variant}', choose from {list(_VARIANTS)}")

        self.config = {
            "variant": variant,
            "drop_path": drop_path,
        }

        builder = _VARIANTS[variant]
        weights = "IMAGENET1K_V1" if pretrained else None

        try:
            self.backbone = builder(weights=weights, stochastic_depth_prob=drop_path)
        except Exception as error:
            # Typical cause: no internet on the machine (e.g. Kaggle without internet).
            print(f"WARNING: could not load pretrained weights ({error}).")
            print("WARNING: continuing with RANDOM initialisation.")
            self.backbone = builder(weights=None, stochastic_depth_prob=drop_path)

        # torchvision ConvNeXt head: classifier = [LayerNorm2d, Flatten, Linear(C, 1000)].
        # Keep the LayerNorm and Flatten (they belong to the pretrained features),
        # and replace only the final linear layer by one with a single output.
        in_features = self.backbone.classifier[2].in_features
        self.backbone.classifier[2] = nn.Linear(in_features, 1)

        # Compatibility alias: main.py freezes/optimises `model.backbone.fc`
        # (written for a ResNet). Here `fc` simply points to the new head.
        self.backbone.fc = self.backbone.classifier[2]

    def head_parameters(self):
        """Parameters of the new classification layer."""
        return self.backbone.classifier[2].parameters()

    def backbone_parameters(self):
        """All pretrained parameters (everything except the new head)."""
        head_ids = {id(p) for p in self.head_parameters()}
        return [p for p in self.backbone.parameters() if id(p) not in head_ids]
        raise NotImplementedError("TODO: define model layers")

    def forward(self, images):
        """Return raw logits.

        Args:
            images: float tensor with shape [B, 3, H, W].

        Returns:
            Float tensor with shape [B], including when B equals 1.
        """
        # TODO: Extract image features.
        # TODO: Apply the classification head.
        logits = self.backbone(images)  # [B, 1]
        # TODO: Return logits with the required shape.
        #
        # Do not apply sigmoid here when using BCEWithLogitsLoss.
        return logits.reshape(-1)  # [B], also for B == 1

def predict(model, loader, device):
    """Generate predictions.

Returns:
      A tuple (isic_ids, probabilities) containing aligned lists.
      Each probability must be a finite number in [0, 1].
  """
  # TODO: Enable evaluation mode and disable gradient computation.
  # TODO: Compute logits and convert them to probabilities.
  # TODO: Preserve the association between image IDs and predictions.

    model.eval()

    isic_ids = []
    probabilities = []

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)

            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images)

            batch_probabilities = torch.sigmoid(logits.float())

            if not torch.isfinite(batch_probabilities).all():
                raise ValueError("Model produced non-finite probabilities")

            isic_ids.extend(list(batch["isic_id"]))
            probabilities.extend(batch_probabilities.cpu().tolist())

    return isic_ids, probabilities