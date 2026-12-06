import torch
from torch import nn
from torchvision import models

# Supported ConvNeXt variants (torchvision builders).
_VARIANTS = {
    "tiny": models.convnext_tiny,
    "small": models.convnext_small,
    "base": models.convnext_base,
}
def _build_timm(self, variant, pretrained, drop_path, head_dropout):
    try:
        import timm
    except ImportError as error:
        raise ImportError("timm is not installed (pip install timm)") from error
    name = _TIMM_NAMES[variant]

# ConvNeXt met ImageNet-22k pretraining (daarna gefinetuned op ImageNet-1k)
_TIMM_NAMES = {
    "tiny": "convnext_tiny.fb_in22k_ft_in1k",
    "small": "convnext_small.fb_in22k_ft_in1k",
    "base": "convnext_base.fb_in22k_ft_in1k",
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
    def __init__(self, variant="tiny", pretrained=True, drop_path=0.1,
             weights_source="torchvision", head_dropout=0.0):
        super().__init__()

        # TODO: Define a small CNN or adapt a torchvision backbone.
        # TODO: Define a classification head with one output per image.
        if variant not in _VARIANTS:
            raise ValueError(f"Unknown variant '{variant}', choose from {list(_VARIANTS)}")
        if weights_source not in ("torchvision", "timm_in22k"):
            raise ValueError("weights_source must be 'torchvision' or 'timm_in22k'")

        self.config = {
            "variant": variant,
            "drop_path": drop_path,
            "weights_source": weights_source,
            "head_dropout": head_dropout,
        }

        builder = _VARIANTS[variant]
        weights = "IMAGENET1K_V1" if pretrained else None
        # NIEUW: timm-path (ImageNet-22k weights)
        if weights_source == "timm_in22k":
            self._build_timm(variant, pretrained, drop_path, head_dropout)
            return
        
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

    # NIEUW: dropout right before linear layer (only if head_dropout > 0)
        if head_dropout > 0:
            self.backbone.classifier.insert(2, nn.Dropout(head_dropout))

        # Compatibility alias: main.py freezes/optimises `model.backbone.fc`
        # (written for a ResNet). Here `fc` simply points to the new head.
        self.backbone.fc = self.backbone.classifier[-1]


    def _build_timm(self, variant, pretrained, drop_path, head_dropout):
        if timm is None:
            raise ImportError("timm is not installed (pip install timm)")
        name = _TIMM_NAMES[variant]
        kwargs = dict(num_classes=1, drop_path_rate=drop_path, drop_rate=head_dropout)
        try:
            self.backbone = timm.create_model(name, pretrained=pretrained, **kwargs)
        except Exception as error:
            print(f"WARNING: could not load pretrained weights ({error}).")
            print("WARNING: continuing with RANDOM initialisation.")
            self.backbone = timm.create_model(name, pretrained=False, **kwargs)
        self.backbone.fc = self.backbone.get_classifier()   # alias, such as in the torchvision-branch

    def head_parameters(self):
        """Parameters of the new classification layer."""
        return self.backbone.fc.parameters()

    @staticmethod
    def _layer_level(name):
        """Level 0 (stem) t/m 4 (last stage); works for torchvision and timm."""
        parts = name.split(".")                    # parts[0] == "backbone"
        if parts[1] == "features":                 # torchvision
            i = int(parts[2])
            return 0 if i == 0 else 1 if i == 1 else i // 2 + 1
        if parts[1] == "stem":                     # timm
            return 0
        if parts[1] == "stages":
            return int(parts[2]) + 1
        return 4                                   # final norm e.d.

    def param_groups(self, lr_head, lr_backbone, weight_decay=0.05, layer_decay=None):
        """Optimizer-groepen met aparte LR voor kop en backbone,
        optioneel layer-wise LR decay, en geen weight decay op bias/norm/layer-scale."""
        head_ids = {id(p) for p in self.head_parameters()}
        groups = {}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if id(p) in head_ids:
                lr = lr_head
            elif layer_decay is None:
                lr = lr_backbone
            else:
                lr = lr_backbone * layer_decay ** (4 - min(self._layer_level(name), 4))
            no_decay = (p.ndim <= 1 or name.endswith(".bias")
                        or "layer_scale" in name or "gamma" in name)
            wd = 0.0 if no_decay else weight_decay
            groups.setdefault((lr, wd), []).append(p)
        return [{"params": ps, "lr": lr, "weight_decay": wd}
                for (lr, wd), ps in groups.items()]

    def backbone_parameters(self):
        """All pretrained parameters (everything except the new head)."""
        head_ids = {id(p) for p in self.head_parameters()}
        return [p for p in self.backbone.parameters() if id(p) not in head_ids]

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