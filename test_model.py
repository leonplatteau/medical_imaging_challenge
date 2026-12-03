
import torch
from model import SkinLesionClassifier, predict

# 1. Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Load our model
model = SkinLesionClassifier().to(device)

print("Model successfully loaded!")

# 3. Test forward pass with a batch of 4 images
images = torch.rand(4, 3, 224, 224).to(device)

logits = model(images)

print("Output shape:", logits.shape)
assert logits.shape == (4,)

# 4. Test with only 1 image
single_image = torch.rand(1, 3, 224, 224).to(device)

single_output = model(single_image)

print("Single image output shape:", single_output.shape)
assert single_output.shape == (1,)

# 5. Test predict() with dummy data
dummy_loader = [
    {
        "image": torch.rand(2, 3, 224, 224),
        "isic_id": ["ISIC_TEST_001", "ISIC_TEST_002"]
    },
    {
        "image": torch.rand(1, 3, 224, 224),
        "isic_id": ["ISIC_TEST_003"]
    }
]

isic_ids, probabilities = predict(model, dummy_loader, device)

print("Image IDs:", isic_ids)
print("Probabilities:", probabilities)

# 6. Check predictions
assert len(isic_ids) == 3
assert len(probabilities) == 3
assert all(0 <= p <= 1 for p in probabilities)
assert all(torch.isfinite(torch.tensor(p)) for p in probabilities)

print("\nAll tests passed!")
