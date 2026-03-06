import torch
from config import Config
from dataset import get_dataloaders
from model import create_model

config = Config()
checkpoint = torch.load('./checkpoints/best_model.pth', map_location='cpu', weights_only=False)

# Fix config
config.EMBEDDING_SIZE = checkpoint['model_state_dict']['embedding.0.weight'].shape[0]
config.NUM_CLASSES = checkpoint['model_state_dict']['classifier.weight'].shape[0]

# Load data with no workers
config.NUM_WORKERS = 0
_, val_loader, _, _ = get_dataloaders(config)

# Load model
device = torch.device('cpu')
model = create_model(config).to(device)
model.load_state_dict(checkpoint['model_state_dict'], strict=False)
model.eval()

# Test on one batch
images, labels = next(iter(val_loader))
images = images.to(device)
labels = labels.to(device)

print(f"Batch size: {images.shape[0]}")
print(f"Labels: {labels[:10]}")
print(f"Label range: {labels.min().item()} to {labels.max().item()}")

with torch.no_grad():
    logits, embeddings, loss = model(images, labels)
    preds = torch.argmax(logits, dim=1)
    
print(f"Predictions: {preds[:10]}")
print(f"Pred range: {preds.min().item()} to {preds.max().item()}")
print(f"Logits shape: {logits.shape}")
print(f"Max logit values: {logits.max(dim=1)[0][:10]}")
print(f"Accuracy: {(preds == labels).float().mean().item() * 100:.2f}%")
