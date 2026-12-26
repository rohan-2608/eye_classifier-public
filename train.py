import timm
import os
import pandas as pd
from PIL import Image
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models

# ---------------------------
# DATASET
# ---------------------------
class EyeDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        self.data = self.data[["filename", "label"]]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = os.path.join(self.img_dir, row["filename"])

        image = Image.open(img_path).convert("RGB")
        label = int(row["label"])

        if self.transform:
            image = self.transform(image)

        return image, label


# ---------------------------
# TRANSFORMS
# ---------------------------

# 🔥 TRAIN (WITH AUGMENTATION)
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),

    transforms.RandomHorizontalFlip(p=0.5),

    # IMPORTANT for lying faces
    transforms.RandomRotation(degrees=10),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.1
    ),

    transforms.ToTensor(),

    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


# ✅ VALIDATION (NO AUGMENTATION)
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


# ---------------------------
# LOAD DATA
# ---------------------------
full_dataset = EyeDataset("labels.csv", "images", transform=None)

labels_list = full_dataset.data["label"].tolist()
print("Class Distribution:", Counter(labels_list))

train_size = int(0.85 * len(full_dataset))
val_size = len(full_dataset) - train_size

train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

# 🔥 APPLY DIFFERENT TRANSFORMS
train_dataset.dataset.transform = train_transform
val_dataset.dataset.transform = val_transform

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32)


# ---------------------------
# DEVICE
# ---------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------
# MODELS
# ---------------------------
resnet = models.resnet18(weights="DEFAULT")
resnet.fc = nn.Linear(resnet.fc.in_features, 3)

deit = timm.create_model('deit_tiny_patch16_224', pretrained=True)
deit.head = nn.Linear(deit.head.in_features, 3)

# Freeze DeiT initially
for param in deit.parameters():
    param.requires_grad = False
for param in deit.head.parameters():
    param.requires_grad = True

resnet = resnet.to(device)
deit = deit.to(device)


# ---------------------------
# CLASS WEIGHTS
# ---------------------------
counts = Counter(labels_list)
total = sum(counts.values())

weights = torch.tensor([1.2, 1.4, 1.0]).to(device)

print("Class Weights:", weights)

criterion = nn.CrossEntropyLoss(weight=weights)


# ---------------------------
# OPTIMIZER + SCHEDULER
# ---------------------------
optimizer = torch.optim.Adam(
    list(resnet.parameters()) + list(deit.head.parameters()),
    lr=1e-4
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', patience=3, factor=0.3
)


# ---------------------------
# TRAINING
# ---------------------------
best_val_loss = float('inf')
patience = 5
early_stop_counter = 0

num_epochs = 30

for epoch in range(num_epochs):

    resnet.train()
    deit.train()

    train_loss = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        out = (resnet(images) + deit(images)) / 2
        loss = criterion(out, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # ---------------------------
    # VALIDATION
    # ---------------------------
    resnet.eval()
    deit.eval()

    val_loss = 0
    correct = 0
    total_val = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            out = (resnet(images) + deit(images)) / 2
            loss = criterion(out, labels)

            val_loss += loss.item()

            preds = torch.argmax(out, dim=1)
            correct += (preds == labels).sum().item()
            total_val += labels.size(0)

    val_loss /= len(val_loader)
    val_acc = correct / total_val

    scheduler.step(val_loss)

    print(f"Epoch {epoch+1} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | Acc: {val_acc:.4f}")

    # SAVE BEST
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(resnet.state_dict(), "best_resnet.pth")
        torch.save(deit.state_dict(), "best_deit.pth")
        early_stop_counter = 0
        print(" Saved best model")
    else:
        early_stop_counter += 1

    if early_stop_counter >= patience:
        print("Early stopping")
        break


# ---------------------------
# FINE-TUNE DEIT
# ---------------------------
print(" Fine-tuning DeiT...")

for param in deit.parameters():
    param.requires_grad = True

optimizer = torch.optim.Adam(
    list(resnet.parameters()) + list(deit.parameters()),
    lr=1e-5
)

for epoch in range(5):
    resnet.train()
    deit.train()

    loss_sum = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        out = (resnet(images) + deit(images)) / 2
        loss = criterion(out, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_sum += loss.item()

    print(f"[FT] Epoch {epoch+1} Loss: {loss_sum/len(train_loader):.4f}")


# ---------------------------
# SAVE FINAL
# ---------------------------
torch.save(resnet.state_dict(), "final_resnet.pth")
torch.save(deit.state_dict(), "final_deit.pth")

print("✅ DONE")