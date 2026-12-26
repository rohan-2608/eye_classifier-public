import torch
import torch.nn as nn
import pandas as pd
import cv2
import os
from torchvision import transforms, models
import timm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------
# BASE DIR (fix path issues)
# -----------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# -----------------------
# LOAD MODELS
# -----------------------
resnet = models.resnet18(weights=None)
resnet.fc = nn.Linear(resnet.fc.in_features, 3)
resnet.load_state_dict(torch.load(os.path.join(BASE_DIR, "best_resnet.pth"), map_location=device))
resnet = resnet.to(device).eval()

deit = timm.create_model('deit_tiny_patch16_224', pretrained=False)
deit.head = nn.Linear(deit.head.in_features, 3)
deit.load_state_dict(torch.load(os.path.join(BASE_DIR, "best_deit.pth"), map_location=device))
deit = deit.to(device).eval()

# -----------------------
# TRANSFORM
# -----------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -----------------------
# LOAD CSV (SAFE)
# -----------------------
csv_path = os.path.join(BASE_DIR, "labels.csv")
df = pd.read_csv(csv_path)

# clean column names (important)
df.columns = df.columns.str.strip()

print("Columns:", df.columns.tolist())

# -----------------------
# VALIDATION SPLIT
# -----------------------
val_df = df.sample(frac=0.2, random_state=42)

images_list = []
labels = []

# -----------------------
# LOAD IMAGES
# -----------------------
for _, row in val_df.iterrows():

    img_path = os.path.join(BASE_DIR, "images", row["filename"])  # ✅ FIXED

    img = cv2.imread(img_path)
    if img is None:
        print("Skipping:", img_path)
        continue

    img = cv2.resize(img, (224, 224))
    img = transform(img)

    images_list.append(img)
    labels.append(int(row["label"]))

# stack tensors
images = torch.stack(images_list).to(device)
labels = torch.tensor(labels).to(device)

print(f"Loaded {len(images)} samples for calibration")

# -----------------------
# GET LOGITS
# -----------------------
with torch.no_grad():
    logits = (resnet(images) + deit(images)) / 2

# -----------------------
# TEMPERATURE SCALING
# -----------------------
class ModelWithTemperature(nn.Module):
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits):
        return logits / self.temperature


model_temp = ModelWithTemperature().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.LBFGS([model_temp.temperature], lr=0.01, max_iter=50)


def eval():
    optimizer.zero_grad()
    loss = criterion(model_temp(logits), labels)
    loss.backward()
    return loss


optimizer.step(eval)

T = model_temp.temperature.item()
print(f"🔥 Optimal Temperature: {T:.4f}")

# save calibration
torch.save({"temperature": T}, os.path.join(BASE_DIR, "calibration.pth"))
print("✅ Saved calibration.pth")