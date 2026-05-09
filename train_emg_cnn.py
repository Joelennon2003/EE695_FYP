import os
import numpy as np
import torch
import torch.nn as nn
import seaborn as sns
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# ======================
# CONFIG
# ======================
MODE = "single"          # "single" or "multi"
DATASET_DIR = "EMG_data"
BATCH_SIZE = 32
EPOCHS = 25
LR = 1e-3
WINDOW_SIZE = 450
# ======================


# ======================
# LOAD DATA
# ======================
if MODE == "single":
    X = np.load(os.path.join(DATASET_DIR, "X_single.npy"))
    y = np.load(os.path.join(DATASET_DIR, "y_single.npy"))
    in_channels = 1
else:
    X = np.load(os.path.join(DATASET_DIR, "X_multi.npy"))
    y = np.load(os.path.join(DATASET_DIR, "y_multi.npy"))
    in_channels = 2

print(f"Loaded {MODE}-channel data:", X.shape)


# ======================
# TRAIN / TEST SPLIT
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


class EMGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx].permute(1, 0), self.y[idx]


train_loader = DataLoader(
    EMGDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    EMGDataset(X_test, y_test),
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ======================
# CNN MODEL
# ======================
class EMGCNN(nn.Module):
    def __init__(self, in_ch):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(in_ch, 16, kernel_size=7),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(16, 32, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, in_ch, WINDOW_SIZE)
            flat_size = self.features(dummy).view(1, -1).shape[1]

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


device = "cuda" if torch.cuda.is_available() else "cpu"
model = EMGCNN(in_channels).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)


# ======================
# TRAINING
# ======================
train_acc_history = []

for epoch in range(EPOCHS):
    model.train()
    correct = 0
    total = 0

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()

        pred = torch.argmax(out, 1)
        correct += (pred == yb).sum().item()
        total += yb.size(0)

    acc = 100 * correct / total
    train_acc_history.append(acc)
    print(f"Epoch {epoch+1}/{EPOCHS} - Train Accuracy: {acc:.2f}%")


# ======================
# EVALUATION
# ======================
model.eval()
all_preds = []
all_true = []

with torch.no_grad():
    for xb, yb in test_loader:
        xb = xb.to(device)
        preds = torch.argmax(model(xb), 1).cpu().numpy()
        all_preds.extend(preds)
        all_true.extend(yb.numpy())

all_preds = np.array(all_preds)
all_true = np.array(all_true)

test_acc = 100 * np.mean(all_preds == all_true)
print(f"\nFinal Test Accuracy: {test_acc:.2f}%")


# ======================
# SAVE MODEL & METRICS (  BEFORE PLOTTING)
# ======================
torch.save(model.state_dict(), f"cnn_{MODE}_channel.pth")
np.save(f"train_accuracy_{MODE}.npy", train_acc_history)
print("Model and training history saved.")


# ======================
# CONFUSION MATRIX
# ======================
cm = confusion_matrix(all_true, all_preds)
print("\nConfusion Matrix:\n", cm)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Reds",
    xticklabels=["Open", "Fist"],
    yticklabels=["Open", "Fist"],
    cbar=False
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title(f"Confusion Matrix ({MODE}-Channel CNN)")
plt.tight_layout()
plt.savefig(f"confusion_matrix_{MODE}.png", dpi=300)
plt.close()


# ======================
# STABILITY METRIC
# ======================
prediction_changes = np.mean(np.diff(all_preds) != 0)
stability = 100 * (1 - prediction_changes)
print(f"Prediction Stability: {stability:.2f}%")