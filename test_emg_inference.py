import numpy as np
import torch
from collections import deque

# =========================
# CONFIG
# =========================
MODEL_PATH = "cnn_single_channel.pth"
DATASET_DIR = "EMG_data"
WINDOW_SIZE = 450
WINDOW_BUFFER = 7   # majority vote depth
# =========================


# =========================
# CNN MODEL (MATCHES TRAINING)
# =========================
class EMGCNN(torch.nn.Module):
    def __init__(self, in_channels=1):
        super().__init__()

        self.features = torch.nn.Sequential(
            torch.nn.Conv1d(in_channels, 16, kernel_size=7),
            torch.nn.ReLU(),
            torch.nn.MaxPool1d(2),

            torch.nn.Conv1d(16, 32, kernel_size=5),
            torch.nn.ReLU(),
            torch.nn.MaxPool1d(2),
        )

        # Automatically determine FC size
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, WINDOW_SIZE)
            flat_size = self.features(dummy).view(1, -1).shape[1]

        self.classifier = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(flat_size, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# =========================
# LOAD MODEL
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"

model = EMGCNN(in_channels=1).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

print("  Loaded single-channel CNN for live inference")


# =========================
# LOAD DATA (OFFLINE TEST)
# =========================
X = np.load(f"{DATASET_DIR}/X_single.npy")
y = np.load(f"{DATASET_DIR}/y_single.npy")

# Convert to torch and correct shape: (batch, channels, time)
X = torch.tensor(X, dtype=torch.float32).permute(0, 2, 1).to(device)


# =========================
# TEMPORAL SMOOTHING
# =========================
buffer = deque(maxlen=WINDOW_BUFFER)

correct_raw = 0
correct_smooth = 0
total_smooth = 0


# =========================
# INFERENCE LOOP
# =========================
with torch.no_grad():
    for i in range(len(X)):
        out = model(X[i:i+1])
        pred = torch.argmax(out, dim=1).item()

        buffer.append(pred)

        # Raw accuracy
        if pred == y[i]:
            correct_raw += 1

        # Smoothed prediction
        if len(buffer) == WINDOW_BUFFER:
            smooth_pred = max(set(buffer), key=buffer.count)
            total_smooth += 1
            if smooth_pred == y[i]:
                correct_smooth += 1


print(f"\nRaw window accuracy: {correct_raw / len(X):.3f}")
print(f"Smoothed accuracy: {correct_smooth / total_smooth:.3f}")