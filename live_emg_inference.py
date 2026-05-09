import serial
import time
import numpy as np
import torch
from collections import deque

# =========================
# USER CONFIG
# =========================
PORT = "COM5"
BAUD = 115200
WINDOW_SIZE = 450
MODEL_PATH = "cnn_single_channel.pth"

# Observed energy ranges (your data)
OPEN_ENERGY_MAX = 42     # open ≈ 38
FIST_ENERGY_MIN = 48     # fist ≈ 52

# Timing / majority logic
SAMPLE_RATE = 1000       # Hz
WINDOW_HOP = 225         # 50% overlap
DECISION_SECONDS = 3.0   # majority window duration
MAJORITY_THRESHOLD = 0.6 # 60% majority required

CNN_CONFIRM_MARGIN = 0.10
# =========================


# =========================
# Derived values
# =========================
WINDOWS_PER_SECOND = SAMPLE_RATE / WINDOW_HOP
DECISION_WINDOWS = int(DECISION_SECONDS * WINDOWS_PER_SECOND)


# =========================
# CNN MODEL (MATCHES TRAINING)
# =========================
class EMGCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.features = torch.nn.Sequential(
            torch.nn.Conv1d(1, 16, kernel_size=7),
            torch.nn.ReLU(),
            torch.nn.MaxPool1d(2),
            torch.nn.Conv1d(16, 32, kernel_size=5),
            torch.nn.ReLU(),
            torch.nn.MaxPool1d(2),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, WINDOW_SIZE)
            flat = self.features(dummy).view(1, -1).shape[1]

        self.classifier = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(flat, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# =========================
# LOAD MODEL
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
model = EMGCNN().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

print("  CNN loaded (majority-over-time control)")


# =========================
# SERIAL SETUP
# =========================
ser = serial.Serial(PORT, BAUD)
time.sleep(2)
ser.reset_input_buffer()

print("  Serial connected")
print("Gesture changes require majority over ~3 seconds\n")


# =========================
# BUFFERS & STATE
# =========================
signal_buffer = deque(maxlen=WINDOW_SIZE)
decision_buffer = deque(maxlen=DECISION_WINDOWS)

current_gesture = "OPEN"


# =========================
# PREPROCESSING
# =========================
def preprocess(sig):
    sig = sig.astype(np.float32)
    sig = sig - np.mean(sig)
    sig = np.abs(sig)
    return sig


# =========================
# LIVE LOOP
# =========================
try:
    while True:
        line = ser.readline().decode(errors="ignore").strip()
        try:
            val, _ = map(int, line.split(","))
        except ValueError:
            continue

        signal_buffer.append(val)

        if len(signal_buffer) < WINDOW_SIZE:
            continue

        window = preprocess(np.array(signal_buffer))
        energy = np.mean(window)

        # =========================
        # ENERGY-BASED CANDIDATE
        # =========================
        candidate = None

        if energy <= OPEN_ENERGY_MAX:
            candidate = "OPEN"

        elif energy >= FIST_ENERGY_MIN:
            candidate = "FIST"

        else:
            # Ambiguous → use CNN
            x = torch.tensor(window, dtype=torch.float32)\
                     .view(1, 1, WINDOW_SIZE)\
                     .to(device)

            with torch.no_grad():
                probs = torch.softmax(model(x), dim=1).cpu().numpy()[0]

            open_p, fist_p = probs

            if fist_p > open_p + CNN_CONFIRM_MARGIN:
                candidate = "FIST"
            elif open_p > fist_p + CNN_CONFIRM_MARGIN:
                candidate = "OPEN"

        if candidate is not None:
            decision_buffer.append(candidate)

        # =========================
        # MAJORITY OVER TIME
        # =========================
        if len(decision_buffer) == DECISION_WINDOWS:
            fist_frac = decision_buffer.count("FIST") / DECISION_WINDOWS
            open_frac = decision_buffer.count("OPEN") / DECISION_WINDOWS

            if fist_frac >= MAJORITY_THRESHOLD:
                current_gesture = "FIST"
            elif open_frac >= MAJORITY_THRESHOLD:
                current_gesture = "OPEN"
            # else: hold previous gesture

        print(
            f"\rGesture: {current_gesture:<5} | "
            f"Energy: {energy:5.1f} | "
            f"F%: {decision_buffer.count('FIST') / max(len(decision_buffer),1):.2f}   ",
            end=""
        )

except KeyboardInterrupt:
    print("\n\n🛑 Live EMG inference stopped.")
    ser.close()