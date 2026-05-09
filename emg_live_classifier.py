import serial
import time
import numpy as np
import torch
from collections import deque


class EMGLiveClassifier:
    """
    Live EMG classifier with STRICT majority-over-time switching:
    - System stays in current gesture by default
    - Switching ONLY occurs if the OTHER gesture dominates over time
    - Energy-dominant
    - CNN used only in ambiguous energy band
    """

    def __init__(
        self,
        model_path="cnn_single_channel.pth",
        port="COM5",
        baud=115200,
        window_size=450,

        # === ENERGY (based on your measurements) ===
        open_energy_max=38.0,     # OPEN < 38
        fist_energy_min=40.0,     # FIST > 40

        # === TIME / MAJORITY LOGIC ===
        sample_rate=1000,
        window_hop=225,
        decision_seconds=3.0,
        majority_threshold=0.65,  # STRONG majority

        # === CNN ===
        cnn_margin=0.10
    ):
        self.window_size = window_size

        # --------------------
        # CNN (unchanged)
        # --------------------
        class EMGCNN(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.features = torch.nn.Sequential(
                    torch.nn.Conv1d(1, 16, 7),
                    torch.nn.ReLU(),
                    torch.nn.MaxPool1d(2),
                    torch.nn.Conv1d(16, 32, 5),
                    torch.nn.ReLU(),
                    torch.nn.MaxPool1d(2),
                )
                with torch.no_grad():
                    dummy = torch.zeros(1, 1, window_size)
                    flat = self.features(dummy).view(1, -1).shape[1]
                self.classifier = torch.nn.Sequential(
                    torch.nn.Flatten(),
                    torch.nn.Linear(flat, 64),
                    torch.nn.ReLU(),
                    torch.nn.Linear(64, 2),
                )

            def forward(self, x):
                return self.classifier(self.features(x))

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = EMGCNN().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

        # --------------------
        # Serial
        # --------------------
        self.ser = serial.Serial(port, baud)
        time.sleep(2)
        self.ser.reset_input_buffer()

        # --------------------
        # Buffers
        # --------------------
        self.signal_buffer = deque(maxlen=window_size)

        windows_per_sec = sample_rate / window_hop
        self.decision_windows = int(decision_seconds * windows_per_sec)
        self.decision_buffer = deque(maxlen=self.decision_windows)

        # --------------------
        # Parameters
        # --------------------
        self.open_energy_max = open_energy_max
        self.fist_energy_min = fist_energy_min
        self.majority_threshold = majority_threshold
        self.cnn_margin = cnn_margin

        self.current_gesture = "OPEN"

    # --------------------
    def _preprocess(self, sig):
        sig = sig.astype(np.float32)
        sig -= np.mean(sig)
        return np.abs(sig)

    # --------------------
    def update(self):
        try:
            line = self.ser.readline().decode(errors="ignore").strip()
            value, _ = map(int, line.split(","))
        except Exception:
            return

        self.signal_buffer.append(value)
        if len(self.signal_buffer) < self.window_size:
            return

        window = self._preprocess(np.array(self.signal_buffer))
        energy = np.mean(window)

        # =========================
        # STEP 1: Produce a *candidate* for this window
        # =========================
        candidate = None

        if energy <= self.open_energy_max:
            candidate = "OPEN"
        elif energy >= self.fist_energy_min:
            candidate = "FIST"
        else:
            # Ambiguous → CNN assists
            x = (
                torch.tensor(window, dtype=torch.float32)
                .view(1, 1, self.window_size)
                .to(self.device)
            )
            with torch.no_grad():
                probs = torch.softmax(self.model(x), dim=1).cpu().numpy()[0]

            open_p, fist_p = probs
            if fist_p > open_p + self.cnn_margin:
                candidate = "FIST"
            elif open_p > fist_p + self.cnn_margin:
                candidate = "OPEN"

        if candidate is not None:
            self.decision_buffer.append(candidate)

        # =========================
        # STEP 2: STRICT MAJORITY SWITCHING
        # =========================
        if len(self.decision_buffer) < self.decision_windows:
            return

        fist_frac = self.decision_buffer.count("FIST") / self.decision_windows
        open_frac = self.decision_buffer.count("OPEN") / self.decision_windows

        # Only allow switching AWAY from current state
        if self.current_gesture == "OPEN":
            if fist_frac >= self.majority_threshold:
                self.current_gesture = "FIST"

        else:  # current == FIST
            if open_frac >= self.majority_threshold:
                self.current_gesture = "OPEN"

    # --------------------
    def get_gesture(self):
        return self.current_gesture
