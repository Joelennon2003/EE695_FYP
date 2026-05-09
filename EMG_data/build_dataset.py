import numpy as np
import glob
import os

# ======================
# CONFIGURATION
# ======================
MODE = "multi"      # "single" or "multi"
WINDOW_SIZE = 450    # samples (~300 ms)
STEP_SIZE = 225      # 50% overlap
BASE_DIR = "."
# ======================


def preprocess_emg(signal):
    """
    signal: (samples, channels)
    """
    signal = signal.astype(np.float32)

    # Remove DC offset
    signal = signal - np.mean(signal, axis=0, keepdims=True)

    # Rectify
    signal = np.abs(signal)

    return signal


def window_signal(signal, window_size, step_size):
    windows = []
    for start in range(0, signal.shape[0] - window_size, step_size):
        windows.append(signal[start:start + window_size])
    return np.array(windows)


X = []
y = []


def load_single_channel(gesture):
    """
    Loads channel_1 only
    """
    files = glob.glob(os.path.join(BASE_DIR, gesture, "channel_1", "*.npy"))
    print(f"Found {len(files)} {gesture} (single-channel) files")

    for file in files:
        sig = np.load(file)

        # Use only one channel (column 0)
        sig = sig[:, 0:1]

        sig = preprocess_emg(sig)
        windows = window_signal(sig, WINDOW_SIZE, STEP_SIZE)

        X.append(windows)
        y.append(
            np.zeros(len(windows)) if gesture == "open"
            else np.ones(len(windows))
        )


def load_multi_channel(gesture):
    """
    Loads channel_1 and channel_2 and stacks them
    """
    files_1 = sorted(
        glob.glob(os.path.join(BASE_DIR, gesture, "channel_1", "*.npy"))
    )
    files_2 = sorted(
        glob.glob(os.path.join(BASE_DIR, gesture, "channel_2", "*.npy"))
    )

    assert len(files_1) == len(files_2), "Channel mismatch!"

    print(f"Found {len(files_1)} {gesture} (multi-channel) pairs")

    for f1, f2 in zip(files_1, files_2):
        sig1 = np.load(f1)[:, 0:1]
        sig2 = np.load(f2)[:, 0:1]
        
        # Truncate both signals to the same length
        min_len = min(sig1.shape[0], sig2.shape[0])
        sig1 = sig1[:min_len]
        sig2 = sig2[:min_len]

        # Stack into (samples, 2)
        sig = np.concatenate([sig1, sig2], axis=1)

        sig = preprocess_emg(sig)
        windows = window_signal(sig, WINDOW_SIZE, STEP_SIZE)

        X.append(windows)
        y.append(
            np.zeros(len(windows)) if gesture == "open"
            else np.ones(len(windows))
        )


# ======================
# BUILD DATASET
# ======================
if MODE == "single":
    load_single_channel("open")
    load_single_channel("fist")

elif MODE == "multi":
    load_multi_channel("open")
    load_multi_channel("fist")

else:
    raise ValueError("MODE must be 'single' or 'multi'")

# ======================
# FINALISE
# ======================
X = np.concatenate(X, axis=0)
y = np.concatenate(y, axis=0)

print("\nFinal dataset:")
print("X shape:", X.shape)   # (windows, time, channels)
print("y shape:", y.shape)
print("Labels:", np.unique(y))

np.save(f"X_{MODE}.npy", X)
np.save(f"y_{MODE}.npy", y)

print(f"\nSaved X_{MODE}.npy and y_{MODE}.npy")
