import serial
import time
import numpy as np
import os

# ==========================
# USER SETTINGS (EDIT THESE)
# ==========================
PORT = "COM5"          # CHANGE to your Arduino port
BAUD = 115200
DURATION = 3.0         # seconds per recording
GESTURE = "open"       # "open" or "fist"
SAVE_DIR = "."
# ==========================

assert GESTURE in ["open", "fist"], "GESTURE must be 'open' or 'fist'"

# Create save directory if it doesn't exist
save_path = os.path.join(SAVE_DIR, GESTURE)
os.makedirs(save_path, exist_ok=True)

print("===================================")
print(f"Recording gesture: {GESTURE.upper()}")
print(f"Duration: {DURATION} seconds")
print("===================================")

# Open serial connection
ser = serial.Serial(PORT, BAUD)
time.sleep(2)  # allow Arduino reset

samples = []

print("Get ready...")
time.sleep(1)
print("START recording NOW")

start_time = time.time()

while time.time() - start_time < DURATION:
    try:
        line = ser.readline().decode().strip()
        ch1, ch2 = map(int, line.split(","))
        samples.append([ch1, ch2])
    except:
        continue

ser.close()

samples = np.array(samples)

timestamp = int(time.time())
filename = f"{GESTURE}_{timestamp}.npy"
filepath = os.path.join(save_path, filename)

np.save(filepath, samples)

print("===================================")
print("Recording complete")
print("Samples recorded:", samples.shape)
print("Saved to:", filepath)
print("===================================")