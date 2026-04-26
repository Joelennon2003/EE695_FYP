import numpy as np
import glob

files = glob.glob("open/*.npy")

print("Number of open files found:", len(files))

if len(files) == 0:
    print("No open files found yet.")
else:
    x = np.load(files[0])
    print("Example file:", files[0])
    print("Shape:", x.shape)
    print("First 5 samples:\n", x[:5])