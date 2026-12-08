import scipy.io as sio
import numpy as np
from pathlib import Path

root = Path("/mnt/c/Users/zhang/Desktop/SAM40")

files = {
    "raw": root / "Data/raw_data/Arithmetic_sub_10_trial3.mat",
    "filtered": root / "Data/filtered_data/Arithmetic_sub_10_trial3.mat",
    "corrupted": root / "Data/artifact_removal/Corrupted_EEG.mat",
    "cleaned": root / "Data/artifact_removal/Cleaned_EEG.mat",
}

arrays = {}
for name, path in files.items():
    d = sio.loadmat(path)
    key = "Data" if "Data" in d else "Clean_data"
    arrays[name] = np.asarray(d[key], dtype=float)
    print(name, path.exists(), arrays[name].shape)

def compare(a, b):
    x = a.ravel()
    y = b.ravel()
    return {
        "global_r": np.corrcoef(x, y)[0, 1],
        "global_rmse": np.sqrt(np.mean((x-y)**2)),
        "median_channel_r": np.median([
            np.corrcoef(a[i], b[i])[0, 1]
            for i in range(32)
        ]),
        "max_abs_difference": np.max(np.abs(a-b))
    }

for a, b in [
    ("raw", "filtered"),
    ("filtered", "cleaned"),
    ("corrupted", "cleaned"),
    ("raw", "corrupted")
]:
    print(f"\n{a} vs {b}")
    print(compare(arrays[a], arrays[b]))
