import numpy as np
from pathlib import Path
import random

data_dir = Path("outputs/simulations/qe_and_shot")
n_samples = 5

np.set_printoptions(threshold=np.inf, linewidth=200)

files = sorted(data_dir.glob("*.npy"))
if not files:
	raise FileNotFoundError(f"No .npy files found in {data_dir}")

n_pick = min(n_samples, len(files))
picked = random.sample(files, n_pick)

for idx, file_path in enumerate(picked, start=1):
	arr = np.load(file_path)
	print(f"[{idx}/{n_pick}] file: {file_path}")
	print("shape:", arr.shape)
	print("dtype:", arr.dtype)
	print("values:")
	print(arr)
	print("-" * 60)