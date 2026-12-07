
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN

# Step 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# Step 2: Apply DBSCAN
model = DBSCAN(
    eps=0.2,
    min_samples=5
)

labels = model.fit_predict(X)

# Step 3: Identify Core, Border and Noise Points
core_mask = np.zeros(len(X), dtype=bool)

core_mask[model.core_sample_indices_] = True

noise_mask = labels == -1

border_mask = (~core_mask) & (~noise_mask)

# Step 4: Visualize Points
plt.figure(figsize=(9, 6))

plt.scatter(
    X[core_mask, 0],
    X[core_mask, 1],
    color="blue",
    label="Core Points",
    s=40
)

plt.scatter(
    X[border_mask, 0],
    X[border_mask, 1],
    color="green",
    label="Border Points",
    s=40
)

plt.scatter(
    X[noise_mask, 0],
    X[noise_mask, 1],
    color="red",
    label="Noise Points",
    s=60,
    marker="x"
)

plt.title("DBSCAN - Core, Border and Noise Points")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()

# Step 5: Display Results
print("DBSCAN POINT ANALYSIS")
print("---------------------")
print("Total Data Points:", len(X))
print("Core Points:", np.sum(core_mask))
print("Border Points:", np.sum(border_mask))
print("Noise Points:", np.sum(noise_mask))
