
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs

# STEP 1: Generate Sample Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.7,
    random_state=42
)

# STEP 2: Apply DBSCAN
eps_value = 0.8
min_samples_value = 10

model = DBSCAN(
    eps=eps_value,
    min_samples=min_samples_value
)

labels = model.fit_predict(X)

# STEP 3: Identify Core Points
core_indices = model.core_sample_indices_

core_mask = np.zeros(len(X), dtype=bool)
core_mask[core_indices] = True

# STEP 4: Identify Noise Points
noise_mask = labels == -1

# STEP 5: Identify Border Points
border_mask = (~core_mask) & (~noise_mask)

# STEP 6: Count Points
core_count = np.sum(core_mask)
border_count = np.sum(border_mask)
noise_count = np.sum(noise_mask)

print("DBSCAN POINT CLASSIFICATION")
print("---------------------------")
print("Total Data Points:", len(X))
print("Core Points:", core_count)
print("Border Points:", border_count)
print("Noise Points:", noise_count)

# STEP 7: Visualize Results
plt.figure(figsize=(10, 7))

plt.scatter(
    X[core_mask, 0],
    X[core_mask, 1],
    c="green",
    label="Core Points",
    s=50,
    edgecolors="black"
)

plt.scatter(
    X[border_mask, 0],
    X[border_mask, 1],
    c="orange",
    label="Border Points",
    s=50,
    edgecolors="black"
)

plt.scatter(
    X[noise_mask, 0],
    X[noise_mask, 1],
    c="red",
    marker="x",
    label="Noise Points",
    s=70
)

plt.title("DBSCAN Core, Border and Noise Point Analysis")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.legend()
plt.grid(True)
plt.show()

print("\nDBSCAN Point Analysis Completed Successfully!")
