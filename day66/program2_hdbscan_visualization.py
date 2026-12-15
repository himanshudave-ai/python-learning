
import numpy as np
import matplotlib.pyplot as plt
import hdbscan

from sklearn.datasets import make_moons

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Apply HDBSCAN
model = hdbscan.HDBSCAN(
    min_cluster_size=10,
    min_samples=5
)

labels = model.fit_predict(X)

# STEP 3: Separate Cluster and Noise Points
noise_mask = labels == -1
cluster_mask = labels != -1

# STEP 4: Create Visualization
plt.figure(figsize=(9, 6))

plt.scatter(
    X[cluster_mask, 0],
    X[cluster_mask, 1],
    c=labels[cluster_mask],
    cmap="viridis",
    edgecolors="black",
    label="Cluster Points"
)

plt.scatter(
    X[noise_mask, 0],
    X[noise_mask, 1],
    color="red",
    marker="x",
    s=80,
    label="Noise Points"
)

# STEP 5: Add Graph Details
plt.title("HDBSCAN Clustering Visualization")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)

plt.show()

print("HDBSCAN Visualization Completed Successfully!")
