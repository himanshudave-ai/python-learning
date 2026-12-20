
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import MeanShift

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Create Mean Shift Model
model = MeanShift(bandwidth=2.0)

# STEP 3: Train Model
labels = model.fit_predict(X)

# STEP 4: Get Cluster Centers
cluster_centers = model.cluster_centers_

# STEP 5: Visualize Clusters
plt.figure(figsize=(10, 7))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=50,
    edgecolors="black",
    label="Data Points"
)

# Display Cluster Centers
plt.scatter(
    cluster_centers[:, 0],
    cluster_centers[:, 1],
    c="red",
    marker="X",
    s=250,
    edgecolors="black",
    label="Cluster Centers"
)

plt.title("Mean Shift Clustering Visualization")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()

print("Mean Shift Visualization Completed Successfully!")
