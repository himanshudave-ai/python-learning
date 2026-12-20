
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

# STEP 2: Train Mean Shift Model
model = MeanShift(bandwidth=2.0)
labels = model.fit_predict(X)

# STEP 3: Get Cluster Centers
centers = model.cluster_centers_

# STEP 4: Calculate Center Distances
distances = np.linalg.norm(centers, axis=1)

# STEP 5: Display Cluster Centers
print("MEAN SHIFT CLUSTER CENTERS")
print("--------------------------")

for i, center in enumerate(centers):
    print(
        f"Cluster {i}: "
        f"X = {center[0]:.2f}, "
        f"Y = {center[1]:.2f}, "
        f"Distance = {distances[i]:.2f}"
    )

# STEP 6: Visualize Clusters
plt.figure(figsize=(10, 7))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=40,
    edgecolors="black"
)

plt.scatter(
    centers[:, 0],
    centers[:, 1],
    c="red",
    marker="X",
    s=300,
    edgecolors="black",
    label="Cluster Centers"
)

# STEP 7: Label Cluster Centers
for i, center in enumerate(centers):
    plt.annotate(
        f"Center {i}",
        (center[0], center[1]),
        xytext=(8, 8),
        textcoords="offset points"
    )

plt.title("Mean Shift Cluster Center Analysis")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()

print("\nCluster Center Analysis Completed Successfully!")
