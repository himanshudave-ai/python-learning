
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# Step 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.0,
    random_state=42
)

# Step 2: Create and Train GMM Model
gmm = GaussianMixture(
    n_components=3,
    random_state=42
)

gmm.fit(X)

# Step 3: Predict Cluster Labels
labels = gmm.predict(X)

# Step 4: Calculate Cluster Centers
centers = gmm.means_

print("GMM CLUSTER CENTERS")
print("-------------------")

for i, center in enumerate(centers):
    print(f"Cluster {i} Center: {center}")

# Step 5: Visualize Clusters
plt.figure(figsize=(9, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=50,
    edgecolors="black"
)

# Display Cluster Centers
plt.scatter(
    centers[:, 0],
    centers[:, 1],
    marker="X",
    s=250,
    c="red",
    edgecolors="black",
    label="Cluster Centers"
)

plt.title("GMM Cluster Visualization")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)

plt.show()
