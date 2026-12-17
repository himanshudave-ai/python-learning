
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.60,
    random_state=42
)

# STEP 2: Create and Train GMM Model
model = GaussianMixture(
    n_components=4,
    random_state=42
)

model.fit(X)

# STEP 3: Predict Clusters
labels = model.predict(X)

# STEP 4: Get Cluster Centers
centers = model.means_

# STEP 5: Visualize Clusters
plt.figure(figsize=(10, 7))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=50,
    edgecolors="black"
)

# Display Gaussian Means
plt.scatter(
    centers[:, 0],
    centers[:, 1],
    c="red",
    marker="X",
    s=250,
    label="Gaussian Means"
)

plt.title("GMM Clustering Visualization")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)

plt.show()

print("GMM Visualization Completed Successfully!")
