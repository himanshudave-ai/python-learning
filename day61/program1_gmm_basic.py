
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# Step 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=0.8,
    random_state=42
)

# Step 2: Create GMM Model
gmm = GaussianMixture(
    n_components=3,
    random_state=42
)

# Step 3: Train Model
gmm.fit(X)

# Step 4: Predict Clusters
labels = gmm.predict(X)

# Step 5: Count Clusters
unique_labels = np.unique(labels)

print("GMM CLUSTERING RESULTS")
print("----------------------")
print("Total Data Points:", len(X))
print("Number of Clusters:", len(unique_labels))

for cluster in unique_labels:
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

# Step 6: Visualize Clusters
plt.figure(figsize=(8, 5))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=50
)

plt.title("Basic Gaussian Mixture Model Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.show()
