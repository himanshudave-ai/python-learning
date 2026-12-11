
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering

# STEP 1: Generate Dataset
X, _ = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.0,
    random_state=42
)

# STEP 2: Create Clustering Model
model = AgglomerativeClustering(
    n_clusters=3,
    linkage="ward"
)

# STEP 3: Predict Clusters
labels = model.fit_predict(X)

# STEP 4: Visualize Clusters
plt.figure(figsize=(9, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=50
)

# STEP 5: Add Graph Details
plt.title("Hierarchical Clustering Visualization")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

# STEP 6: Display Graph
plt.show()

# STEP 7: Print Summary
print("HIERARCHICAL CLUSTERING VISUALIZATION")
print("--------------------------------------")
print("Total Data Points:", len(X))
print("Number of Clusters:", len(np.unique(labels)))
print("Visualization Completed Successfully!")
