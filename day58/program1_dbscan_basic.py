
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

# Step 3: Identify Clusters
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = list(labels).count(-1)

print("DBSCAN CLUSTERING")
print("-----------------")
print("Total Data Points:", len(X))
print("Number of Clusters:", n_clusters)
print("Number of Noise Points:", n_noise)

# Step 4: Visualize Clusters
plt.figure(figsize=(8, 5))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=50
)

plt.title("Basic DBSCAN Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.colorbar(label="Cluster")
plt.grid(True)
plt.show()
