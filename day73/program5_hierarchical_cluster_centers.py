
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering

# STEP 1: Generate Sample Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Apply Hierarchical Clustering
model = AgglomerativeClustering(
    n_clusters=4,
    linkage="ward"
)

labels = model.fit_predict(X)

# STEP 3: Calculate Cluster Centers
cluster_centers = []

for cluster in sorted(set(labels)):
    points = X[labels == cluster]
    center = np.mean(points, axis=0)
    cluster_centers.append(center)

cluster_centers = np.array(cluster_centers)

# STEP 4: Visualize Clusters
plt.figure(figsize=(10, 7))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=40,
    edgecolors="black",
    label="Data Points"
)

plt.scatter(
    cluster_centers[:, 0],
    cluster_centers[:, 1],
    color="red",
    marker="X",
    s=250,
    edgecolors="black",
    label="Cluster Centers"
)

plt.title("Hierarchical Clustering - Cluster Centers")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()

# STEP 5: Display Results
print("CLUSTER CENTER ANALYSIS")
print("-----------------------")

for i, center in enumerate(cluster_centers):
    print(f"Cluster {i} Center: {center}")

print("\nCluster Center Analysis Completed Successfully!")
