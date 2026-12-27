
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=1.0,
    random_state=42
)

# STEP 2: Standardize Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 3: Create Agglomerative Clustering Model
model = AgglomerativeClustering(
    n_clusters=4,
    linkage="ward"
)

# STEP 4: Perform Clustering
labels = model.fit_predict(X_scaled)

# STEP 5: Visualize Clusters
plt.figure(figsize=(10, 7))

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="viridis",
    s=50,
    edgecolors="black"
)

plt.title("Basic Agglomerative Hierarchical Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.show()

# STEP 6: Display Results
print("AGGLOMERATIVE CLUSTERING RESULTS")
print("--------------------------------")
print("Total Data Points:", len(X_scaled))
print("Number of Clusters:", len(set(labels)))
print("Cluster Labels:", set(labels))

for cluster in sorted(set(labels)):
    count = sum(labels == cluster)
    print(f"Cluster {cluster}: {count} points")

print("\nClustering Completed Successfully!")
