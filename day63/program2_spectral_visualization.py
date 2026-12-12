
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import SpectralClustering

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Apply Spectral Clustering
model = SpectralClustering(
    n_clusters=2,
    affinity="rbf",
    gamma=15,
    assign_labels="kmeans",
    random_state=42
)

labels = model.fit_predict(X)

# STEP 3: Visualize Clusters
plt.figure(figsize=(9, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=40,
    edgecolors="black"
)

plt.title("Spectral Clustering Visualization")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.colorbar(label="Cluster")
plt.grid(True)

plt.show()

# STEP 4: Display Results
print("SPECTRAL CLUSTERING VISUALIZATION")
print("---------------------------------")
print("Total Data Points:", len(X))
print("Number of Clusters:", len(set(labels)))

for cluster in sorted(set(labels)):
    count = sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

print("\nVisualization Completed Successfully!")
