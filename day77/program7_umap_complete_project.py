
import matplotlib.pyplot as plt
import umap
import numpy as np

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=400,
    centers=4,
    n_features=10,
    cluster_std=1.5,
    random_state=42
)

# STEP 2: Standardize Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 3: Apply UMAP
umap_model = umap.UMAP(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    random_state=42
)

X_umap = umap_model.fit_transform(X_scaled)

# STEP 4: Apply KMeans Clustering
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_umap)

# STEP 5: Calculate Silhouette Score
score = silhouette_score(X_umap, clusters)

# STEP 6: Visualize Results
plt.figure(figsize=(9, 6))

plt.scatter(
    X_umap[:, 0],
    X_umap[:, 1],
    c=clusters,
    cmap="viridis",
    s=35,
    edgecolors="black"
)

plt.title("Complete UMAP Clustering Project")
plt.xlabel("UMAP Component 1")
plt.ylabel("UMAP Component 2")
plt.colorbar(label="Cluster")
plt.grid(True)
plt.tight_layout()
plt.show()

# STEP 7: Display Results
print("COMPLETE UMAP PROJECT RESULTS")
print("-----------------------------")
print("Original Dataset Shape:", X.shape)
print("Reduced Dataset Shape:", X_umap.shape)
print("Number of Clusters:", len(np.unique(clusters)))
print("Silhouette Score:", round(score, 4))

print("\nUMAP Project Completed Successfully!")
