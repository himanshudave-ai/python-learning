
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    n_features=5,
    cluster_std=1.5,
    random_state=42
)

# STEP 2: Standardize Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 3: Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# STEP 4: Apply t-SNE
tsne = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate=200,
    init="pca",
    random_state=42
)

X_tsne = tsne.fit_transform(X_scaled)

# STEP 5: Apply KMeans Clustering
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

labels = kmeans.fit_predict(X_scaled)

# STEP 6: Calculate Silhouette Score
score = silhouette_score(X_scaled, labels)

print("COMPLETE t-SNE PROJECT")
print("------------------------------")
print("Original Dataset Shape:", X.shape)
print("PCA Reduced Shape:", X_pca.shape)
print("t-SNE Reduced Shape:", X_tsne.shape)
print("Number of Clusters:", len(np.unique(labels)))
print("PCA Explained Variance:",
      round(sum(pca.explained_variance_ratio_) * 100, 2), "%")
print("Silhouette Score:", round(score, 4))

# STEP 7: Visualize PCA and t-SNE
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=labels,
    cmap="viridis",
    s=35
)
axes[0].set_title("PCA Visualization")
axes[0].set_xlabel("Principal Component 1")
axes[0].set_ylabel("Principal Component 2")
axes[0].grid(True)

scatter = axes[1].scatter(
    X_tsne[:, 0],
    X_tsne[:, 1],
    c=labels,
    cmap="viridis",
    s=35
)
axes[1].set_title("t-SNE Visualization")
axes[1].set_xlabel("t-SNE Component 1")
axes[1].set_ylabel("t-SNE Component 2")
axes[1].grid(True)

plt.colorbar(scatter, ax=axes, label="Cluster")
plt.suptitle("Complete PCA vs t-SNE Project")
plt.tight_layout()
plt.show()

print("\nt-SNE Project Completed Successfully!")
