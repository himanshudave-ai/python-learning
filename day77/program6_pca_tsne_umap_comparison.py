
import matplotlib.pyplot as plt
import umap

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    n_features=10,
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
    random_state=42
)
X_tsne = tsne.fit_transform(X_scaled)

# STEP 5: Apply UMAP
umap_model = umap.UMAP(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    random_state=42
)
X_umap = umap_model.fit_transform(X_scaled)

# STEP 6: Compare Visualizations
fig, axes = plt.subplots(1, 3, figsize=(17, 5))

methods = [
    (X_pca, "PCA Visualization"),
    (X_tsne, "t-SNE Visualization"),
    (X_umap, "UMAP Visualization")
]

for ax, (data, title) in zip(axes, methods):
    scatter = ax.scatter(
        data[:, 0],
        data[:, 1],
        c=y,
        cmap="viridis",
        s=25
    )

    ax.set_title(title)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.grid(True)

plt.suptitle(
    "PCA vs t-SNE vs UMAP Comparison",
    fontsize=16
)

plt.tight_layout()
plt.show()

print("PCA vs t-SNE vs UMAP Comparison Completed!")
