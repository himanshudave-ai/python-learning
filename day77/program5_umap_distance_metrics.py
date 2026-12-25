
import matplotlib.pyplot as plt
import umap

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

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

# STEP 3: Define Distance Metrics
metrics = ["euclidean", "manhattan", "cosine", "chebyshev"]

# STEP 4: Create Visualization
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

for ax, metric in zip(axes.flatten(), metrics):

    model = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        metric=metric,
        random_state=42
    )

    X_umap = model.fit_transform(X_scaled)

    scatter = ax.scatter(
        X_umap[:, 0],
        X_umap[:, 1],
        c=y,
        cmap="viridis",
        s=25
    )

    ax.set_title(f"Metric = {metric}")
    ax.set_xlabel("UMAP Component 1")
    ax.set_ylabel("UMAP Component 2")
    ax.grid(True)

plt.suptitle("Comparison of UMAP Distance Metrics", fontsize=16)
plt.tight_layout()
plt.show()

print("UMAP Distance Metrics Comparison Completed Successfully!")
