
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

# STEP 3: Define Neighbor Values
neighbor_values = [5, 15, 30, 50]

# STEP 4: Create Visualization
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

for ax, neighbors in zip(axes.flatten(), neighbor_values):

    model = umap.UMAP(
        n_components=2,
        n_neighbors=neighbors,
        min_dist=0.1,
        random_state=42
    )

    X_umap = model.fit_transform(X_scaled)

    ax.scatter(
        X_umap[:, 0],
        X_umap[:, 1],
        c=y,
        cmap="viridis",
        s=25
    )

    ax.set_title(f"n_neighbors = {neighbors}")
    ax.set_xlabel("UMAP Component 1")
    ax.set_ylabel("UMAP Component 2")
    ax.grid(True)

plt.suptitle("Effect of n_neighbors on UMAP", fontsize=16)
plt.tight_layout()
plt.show()

print("UMAP Neighbor Comparison Completed Successfully!")
