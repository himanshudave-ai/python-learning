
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

# STEP 3: Define min_dist Values
min_dist_values = [0.0, 0.1, 0.5, 0.99]

# STEP 4: Create Visualization
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

for ax, distance in zip(axes.flatten(), min_dist_values):

    model = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=distance,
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

    ax.set_title(f"min_dist = {distance}")
    ax.set_xlabel("UMAP Component 1")
    ax.set_ylabel("UMAP Component 2")
    ax.grid(True)

plt.suptitle("Effect of min_dist on UMAP", fontsize=16)
plt.tight_layout()
plt.show()

print("UMAP min_dist Comparison Completed Successfully!")
