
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

# STEP 2: Standardize Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 3: Apply UMAP
model = umap.UMAP(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    random_state=42
)

X_umap = model.fit_transform(X_scaled)

# STEP 4: Visualize Results
plt.figure(figsize=(10, 7))

scatter = plt.scatter(
    X_umap[:, 0],
    X_umap[:, 1],
    c=y,
    cmap="viridis",
    s=40,
    edgecolors="black"
)

plt.colorbar(scatter, label="Class")
plt.title("UMAP - 2D Visualization")
plt.xlabel("UMAP Component 1")
plt.ylabel("UMAP Component 2")
plt.grid(True)

plt.tight_layout()
plt.show()

print("UMAP Visualization Completed Successfully!")
