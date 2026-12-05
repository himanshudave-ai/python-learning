
import umap
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load Iris Dataset
iris = load_iris()
X = iris.data
y = iris.target

# Standardize Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Apply UMAP
reducer = umap.UMAP(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    random_state=42
)

X_umap = reducer.fit_transform(X_scaled)

# Create Comparison Plots
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

colors = ["blue", "orange", "green"]

# PCA Visualization
for i, name in enumerate(iris.target_names):
    axes[0].scatter(
        X_pca[y == i, 0],
        X_pca[y == i, 1],
        color=colors[i],
        label=name
    )

axes[0].set_title("PCA Visualization")
axes[0].set_xlabel("Principal Component 1")
axes[0].set_ylabel("Principal Component 2")
axes[0].legend()
axes[0].grid(True)

# UMAP Visualization
for i, name in enumerate(iris.target_names):
    axes[1].scatter(
        X_umap[y == i, 0],
        X_umap[y == i, 1],
        color=colors[i],
        label=name
    )

axes[1].set_title("UMAP Visualization")
axes[1].set_xlabel("UMAP Dimension 1")
axes[1].set_ylabel("UMAP Dimension 2")
axes[1].legend()
axes[1].grid(True)

plt.suptitle("PCA vs UMAP Comparison")
plt.tight_layout()
plt.show()

# Display Results
print("Original Dataset Shape:", X.shape)
print("PCA Reduced Shape:", X_pca.shape)
print("UMAP Reduced Shape:", X_umap.shape)

print("\nPCA Explained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("\nTotal PCA Explained Variance:")
print(pca.explained_variance_ratio_.sum())

print("\nUMAP vs PCA Comparison Completed Successfully!")
