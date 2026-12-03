import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Standardize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)

# Create 3D visualization
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")

for species in range(3):
    ax.scatter(
        X_pca[y == species, 0],
        X_pca[y == species, 1],
        X_pca[y == species, 2],
        label=iris.target_names[species]
    )

ax.set_title("PCA - 3D Visualization of Iris Dataset")
ax.set_xlabel("Principal Component 1")
ax.set_ylabel("Principal Component 2")
ax.set_zlabel("Principal Component 3")

ax.legend()
plt.show()

print("Explained Variance:")
print(pca.explained_variance_ratio_.round(4))

print(
    "Total Variance Retained:",
    round(sum(pca.explained_variance_ratio_) * 100, 2),
    "%"
)

print("3D PCA Visualization Completed!")