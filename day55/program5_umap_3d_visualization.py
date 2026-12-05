
import umap
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

# Load Iris Dataset
iris = load_iris()
X = iris.data
y = iris.target

# Standardize the Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply UMAP with 3 Components
reducer = umap.UMAP(
    n_components=3,
    n_neighbors=15,
    min_dist=0.1,
    random_state=42
)

X_umap = reducer.fit_transform(X_scaled)

# Create 3D Visualization
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

colors = ["blue", "orange", "green"]

for i, name in enumerate(iris.target_names):
    ax.scatter(
        X_umap[y == i, 0],
        X_umap[y == i, 1],
        X_umap[y == i, 2],
        color=colors[i],
        label=name,
        s=40
    )

ax.set_title("UMAP 3D Visualization of Iris Dataset")
ax.set_xlabel("UMAP Dimension 1")
ax.set_ylabel("UMAP Dimension 2")
ax.set_zlabel("UMAP Dimension 3")
ax.legend()

plt.show()

# Display Results
print("Original Dataset Shape:", X.shape)
print("Reduced Dataset Shape:", X_umap.shape)
print("\nFirst 5 Reduced Data Points:")
print(X_umap[:5])

print("\nUMAP 3D Visualization Completed Successfully!")
