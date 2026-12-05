import umap
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

# Load Iris Dataset
iris = load_iris()

X = iris.data
y = iris.target
target_names = iris.target_names

# Standardize Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply UMAP
reducer = umap.UMAP(
    n_components=2,
    random_state=42
)

X_umap = reducer.fit_transform(X_scaled)

# Create Visualization
plt.figure(figsize=(10, 7))

colors = ["blue", "orange", "green"]

for i, name in enumerate(target_names):
    plt.scatter(
        X_umap[y == i, 0],
        X_umap[y == i, 1],
        color=colors[i],
        label=name,
        s=40
    )

plt.title("UMAP 2D Visualization of Iris Dataset")
plt.xlabel("UMAP Dimension 1")
plt.ylabel("UMAP Dimension 2")
plt.legend()
plt.grid(True)

plt.show()

print("UMAP 2D Visualization Completed Successfully!")