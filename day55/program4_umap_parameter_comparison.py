
import umap
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

# Load Iris Dataset
iris = load_iris()
X = iris.data
y = iris.target

# Scale the Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Different UMAP Configurations
configurations = [
    (5, 0.1),
    (15, 0.1),
    (30, 0.1),
    (15, 0.5)
]

plt.figure(figsize=(12, 10))

for i, (neighbors, min_dist) in enumerate(configurations):

    reducer = umap.UMAP(
        n_neighbors=neighbors,
        min_dist=min_dist,
        n_components=2,
        random_state=42
    )

    X_umap = reducer.fit_transform(X_scaled)

    plt.subplot(2, 2, i + 1)

    for j, name in enumerate(iris.target_names):
        plt.scatter(
            X_umap[y == j, 0],
            X_umap[y == j, 1],
            label=name
        )

    plt.title(
        f"n_neighbors={neighbors}, min_dist={min_dist}"
    )
    plt.xlabel("UMAP Dimension 1")
    plt.ylabel("UMAP Dimension 2")
    plt.legend()
    plt.grid(True)

plt.suptitle("UMAP Parameter Comparison")
plt.tight_layout()
plt.show()

print("UMAP Parameter Comparison Completed Successfully!")
