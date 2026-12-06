
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering

# Load Iris Dataset
iris = load_iris()
X = iris.data

# Standardize Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Define Linkage Methods
methods = ["ward", "complete", "average"]

plt.figure(figsize=(15, 5))

for i, method in enumerate(methods, 1):

    model = AgglomerativeClustering(
        n_clusters=3,
        linkage=method
    )

    labels = model.fit_predict(X_scaled)

    plt.subplot(1, 3, i)

    plt.scatter(
        X_scaled[:, 0],
        X_scaled[:, 1],
        c=labels,
        cmap="viridis",
        s=40
    )

    plt.title(f"{method.capitalize()} Linkage")
    plt.xlabel("Scaled Sepal Length")
    plt.ylabel("Scaled Sepal Width")
    plt.grid(True)

plt.suptitle("Agglomerative Clustering - Linkage Comparison")
plt.tight_layout()
plt.show()

print("Linkage Comparison Completed Successfully!")
