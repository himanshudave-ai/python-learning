
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import SpectralClustering, KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Define Clustering Models
models = {
    "Spectral Clustering": SpectralClustering(
        n_clusters=2,
        affinity="rbf",
        gamma=15,
        random_state=42
    ),

    "K-Means": KMeans(
        n_clusters=2,
        random_state=42,
        n_init=10
    ),

    "Agglomerative": AgglomerativeClustering(
        n_clusters=2,
        linkage="ward"
    )
}

plt.figure(figsize=(15, 5))

# STEP 3: Apply Each Algorithm
for i, (name, model) in enumerate(models.items()):

    labels = model.fit_predict(X)

    score = silhouette_score(X, labels)

    # STEP 4: Visualize Results
    plt.subplot(1, 3, i + 1)

    plt.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=35,
        edgecolors="black"
    )

    plt.title(
        f"{name}\nSilhouette Score = {score:.3f}"
    )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.grid(True)

    print(f"Algorithm: {name}")
    print(f"Silhouette Score: {score:.3f}")
    print("-" * 40)

# STEP 5: Display Comparison
plt.suptitle("Clustering Algorithm Comparison")
plt.tight_layout()
plt.show()

print("\nAlgorithm Comparison Completed Successfully!")
