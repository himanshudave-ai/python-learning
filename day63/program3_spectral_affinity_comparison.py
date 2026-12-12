
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import SpectralClustering
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Define Affinity Methods
affinity_methods = ["rbf", "nearest_neighbors"]

plt.figure(figsize=(12, 5))

# STEP 3: Apply Different Affinity Methods
for i, affinity in enumerate(affinity_methods):

    model = SpectralClustering(
        n_clusters=2,
        affinity=affinity,
        gamma=15,
        n_neighbors=10,
        assign_labels="kmeans",
        random_state=42
    )

    labels = model.fit_predict(X)

    score = silhouette_score(X, labels)

    # STEP 4: Visualize Results
    plt.subplot(1, 2, i + 1)

    plt.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=35,
        edgecolors="black"
    )

    plt.title(
        f"Affinity: {affinity}\n"
        f"Silhouette Score: {score:.3f}"
    )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.grid(True)

    print(f"Affinity: {affinity}")
    print(f"Silhouette Score: {score:.3f}")
    print("-" * 35)

# STEP 5: Display Comparison
plt.suptitle("Spectral Clustering Affinity Comparison")
plt.tight_layout()
plt.show()

print("\nAffinity Comparison Completed Successfully!")
