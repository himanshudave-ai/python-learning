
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

# STEP 2: Define Gamma Values
gamma_values = [1, 5, 15, 30]

plt.figure(figsize=(12, 9))

# STEP 3: Apply Spectral Clustering
for i, gamma in enumerate(gamma_values):

    model = SpectralClustering(
        n_clusters=2,
        affinity="rbf",
        gamma=gamma,
        assign_labels="kmeans",
        random_state=42
    )

    labels = model.fit_predict(X)

    score = silhouette_score(X, labels)

    # STEP 4: Visualize Clusters
    plt.subplot(2, 2, i + 1)

    plt.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=35,
        edgecolors="black"
    )

    plt.title(
        f"Gamma = {gamma}\n"
        f"Silhouette Score = {score:.3f}"
    )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.grid(True)

    print(f"Gamma: {gamma}")
    print(f"Silhouette Score: {score:.3f}")
    print("-" * 35)

# STEP 5: Display Results
plt.suptitle("Effect of Gamma on Spectral Clustering")
plt.tight_layout()
plt.show()

print("\nGamma Analysis Completed Successfully!")
