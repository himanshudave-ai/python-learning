
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.60,
    random_state=42
)

# STEP 2: Define Different Components
components = [2, 3, 4, 5]

# STEP 3: Create Visualization
plt.figure(figsize=(12, 9))

for i, n in enumerate(components):

    # Create GMM Model
    model = GaussianMixture(
        n_components=n,
        random_state=42
    )

    # Train Model
    model.fit(X)

    # Predict Clusters
    labels = model.predict(X)

    # Get Gaussian Means
    centers = model.means_

    # Plot Results
    plt.subplot(2, 2, i + 1)

    plt.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=35,
        edgecolors="black"
    )

    plt.scatter(
        centers[:, 0],
        centers[:, 1],
        c="red",
        marker="X",
        s=200,
        label="Gaussian Means"
    )

    plt.title(f"Number of Components = {n}")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.legend()
    plt.grid(True)

plt.suptitle("Effect of GMM Components", fontsize=15)
plt.tight_layout()
plt.show()

print("GMM Component Comparison Completed!")
