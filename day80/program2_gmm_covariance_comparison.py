
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=1.0,
    random_state=42
)

# STEP 2: Define Covariance Types
covariance_types = ["full", "tied", "diag", "spherical"]

# STEP 3: Create Visualization
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
axes = axes.flatten()

# STEP 4: Compare Covariance Types
for i, covariance in enumerate(covariance_types):

    model = GaussianMixture(
        n_components=4,
        covariance_type=covariance,
        random_state=42
    )

    model.fit(X)
    labels = model.predict(X)

    axes[i].scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=35,
        edgecolors="black"
    )

    axes[i].set_title(f"Covariance Type = {covariance}")
    axes[i].set_xlabel("Feature 1")
    axes[i].set_ylabel("Feature 2")
    axes[i].grid(True)

    print(
        f"{covariance}: "
        f"Converged = {model.converged_}, "
        f"Iterations = {model.n_iter_}, "
        f"Log Likelihood = {model.score(X):.4f}"
    )

# STEP 5: Display Comparison
plt.suptitle("Comparison of GMM Covariance Types")
plt.tight_layout()
plt.show()

print("\nGMM Covariance Comparison Completed Successfully!")
