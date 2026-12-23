
import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# STEP 1: Generate Sample Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=1.0,
    random_state=42
)

# STEP 2: Define Number of Components
components = [2, 3, 4, 5, 6]

# STEP 3: Create Visualization
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()

# STEP 4: Compare Different Components
for i, n in enumerate(components):

    model = GaussianMixture(
        n_components=n,
        covariance_type="full",
        random_state=42
    )

    labels = model.fit_predict(X)

    axes[i].scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=30,
        edgecolors="black"
    )

    axes[i].scatter(
        model.means_[:, 0],
        model.means_[:, 1],
        color="red",
        marker="X",
        s=200,
        label="Centers"
    )

    axes[i].set_title(
        f"Components = {n}"
    )

    axes[i].set_xlabel("Feature 1")
    axes[i].set_ylabel("Feature 2")
    axes[i].legend()
    axes[i].grid(True)

# Hide unused subplot
axes[5].axis("off")

plt.suptitle(
    "Effect of Number of Components on GMM Clustering",
    fontsize=15
)

plt.tight_layout()
plt.show()

# STEP 5: Display Comparison Results
print("GMM COMPONENTS COMPARISON")
print("-------------------------")

for n in components:

    model = GaussianMixture(
        n_components=n,
        covariance_type="full",
        random_state=42
    )

    model.fit(X)

    labels = model.predict(X)

    print(
        f"Components: {n} | "
        f"Clusters: {len(np.unique(labels))} | "
        f"AIC: {model.aic(X):.2f} | "
        f"BIC: {model.bic(X):.2f}"
    )

print("\nGMM Components Comparison Completed Successfully!")
