
import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# STEP 1: Generate Sample Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=[1.0, 1.5, 0.8, 1.2],
    random_state=42
)

# STEP 2: Define Covariance Types
covariance_types = [
    "full",
    "tied",
    "diag",
    "spherical"
]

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
        f"Covariance Type: {covariance}"
    )

    axes[i].set_xlabel("Feature 1")
    axes[i].set_ylabel("Feature 2")
    axes[i].legend()
    axes[i].grid(True)

plt.suptitle(
    "Comparison of GMM Covariance Types",
    fontsize=15
)

plt.tight_layout()
plt.show()

# STEP 5: Display Model Scores
print("GMM COVARIANCE COMPARISON")
print("-------------------------")

for covariance in covariance_types:

    model = GaussianMixture(
        n_components=4,
        covariance_type=covariance,
        random_state=42
    )

    model.fit(X)

    print(
        f"{covariance:10} | "
        f"AIC: {model.aic(X):.2f} | "
        f"BIC: {model.bic(X):.2f}"
    )

print("\nGMM Covariance Comparison Completed Successfully!")
