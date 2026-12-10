
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# Step 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.0,
    random_state=42
)

# Step 2: Define Covariance Types
covariance_types = ["full", "tied", "diag", "spherical"]

# Step 3: Create Visualization
plt.figure(figsize=(12, 9))

for i, covariance in enumerate(covariance_types):

    # Step 4: Create GMM Model
    gmm = GaussianMixture(
        n_components=3,
        covariance_type=covariance,
        random_state=42
    )

    # Step 5: Train Model
    gmm.fit(X)

    # Step 6: Predict Clusters
    labels = gmm.predict(X)

    # Step 7: Calculate BIC
    bic_score = gmm.bic(X)

    print(
        f"Covariance = {covariance} | "
        f"BIC = {bic_score:.2f}"
    )

    # Step 8: Visualize Clusters
    plt.subplot(2, 2, i + 1)

    plt.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=35
    )

    plt.title(
        f"Covariance = {covariance}\nBIC = {bic_score:.2f}"
    )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.grid(True)

# Step 9: Final Display
plt.suptitle("Effect of Covariance Types on GMM")
plt.tight_layout()
plt.show()
