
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

# Step 2: Test Different Number of Components
components = [2, 3, 4, 5]

plt.figure(figsize=(12, 9))

for i, n in enumerate(components):

    # Step 3: Create GMM Model
    gmm = GaussianMixture(
        n_components=n,
        random_state=42
    )

    # Step 4: Train Model
    gmm.fit(X)

    # Step 5: Predict Clusters
    labels = gmm.predict(X)

    # Step 6: Calculate BIC
    bic_score = gmm.bic(X)

    print(
        f"Components = {n} | "
        f"BIC = {bic_score:.2f} | "
        f"Clusters = {len(np.unique(labels))}"
    )

    # Step 7: Visualize Results
    plt.subplot(2, 2, i + 1)

    plt.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=35
    )

    plt.title(
        f"Components = {n}\nBIC = {bic_score:.2f}"
    )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.grid(True)

plt.suptitle("Effect of Number of Components on GMM")
plt.tight_layout()
plt.show()
