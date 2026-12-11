
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering

# STEP 1: Generate Dataset
X, _ = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.2,
    random_state=42
)

# STEP 2: Define Linkage Methods
methods = ["ward", "complete", "average", "single"]

# STEP 3: Create Visualization
plt.figure(figsize=(12, 10))

# STEP 4: Apply Each Linkage Method
for i, method in enumerate(methods):

    model = AgglomerativeClustering(
        n_clusters=3,
        linkage=method
    )

    labels = model.fit_predict(X)

    # STEP 5: Plot Clusters
    plt.subplot(2, 2, i + 1)

    plt.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=35
    )

    plt.title(f"Linkage Method: {method.capitalize()}")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.grid(True)

    print(
        f"{method.capitalize()} Linkage: "
        f"{len(np.unique(labels))} clusters"
    )

# STEP 6: Display Results
plt.suptitle("Comparison of Hierarchical Linkage Methods")
plt.tight_layout()
plt.show()

print("\nLinkage Comparison Completed Successfully!")
