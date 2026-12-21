
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import DBSCAN

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Different eps Values
eps_values = [0.3, 0.5, 0.8, 1.0, 1.5]

# STEP 3: Create Subplots
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()

# STEP 4: Apply DBSCAN for Each eps
for i, eps in enumerate(eps_values):

    model = DBSCAN(
        eps=eps,
        min_samples=5
    )

    labels = model.fit_predict(X)

    clusters = set(labels) - {-1}
    noise = sum(labels == -1)

    axes[i].scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="rainbow",
        edgecolors="black",
        s=35
    )

    axes[i].set_title(
        f"eps = {eps}\nClusters = {len(clusters)}, Noise = {noise}"
    )

    axes[i].set_xlabel("Feature 1")
    axes[i].set_ylabel("Feature 2")
    axes[i].grid(True)

# STEP 5: Remove Empty Subplot
fig.delaxes(axes[5])

plt.suptitle("Effect of eps on DBSCAN Clustering", fontsize=16)
plt.tight_layout()
plt.show()

print("DBSCAN eps Comparison Completed Successfully!")
