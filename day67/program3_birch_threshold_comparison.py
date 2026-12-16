
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import Birch

# STEP 1: Generate Sample Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.60,
    random_state=42
)

# STEP 2: Define Threshold Values
thresholds = [0.2, 0.5, 0.8, 1.2]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# STEP 3: Apply BIRCH with Different Thresholds
for ax, threshold in zip(axes.flatten(), thresholds):

    model = Birch(
        threshold=threshold,
        branching_factor=50,
        n_clusters=None
    )

    labels = model.fit_predict(X)
    clusters = len(set(labels))

    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=30,
        edgecolors="black"
    )

    ax.set_title(
        f"Threshold = {threshold}\nClusters = {clusters}"
    )
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

plt.suptitle("Effect of BIRCH Threshold Parameter")
plt.tight_layout()
plt.show()

print("BIRCH Threshold Comparison Completed!")
