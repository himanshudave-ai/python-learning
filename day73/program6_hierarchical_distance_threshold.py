
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering

# STEP 1: Generate Sample Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Define Distance Thresholds
thresholds = [2, 5, 10, 15, 25]

# STEP 3: Create Visualization
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()

for i, threshold in enumerate(thresholds):

    model = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=threshold,
        linkage="ward"
    )

    labels = model.fit_predict(X)

    number_of_clusters = len(set(labels))

    axes[i].scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=30,
        edgecolors="black"
    )

    axes[i].set_title(
        f"Threshold = {threshold}\nClusters = {number_of_clusters}"
    )

    axes[i].set_xlabel("Feature 1")
    axes[i].set_ylabel("Feature 2")
    axes[i].grid(True)

# Hide unused subplot
axes[5].axis("off")

plt.suptitle(
    "Effect of Distance Threshold on Hierarchical Clustering",
    fontsize=15
)

plt.tight_layout()
plt.show()

print("DISTANCE THRESHOLD ANALYSIS")
print("---------------------------")

for threshold in thresholds:
    model = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=threshold,
        linkage="ward"
    )

    labels = model.fit_predict(X)

    print(
        f"Threshold: {threshold} | "
        f"Number of Clusters: {len(set(labels))}"
    )

print("\nDistance Threshold Analysis Completed Successfully!")
