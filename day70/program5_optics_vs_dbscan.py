
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import OPTICS, DBSCAN
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Apply OPTICS
optics = OPTICS(
    min_samples=10,
    xi=0.05,
    min_cluster_size=0.05
)

optics_labels = optics.fit_predict(X)

# STEP 3: Apply DBSCAN
dbscan = DBSCAN(
    eps=0.8,
    min_samples=10
)

dbscan_labels = dbscan.fit_predict(X)

# STEP 4: Calculate Clustering Statistics
def evaluate_clustering(name, labels):
    clusters = set(labels) - {-1}
    noise = np.sum(labels == -1)

    print(f"\n{name} RESULTS")
    print("----------------------")
    print("Number of Clusters:", len(clusters))
    print("Noise Points:", noise)

    valid_mask = labels != -1

    if len(clusters) > 1 and len(set(labels[valid_mask])) > 1:
        score = silhouette_score(
            X[valid_mask],
            labels[valid_mask]
        )
        print("Silhouette Score:", round(score, 3))
    else:
        print("Silhouette Score: Not available")

# STEP 5: Evaluate Both Algorithms
evaluate_clustering("OPTICS", optics_labels)
evaluate_clustering("DBSCAN", dbscan_labels)

# STEP 6: Visualize Comparison
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, labels, title in zip(
    axes,
    [optics_labels, dbscan_labels],
    ["OPTICS Clustering", "DBSCAN Clustering"]
):
    for cluster in sorted(set(labels)):
        points = X[labels == cluster]

        if cluster == -1:
            ax.scatter(
                points[:, 0],
                points[:, 1],
                c="black",
                marker="x",
                label="Noise"
            )
        else:
            ax.scatter(
                points[:, 0],
                points[:, 1],
                label=f"Cluster {cluster}"
            )

    ax.set_title(title)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.legend()
    ax.grid(True)

plt.suptitle("OPTICS vs DBSCAN Clustering")
plt.tight_layout()
plt.show()
