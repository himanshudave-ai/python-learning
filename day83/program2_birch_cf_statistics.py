
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import Birch

# STEP 1: Generate Dataset
X, _ = make_blobs(
    n_samples=500,
    centers=4,
    cluster_std=0.75,
    random_state=42
)

# STEP 2: Fit BIRCH Model
model = Birch(
    threshold=0.5,
    branching_factor=50,
    n_clusters=4
)

labels = model.fit_predict(X)

# STEP 3: Calculate CF Statistics
cluster_ids = np.unique(labels)

cf_statistics = []

for cluster_id in cluster_ids:

    cluster_points = X[labels == cluster_id]

    # Number of points
    N = len(cluster_points)

    # Linear Sum
    LS = np.sum(cluster_points, axis=0)

    # Squared Sum
    SS = np.sum(cluster_points ** 2)

    # Centroid
    centroid = LS / N

    # Radius derived from CF statistics
    radius_squared = (SS / N) - np.sum(centroid ** 2)
    radius = np.sqrt(max(radius_squared, 0))

    cf_statistics.append({
        "cluster": cluster_id,
        "N": N,
        "LS": LS,
        "SS": SS,
        "centroid": centroid,
        "radius": radius
    })

# STEP 4: Display CF Statistics
print("BIRCH CLUSTERING FEATURE STATISTICS")
print("------------------------------------")

for item in cf_statistics:

    print(f"\nCluster: {item['cluster']}")
    print("Number of Points (N):", item["N"])
    print("Linear Sum (LS):", np.round(item["LS"], 3))
    print("Squared Sum (SS):", round(item["SS"], 3))
    print("Centroid:", np.round(item["centroid"], 3))
    print("Radius:", round(item["radius"], 4))

# STEP 5: Visualize Cluster Centroids
plt.figure(figsize=(9, 6))

for item in cf_statistics:

    cluster_points = X[labels == item["cluster"]]

    plt.scatter(
        cluster_points[:, 0],
        cluster_points[:, 1],
        s=30,
        label=f"Cluster {item['cluster']}"
    )

    plt.scatter(
        item["centroid"][0],
        item["centroid"][1],
        marker="X",
        s=220,
        edgecolors="black",
        linewidths=1.5
    )

plt.title("BIRCH CF Statistics and Cluster Centroids")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nBIRCH CF Statistics Analysis Completed Successfully!")
