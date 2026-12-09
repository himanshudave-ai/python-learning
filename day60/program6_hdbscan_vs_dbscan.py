
import numpy as np
import matplotlib.pyplot as plt
import hdbscan

from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

# Step 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# Step 2: Scale Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 3: Apply DBSCAN
dbscan_model = DBSCAN(
    eps=0.25,
    min_samples=5
)

dbscan_labels = dbscan_model.fit_predict(X_scaled)

# Step 4: Apply HDBSCAN
hdbscan_model = hdbscan.HDBSCAN(
    min_cluster_size=10,
    min_samples=5
)

hdbscan_labels = hdbscan_model.fit_predict(X_scaled)

# Step 5: Calculate Results
dbscan_clusters = len(set(dbscan_labels)) - (
    1 if -1 in dbscan_labels else 0
)

dbscan_noise = np.sum(dbscan_labels == -1)

hdbscan_clusters = len(set(hdbscan_labels)) - (
    1 if -1 in hdbscan_labels else 0
)

hdbscan_noise = np.sum(hdbscan_labels == -1)

print("DBSCAN vs HDBSCAN COMPARISON")
print("----------------------------")

print("\nDBSCAN RESULTS")
print("Clusters:", dbscan_clusters)
print("Noise Points:", dbscan_noise)

print("\nHDBSCAN RESULTS")
print("Clusters:", hdbscan_clusters)
print("Noise Points:", hdbscan_noise)

# Step 6: Visualize Comparison
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=dbscan_labels,
    cmap="viridis",
    s=40
)

axes[0].set_title("DBSCAN Clustering")
axes[0].set_xlabel("Feature 1")
axes[0].set_ylabel("Feature 2")
axes[0].grid(True)

axes[1].scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=hdbscan_labels,
    cmap="viridis",
    s=40
)

axes[1].set_title("HDBSCAN Clustering")
axes[1].set_xlabel("Feature 1")
axes[1].set_ylabel("Feature 2")
axes[1].grid(True)

plt.suptitle("DBSCAN vs HDBSCAN")
plt.tight_layout()
plt.show()

print("\nALGORITHM COMPARISON COMPLETED!")
