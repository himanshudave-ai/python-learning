
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import OPTICS, DBSCAN

# Step 1: Create Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# Step 2: Apply DBSCAN
dbscan = DBSCAN(
    eps=0.3,
    min_samples=10
)

dbscan_labels = dbscan.fit_predict(X)

# Step 3: Apply OPTICS
optics = OPTICS(
    min_samples=10,
    xi=0.05,
    min_cluster_size=0.05
)

optics_labels = optics.fit_predict(X)

# Step 4: Calculate Cluster Statistics
def show_results(name, labels):

    unique_labels = set(labels)

    n_clusters = len(unique_labels) - (-1 in unique_labels)
    noise_count = sum(labels == -1)

    print("\n", name)
    print("-" * 30)
    print("Total Data Points:", len(labels))
    print("Number of Clusters:", n_clusters)
    print("Noise Points:", noise_count)

# Step 5: Display Results
print("OPTICS VS DBSCAN COMPARISON")
print("=" * 35)

show_results("DBSCAN RESULTS", dbscan_labels)
show_results("OPTICS RESULTS", optics_labels)

# Step 6: Visualize Both Algorithms
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(
    X[:, 0],
    X[:, 1],
    c=dbscan_labels,
    cmap="viridis",
    s=40
)

axes[0].set_title("DBSCAN Clustering")
axes[0].set_xlabel("Feature 1")
axes[0].set_ylabel("Feature 2")
axes[0].grid(True)

axes[1].scatter(
    X[:, 0],
    X[:, 1],
    c=optics_labels,
    cmap="viridis",
    s=40
)

axes[1].set_title("OPTICS Clustering")
axes[1].set_xlabel("Feature 1")
axes[1].set_ylabel("Feature 2")
axes[1].grid(True)

plt.suptitle("OPTICS vs DBSCAN")
plt.tight_layout()
plt.show()

print("\nCOMPARISON COMPLETED SUCCESSFULLY!")
