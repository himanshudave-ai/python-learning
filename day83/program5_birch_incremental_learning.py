
import time
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import Birch
from sklearn.metrics import adjusted_rand_score, silhouette_score

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=1000,
    centers=5,
    cluster_std=1.1,
    random_state=42
)

# STEP 2: Shuffle Dataset
rng = np.random.default_rng(42)
indices = rng.permutation(len(X))

X = X[indices]
y = y[indices]

# STEP 3: Divide Dataset into Batches
batch_size = 100

model = Birch(
    threshold=0.5,
    branching_factor=50,
    n_clusters=5
)

batch_times = []
subcluster_counts = []

print("BIRCH INCREMENTAL LEARNING")
print("--------------------------------")

# STEP 4: Train Model Batch by Batch
for start in range(0, len(X), batch_size):

    end = min(start + batch_size, len(X))

    X_batch = X[start:end]

    start_time = time.time()

    model.partial_fit(X_batch)

    elapsed = time.time() - start_time

    batch_times.append(elapsed)

    subclusters = model.subcluster_centers_.shape[0]
    subcluster_counts.append(subclusters)

    print(
        f"Batch {start // batch_size + 1}: "
        f"Samples = {end - start}, "
        f"CF Subclusters = {subclusters}, "
        f"Time = {elapsed:.5f} seconds"
    )

# STEP 5: Predict Final Clusters
labels = model.predict(X)

number_of_clusters = len(set(labels))

ari = adjusted_rand_score(y, labels)

silhouette = silhouette_score(X, labels)

# STEP 6: Display Final Results
print("\nFINAL INCREMENTAL LEARNING RESULTS")
print("--------------------------------")

print("Total Data Points:", len(X))
print("Total Batches:", len(batch_times))
print("Final Clusters:", number_of_clusters)
print("Final CF Subclusters:", subcluster_counts[-1])
print("Adjusted Rand Index:", round(ari, 4))
print("Silhouette Score:", round(silhouette, 4))
print("Total Training Time:", round(sum(batch_times), 5), "seconds")

# STEP 7: Visualize Incremental Learning
batch_numbers = range(1, len(batch_times) + 1)

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

axes[0, 0].plot(
    batch_numbers,
    subcluster_counts,
    marker="o"
)
axes[0, 0].set_title("CF Subclusters During Learning")
axes[0, 0].set_xlabel("Batch Number")
axes[0, 0].set_ylabel("CF Subclusters")
axes[0, 0].grid(True)

axes[0, 1].plot(
    batch_numbers,
    batch_times,
    marker="o"
)
axes[0, 1].set_title("Training Time per Batch")
axes[0, 1].set_xlabel("Batch Number")
axes[0, 1].set_ylabel("Seconds")
axes[0, 1].grid(True)

axes[1, 0].scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=30,
    edgecolors="black",
    linewidths=0.2
)
axes[1, 0].set_title("Final Incremental BIRCH Clusters")
axes[1, 0].set_xlabel("Feature 1")
axes[1, 0].set_ylabel("Feature 2")
axes[1, 0].grid(True)

axes[1, 1].bar(
    ["ARI", "Silhouette"],
    [ari, silhouette]
)
axes[1, 1].set_title("Final Clustering Quality")
axes[1, 1].set_ylim(0, 1)
axes[1, 1].grid(axis="y")

plt.suptitle("BIRCH Incremental Learning Analysis")
plt.tight_layout()
plt.show()

print("\nBIRCH Incremental Learning Completed Successfully!")
