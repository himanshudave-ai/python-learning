
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import MeanShift

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Define Bandwidth Values
bandwidth_values = [0.5, 1.0, 2.0, 3.0, 5.0]

# STEP 3: Create Visualization
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()

for i, bandwidth in enumerate(bandwidth_values):

    # Train Mean Shift Model
    model = MeanShift(bandwidth=bandwidth)
    labels = model.fit_predict(X)

    # Get Cluster Information
    number_of_clusters = len(set(labels))
    centers = model.cluster_centers_

    # Display Clusters
    axes[i].scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=30,
        edgecolors="black"
    )

    axes[i].scatter(
        centers[:, 0],
        centers[:, 1],
        c="red",
        marker="X",
        s=180,
        edgecolors="black"
    )

    axes[i].set_title(
        f"Bandwidth = {bandwidth}\n"
        f"Clusters = {number_of_clusters}"
    )

    axes[i].set_xlabel("Feature 1")
    axes[i].set_ylabel("Feature 2")
    axes[i].grid(True)

# Remove unused subplot
fig.delaxes(axes[5])

plt.suptitle("Effect of Bandwidth on Mean Shift Clustering")
plt.tight_layout()
plt.show()

print("BANDWIDTH COMPARISON RESULTS")
print("----------------------------")

for bandwidth in bandwidth_values:
    model = MeanShift(bandwidth=bandwidth)
    labels = model.fit_predict(X)

    print(
        f"Bandwidth {bandwidth}: "
        f"{len(set(labels))} clusters"
    )

print("\nBandwidth Comparison Completed Successfully!")
