
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from scipy.cluster.hierarchy import linkage, dendrogram

# STEP 1: Generate Sample Data
X, y = make_blobs(
    n_samples=50,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Define Linkage Methods
methods = ["single", "complete", "average", "ward"]

# STEP 3: Create Comparison Plots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for ax, method in zip(axes.flatten(), methods):

    linked = linkage(X, method=method)

    dendrogram(
        linked,
        ax=ax,
        no_labels=True
    )

    ax.set_title(f"{method.capitalize()} Linkage")
    ax.set_xlabel("Data Points")
    ax.set_ylabel("Distance")
    ax.grid(axis="y")

# STEP 4: Display Results
plt.suptitle("Comparison of Hierarchical Linkage Methods")
plt.tight_layout()
plt.show()

print("LINKAGE METHODS COMPARISON")
print("--------------------------")

for method in methods:
    linked = linkage(X, method=method)
    print(f"{method.capitalize()} Linkage: Completed")

print("\nLinkage Comparison Completed Successfully!")
