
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

# STEP 2: Define Branching Factor Values
branching_factors = [10, 25, 50, 100]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# STEP 3: Apply BIRCH with Different Branching Factors
for ax, factor in zip(axes.flatten(), branching_factors):

    model = Birch(
        threshold=0.5,
        branching_factor=factor,
        n_clusters=4
    )

    labels = model.fit_predict(X)

    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=30,
        edgecolors="black"
    )

    ax.set_title(f"Branching Factor = {factor}")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

plt.suptitle("Effect of BIRCH Branching Factor")
plt.tight_layout()
plt.show()

print("BIRCH Branching Factor Comparison Completed!")
