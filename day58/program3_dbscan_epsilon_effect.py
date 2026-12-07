
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN

# Step 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# Step 2: Different Epsilon Values
eps_values = [0.1, 0.2, 0.3, 0.5]

# Step 3: Create Subplots
plt.figure(figsize=(12, 9))

for i, eps in enumerate(eps_values):

    model = DBSCAN(
        eps=eps,
        min_samples=5
    )

    labels = model.fit_predict(X)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)

    plt.subplot(2, 2, i + 1)

    plt.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=30
    )

    plt.title(
        f"eps = {eps}\nClusters = {n_clusters}, Noise = {n_noise}"
    )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.grid(True)

plt.suptitle("Effect of Epsilon on DBSCAN Clustering")
plt.tight_layout()
plt.show()

print("EPSILON ANALYSIS")
print("----------------")

for eps in eps_values:

    model = DBSCAN(
        eps=eps,
        min_samples=5
    )

    labels = model.fit_predict(X)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)

    print(
        f"eps={eps}: Clusters={n_clusters}, Noise={n_noise}"
    )
