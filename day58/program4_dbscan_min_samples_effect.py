
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN

# Step 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# Step 2: Different Min Samples Values
min_samples_values = [3, 5, 10, 15]

# Step 3: Create Subplots
plt.figure(figsize=(12, 9))

for i, min_samples in enumerate(min_samples_values):

    model = DBSCAN(
        eps=0.2,
        min_samples=min_samples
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
        f"Min Samples = {min_samples}\n"
        f"Clusters = {n_clusters}, Noise = {n_noise}"
    )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.grid(True)

plt.suptitle("Effect of Min Samples on DBSCAN Clustering")
plt.tight_layout()
plt.show()

# Step 4: Display Results
print("MIN SAMPLES ANALYSIS")
print("--------------------")

for min_samples in min_samples_values:

    model = DBSCAN(
        eps=0.2,
        min_samples=min_samples
    )

    labels = model.fit_predict(X)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)

    print(
        f"Min Samples = {min_samples}: "
        f"Clusters = {n_clusters}, Noise = {n_noise}"
    )
