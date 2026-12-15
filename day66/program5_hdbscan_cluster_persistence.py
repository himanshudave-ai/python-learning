
import numpy as np
import matplotlib.pyplot as plt
import hdbscan

from sklearn.datasets import make_moons

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Apply HDBSCAN
model = hdbscan.HDBSCAN(
    min_cluster_size=10,
    min_samples=5
)

labels = model.fit_predict(X)

# STEP 3: Get Cluster Persistence
persistence = model.cluster_persistence_

# STEP 4: Display Results
print("HDBSCAN CLUSTER PERSISTENCE ANALYSIS")
print("-----------------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", len(persistence))

for i, score in enumerate(persistence):
    print(f"Cluster {i}: Persistence = {score:.3f}")

print("Average Persistence:",
      round(np.mean(persistence), 3))

# STEP 5: Visualize Cluster Persistence
plt.figure(figsize=(9, 5))

plt.bar(
    range(len(persistence)),
    persistence
)

plt.title("HDBSCAN Cluster Persistence")
plt.xlabel("Cluster")
plt.ylabel("Persistence Score")
plt.xticks(range(len(persistence)))
plt.grid(axis="y")

plt.show()

# STEP 6: Visualize Cluster Labels
plt.figure(figsize=(9, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    edgecolors="black"
)

plt.title("HDBSCAN Stable Cluster Visualization")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.show()

print("Cluster Persistence Analysis Completed!")
