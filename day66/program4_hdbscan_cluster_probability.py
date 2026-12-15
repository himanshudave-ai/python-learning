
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

# STEP 3: Get Membership Probabilities
probabilities = model.probabilities_

# STEP 4: Display Results
print("HDBSCAN CLUSTER PROBABILITY ANALYSIS")
print("-----------------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", len(set(labels) - {-1}))
print("Noise Points:", np.sum(labels == -1))

print("Average Membership Probability:",
      round(np.mean(probabilities), 3))

# STEP 5: Visualize Cluster Probabilities
plt.figure(figsize=(10, 7))

scatter = plt.scatter(
    X[:, 0],
    X[:, 1],
    c=probabilities,
    cmap="viridis",
    s=50,
    edgecolors="black"
)

plt.colorbar(scatter, label="Membership Probability")

plt.title("HDBSCAN Cluster Membership Probabilities")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.show()

print("Cluster Probability Analysis Completed!")
