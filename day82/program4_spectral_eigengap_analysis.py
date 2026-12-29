
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.neighbors import kneighbors_graph
from scipy.sparse.csgraph import laplacian

# STEP 1: Generate Dataset
X, true_labels = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Construct KNN Graph
graph = kneighbors_graph(
    X,
    n_neighbors=10,
    mode="connectivity",
    include_self=False
)

# Make graph undirected
graph = graph.maximum(graph.T)

# STEP 3: Calculate Normalized Graph Laplacian
L = laplacian(
    graph,
    normed=True
)

# STEP 4: Calculate Eigenvalues
eigenvalues = np.linalg.eigvalsh(L.toarray())

eigenvalues = np.sort(eigenvalues)

# STEP 5: Calculate Eigengaps
max_clusters = 10

gaps = np.diff(eigenvalues[:max_clusters + 1])

candidate_clusters = np.arange(1, max_clusters + 1)

# Focus on possible cluster counts from 2 to 10
valid_gaps = gaps[1:]

valid_cluster_counts = candidate_clusters[1:]

best_index = np.argmax(valid_gaps)

estimated_clusters = valid_cluster_counts[best_index]

largest_gap = valid_gaps[best_index]

# STEP 6: Display Numerical Results
print("SPECTRAL EIGENGAP ANALYSIS")
print("--------------------------")

print("First 10 Eigenvalues:")

for i, value in enumerate(eigenvalues[:10]):
    print(f"Eigenvalue {i}: {value:.6f}")

print("\nEigengap Analysis:")

for k, gap in zip(valid_cluster_counts, valid_gaps):
    print(f"Clusters = {k}, Eigengap = {gap:.6f}")

print("\nESTIMATED NUMBER OF CLUSTERS")
print("----------------------------")
print("Estimated Clusters:", estimated_clusters)
print("Largest Eigengap:", round(largest_gap, 6))

# STEP 7: Visualize Eigenvalues and Eigengaps
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(
    range(1, 11),
    eigenvalues[:10],
    marker="o"
)

axes[0].set_title("Smallest Laplacian Eigenvalues")
axes[0].set_xlabel("Eigenvalue Index")
axes[0].set_ylabel("Eigenvalue")
axes[0].grid(True)

axes[1].bar(
    valid_cluster_counts,
    valid_gaps
)

axes[1].axvline(
    estimated_clusters,
    linestyle="--",
    label=f"Estimated Clusters = {estimated_clusters}"
)

axes[1].set_title("Eigengap Analysis")
axes[1].set_xlabel("Possible Number of Clusters")
axes[1].set_ylabel("Eigengap")
axes[1].legend()
axes[1].grid(axis="y")

plt.tight_layout()
plt.show()

print("\nSpectral Eigengap Analysis Completed Successfully!")
