
import time
import warnings
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import kneighbors_graph
from scipy.sparse.csgraph import connected_components

# STEP 1: Generate Dataset
X, true_labels = make_moons(
    n_samples=400,
    noise=0.08,
    random_state=42
)

# STEP 2: Define Neighbor Values
neighbor_values = [5, 10, 15, 20, 30, 50]

results = []

# STEP 3: Test Different Neighbor Values
for k in neighbor_values:

    # Build the same type of connectivity graph
    graph = kneighbors_graph(
        X,
        n_neighbors=k,
        mode="connectivity",
        include_self=False
    )

    # Make graph undirected
    graph = graph.maximum(graph.T)

    component_count, component_labels = connected_components(
        graph,
        directed=False
    )

    # Train Spectral Clustering
    model = SpectralClustering(
        n_clusters=2,
        affinity="nearest_neighbors",
        n_neighbors=k,
        assign_labels="kmeans",
        random_state=42
    )

    start_time = time.perf_counter()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        predicted_labels = model.fit_predict(X)

    execution_time = time.perf_counter() - start_time

    # STEP 4: Calculate Evaluation Metrics
    ari = adjusted_rand_score(
        true_labels,
        predicted_labels
    )

    silhouette = silhouette_score(
        X,
        predicted_labels
    )

    warning_count = len(caught)

    results.append({
        "neighbors": k,
        "components": component_count,
        "ari": ari,
        "silhouette": silhouette,
        "time": execution_time,
        "warnings": warning_count
    })

# STEP 5: Print Comparison Results
print("SPECTRAL NEIGHBOR OPTIMIZATION")
print("--------------------------------")

for result in results:
    print(f"\nNeighbors: {result['neighbors']}")
    print("Graph Components:", result["components"])
    print("ARI:", round(result["ari"], 4))
    print("Silhouette:", round(result["silhouette"], 4))
    print("Execution Time:", round(result["time"], 4), "seconds")
    print("Warnings:", result["warnings"])

# STEP 6: Identify Best Neighbor Value by ARI
best_result = max(results, key=lambda item: item["ari"])

print("\nBEST NEIGHBOR VALUE")
print("-------------------")
print("Neighbors:", best_result["neighbors"])
print("Best ARI:", round(best_result["ari"], 4))

# STEP 7: Visualize Parameter Effects
neighbors = [r["neighbors"] for r in results]
ari_scores = [r["ari"] for r in results]
silhouette_scores = [r["silhouette"] for r in results]
times = [r["time"] for r in results]
components = [r["components"] for r in results]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0, 0].plot(neighbors, ari_scores, marker="o")
axes[0, 0].set_title("ARI vs Neighbors")
axes[0, 0].set_xlabel("Number of Neighbors")
axes[0, 0].set_ylabel("ARI")
axes[0, 0].grid(True)

axes[0, 1].plot(neighbors, silhouette_scores, marker="o")
axes[0, 1].set_title("Silhouette vs Neighbors")
axes[0, 1].set_xlabel("Number of Neighbors")
axes[0, 1].set_ylabel("Silhouette Score")
axes[0, 1].grid(True)

axes[1, 0].plot(neighbors, times, marker="o")
axes[1, 0].set_title("Execution Time vs Neighbors")
axes[1, 0].set_xlabel("Number of Neighbors")
axes[1, 0].set_ylabel("Seconds")
axes[1, 0].grid(True)

axes[1, 1].plot(neighbors, components, marker="o")
axes[1, 1].set_title("Graph Components vs Neighbors")
axes[1, 1].set_xlabel("Number of Neighbors")
axes[1, 1].set_ylabel("Connected Components")
axes[1, 1].grid(True)

plt.suptitle("Spectral Clustering – Neighbor Optimization")
plt.tight_layout()
plt.show()

print("\nNeighbor Optimization Completed Successfully!")
