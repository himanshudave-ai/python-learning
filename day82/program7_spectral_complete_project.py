
import time
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score

# STEP 1: Generate Dataset
X, true_labels = make_moons(
    n_samples=400,
    noise=0.08,
    random_state=42
)

# STEP 2: Define Experiment Configurations
experiments = [
    {"affinity": "nearest_neighbors", "gamma": 1, "neighbors": 10},
    {"affinity": "rbf", "gamma": 5, "neighbors": 10},
    {"affinity": "rbf", "gamma": 10, "neighbors": 10},
    {"affinity": "rbf", "gamma": 20, "neighbors": 10},
    {"affinity": "rbf", "gamma": 30, "neighbors": 10}
]

results = []

# STEP 3: Run Spectral Clustering Experiments
for config in experiments:

    start_time = time.perf_counter()

    model = SpectralClustering(
        n_clusters=2,
        affinity=config["affinity"],
        gamma=config["gamma"],
        n_neighbors=config["neighbors"],
        assign_labels="cluster_qr",
        random_state=42
    )

    labels = model.fit_predict(X)

    execution_time = time.perf_counter() - start_time

    ari = adjusted_rand_score(true_labels, labels)
    silhouette = silhouette_score(X, labels)

    results.append({
        "affinity": config["affinity"],
        "gamma": config["gamma"],
        "neighbors": config["neighbors"],
        "labels": labels,
        "ari": ari,
        "silhouette": silhouette,
        "time": execution_time
    })

# STEP 4: Display Experiment Results
print("SPECTRAL CLUSTERING EXPERIMENT RESULTS")
print("--------------------------------------")

for result in results:
    print(f"\nAffinity: {result['affinity']}")
    print(f"Gamma: {result['gamma']}")
    print(f"Neighbors: {result['neighbors']}")
    print(f"ARI Score: {result['ari']:.4f}")
    print(f"Silhouette Score: {result['silhouette']:.4f}")
    print(f"Execution Time: {result['time']:.5f} seconds")

# STEP 5: Select Best Configuration
best_result = max(
    results,
    key=lambda item: item["ari"]
)

print("\nBEST CONFIGURATION")
print("------------------")
print("Affinity:", best_result["affinity"])
print("Gamma:", best_result["gamma"])
print("ARI:", round(best_result["ari"], 4))
print("Silhouette:", round(best_result["silhouette"], 4))

# STEP 6: Plot ARI Comparison
labels_for_plot = [
    f"{r['affinity']}\nGamma={r['gamma']}"
    for r in results
]

ari_values = [r["ari"] for r in results]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].bar(labels_for_plot, ari_values)
axes[0].set_title("ARI Comparison")
axes[0].set_ylabel("Adjusted Rand Index")
axes[0].set_ylim(0, 1.1)
axes[0].grid(axis="y")

# STEP 7: Visualize Best Clustering
axes[1].scatter(
    X[:, 0],
    X[:, 1],
    c=best_result["labels"],
    cmap="viridis",
    s=35,
    edgecolors="black",
    linewidths=0.3
)

axes[1].set_title(
    f"Best Spectral Clustering\n"
    f"{best_result['affinity']} | "
    f"ARI={best_result['ari']:.3f}"
)

axes[1].set_xlabel("Feature 1")
axes[1].set_ylabel("Feature 2")
axes[1].grid(True)

plt.suptitle("Complete Spectral Clustering Project")
plt.tight_layout()
plt.show()

print("\nComplete Spectral Clustering Project Executed Successfully!")
