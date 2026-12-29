
import time
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score

# STEP 1: Generate Dataset
X, true_labels = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Define Gamma Values
gamma_values = [0.1, 0.5, 1, 5, 10, 20]

results = []

# STEP 3: Train Spectral Clustering for Each Gamma
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()

for index, gamma in enumerate(gamma_values):

    start_time = time.perf_counter()

    model = SpectralClustering(
        n_clusters=2,
        affinity="rbf",
        gamma=gamma,
        assign_labels="kmeans",
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(X)

    execution_time = time.perf_counter() - start_time

    ari = adjusted_rand_score(true_labels, labels)
    silhouette = silhouette_score(X, labels)

    results.append({
        "gamma": gamma,
        "ari": ari,
        "silhouette": silhouette,
        "time": execution_time
    })

    # STEP 4: Visualize Clusters
    axes[index].scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=30,
        edgecolors="black",
        linewidths=0.3
    )

    axes[index].set_title(
        f"Gamma = {gamma}\nARI = {ari:.3f}"
    )

    axes[index].set_xlabel("Feature 1")
    axes[index].set_ylabel("Feature 2")
    axes[index].grid(True)

# STEP 5: Display Comparison
print("SPECTRAL CLUSTERING - GAMMA OPTIMIZATION")
print("----------------------------------------")

for result in results:
    print(f"\nGamma: {result['gamma']}")
    print(f"ARI Score: {result['ari']:.4f}")
    print(f"Silhouette Score: {result['silhouette']:.4f}")
    print(f"Execution Time: {result['time']:.5f} seconds")

# STEP 6: Identify Best Gamma Based on ARI
best_result = max(results, key=lambda item: item["ari"])

print("\nBEST GAMMA BASED ON ARI")
print("-----------------------")
print("Best Gamma:", best_result["gamma"])
print("Best ARI:", round(best_result["ari"], 4))

# STEP 7: Plot Results
plt.suptitle("Spectral Clustering - Gamma Optimization")
plt.tight_layout()
plt.show()

gammas = [item["gamma"] for item in results]
ari_scores = [item["ari"] for item in results]
silhouette_scores = [item["silhouette"] for item in results]

plt.figure(figsize=(9, 5))

plt.plot(
    gammas,
    ari_scores,
    marker="o",
    label="ARI Score"
)

plt.plot(
    gammas,
    silhouette_scores,
    marker="s",
    label="Silhouette Score"
)

plt.xscale("log")
plt.xlabel("RBF Gamma (Log Scale)")
plt.ylabel("Score")
plt.title("Gamma vs Clustering Quality")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nGamma Optimization Completed Successfully!")
