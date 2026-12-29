
import time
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

# STEP 2: Define Affinity Methods
affinity_methods = [
    {
        "name": "Nearest Neighbors",
        "affinity": "nearest_neighbors",
        "n_neighbors": 15
    },
    {
        "name": "RBF Kernel",
        "affinity": "rbf",
        "gamma": 1.0
    }
]

results = []
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# STEP 3: Train and Compare Models
for index, config in enumerate(affinity_methods):

    start_time = time.perf_counter()

    model = SpectralClustering(
        n_clusters=2,
        affinity=config["affinity"],
        n_neighbors=config.get("n_neighbors", 10),
        gamma=config.get("gamma", 1.0),
        assign_labels="kmeans",
        random_state=42
    )

    predicted_labels = model.fit_predict(X)

    execution_time = time.perf_counter() - start_time

    # STEP 4: Evaluate Model
    ari = adjusted_rand_score(
        true_labels,
        predicted_labels
    )

    silhouette = silhouette_score(
        X,
        predicted_labels
    )

    results.append({
        "method": config["name"],
        "ari": ari,
        "silhouette": silhouette,
        "time": execution_time
    })

    # STEP 5: Visualize Clusters
    axes[index].scatter(
        X[:, 0],
        X[:, 1],
        c=predicted_labels,
        cmap="viridis",
        s=35,
        edgecolors="black",
        linewidths=0.3
    )

    axes[index].set_title(config["name"])
    axes[index].set_xlabel("Feature 1")
    axes[index].set_ylabel("Feature 2")
    axes[index].grid(True)

# STEP 6: Display Comparison
print("SPECTRAL AFFINITY METHOD COMPARISON")
print("-----------------------------------")
print("Total Data Points:", len(X))

for result in results:
    print("\nAffinity Method:", result["method"])
    print("Adjusted Rand Index:", round(result["ari"], 4))
    print("Silhouette Score:", round(result["silhouette"], 4))
    print("Execution Time:", round(result["time"], 4), "seconds")

# STEP 7: Identify Best Method by ARI
best_result = max(results, key=lambda item: item["ari"])

print("\nBEST METHOD BASED ON ARI")
print("------------------------")
print("Method:", best_result["method"])
print("ARI Score:", round(best_result["ari"], 4))

plt.suptitle("Spectral Clustering – Affinity Comparison")
plt.tight_layout()
plt.show()

print("\nAffinity Comparison Completed Successfully!")
