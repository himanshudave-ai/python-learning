
import time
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

# STEP 2: Define Label Assignment Methods
methods = ["kmeans", "discretize", "cluster_qr"]

results = []

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# STEP 3: Train and Evaluate Each Method
for index, method in enumerate(methods):

    start_time = time.perf_counter()

    model = SpectralClustering(
        n_clusters=2,
        affinity="rbf",
        gamma=20,
        assign_labels=method,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X)

    execution_time = time.perf_counter() - start_time

    ari = adjusted_rand_score(true_labels, labels)
    silhouette = silhouette_score(X, labels)

    results.append({
        "method": method,
        "ari": ari,
        "silhouette": silhouette,
        "time": execution_time
    })

    # STEP 4: Visualize Results
    axes[index].scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=35,
        edgecolors="black",
        linewidths=0.3
    )

    axes[index].set_title(
        f"{method.upper()}\nARI = {ari:.3f}"
    )

    axes[index].set_xlabel("Feature 1")
    axes[index].set_ylabel("Feature 2")
    axes[index].grid(True)

# STEP 5: Display Evaluation
print("SPECTRAL LABEL ASSIGNMENT COMPARISON")
print("------------------------------------")

for result in results:
    print(f"\nMethod: {result['method']}")
    print(f"ARI Score: {result['ari']:.4f}")
    print(f"Silhouette Score: {result['silhouette']:.4f}")
    print(f"Execution Time: {result['time']:.5f} seconds")

# STEP 6: Identify Best Method
best_method = max(results, key=lambda item: item["ari"])

print("\nBEST LABEL ASSIGNMENT METHOD")
print("----------------------------")
print("Method:", best_method["method"])
print("ARI Score:", round(best_method["ari"], 4))

# STEP 7: Display Visualization
plt.suptitle("Spectral Clustering - Label Assignment Comparison")
plt.tight_layout()
plt.show()

print("\nLabel Assignment Comparison Completed Successfully!")
