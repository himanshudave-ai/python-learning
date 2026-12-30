
import time
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import Birch
from sklearn.metrics import adjusted_rand_score, silhouette_score

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=600,
    centers=4,
    cluster_std=1.0,
    random_state=42
)

# STEP 2: Define Threshold Values
thresholds = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]

results = []

# STEP 3: Train BIRCH with Different Thresholds
for threshold in thresholds:

    start_time = time.time()

    model = Birch(
        threshold=threshold,
        branching_factor=50,
        n_clusters=4
    )

    labels = model.fit_predict(X)

    execution_time = time.time() - start_time

    number_of_clusters = len(set(labels))

    ari = adjusted_rand_score(y, labels)

    if 2 <= number_of_clusters < len(X):
        silhouette = silhouette_score(X, labels)
    else:
        silhouette = np.nan

    results.append({
        "threshold": threshold,
        "clusters": number_of_clusters,
        "ari": ari,
        "silhouette": silhouette,
        "time": execution_time
    })

# STEP 4: Display Results
print("BIRCH THRESHOLD OPTIMIZATION")
print("--------------------------------")

for result in results:

    print(f"\nThreshold: {result['threshold']}")
    print("Clusters:", result["clusters"])
    print("ARI:", round(result["ari"], 4))
    print("Silhouette:", round(result["silhouette"], 4)
          if np.isfinite(result["silhouette"]) else "N/A")
    print("Execution Time:", round(result["time"], 5), "seconds")

# STEP 5: Identify Best Threshold
best_result = max(results, key=lambda item: item["ari"])

print("\nBEST THRESHOLD BASED ON ARI")
print("--------------------------------")
print("Threshold:", best_result["threshold"])
print("ARI:", round(best_result["ari"], 4))
print("Clusters:", best_result["clusters"])

# STEP 6: Prepare Plot Data
threshold_values = [r["threshold"] for r in results]
ari_values = [r["ari"] for r in results]
silhouette_values = [r["silhouette"] for r in results]
time_values = [r["time"] for r in results]
cluster_values = [r["clusters"] for r in results]

# STEP 7: Visualize Optimization Results
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

axes[0, 0].plot(threshold_values, ari_values, marker="o")
axes[0, 0].set_title("ARI vs Threshold")
axes[0, 0].set_xlabel("Threshold")
axes[0, 0].set_ylabel("ARI")
axes[0, 0].grid(True)

axes[0, 1].plot(threshold_values, silhouette_values, marker="o")
axes[0, 1].set_title("Silhouette Score vs Threshold")
axes[0, 1].set_xlabel("Threshold")
axes[0, 1].set_ylabel("Silhouette Score")
axes[0, 1].grid(True)

axes[1, 0].plot(threshold_values, time_values, marker="o")
axes[1, 0].set_title("Execution Time vs Threshold")
axes[1, 0].set_xlabel("Threshold")
axes[1, 0].set_ylabel("Seconds")
axes[1, 0].grid(True)

axes[1, 1].plot(
    threshold_values,
    cluster_values,
    marker="o"
)
axes[1, 1].set_title("Number of Clusters vs Threshold")
axes[1, 1].set_xlabel("Threshold")
axes[1, 1].set_ylabel("Number of Clusters")
axes[1, 1].grid(True)

plt.suptitle("BIRCH Threshold Optimization Analysis")
plt.tight_layout()
plt.show()

print("\nBIRCH Threshold Optimization Completed Successfully!")
