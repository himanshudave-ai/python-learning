
import time
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import Birch
from sklearn.metrics import adjusted_rand_score, silhouette_score

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=800,
    centers=5,
    cluster_std=1.2,
    random_state=42
)

# STEP 2: Define Branching Factors
branching_factors = [10, 20, 30, 50, 75, 100, 150]

results = []

# STEP 3: Train BIRCH Models
for factor in branching_factors:

    start_time = time.time()

    model = Birch(
        threshold=0.5,
        branching_factor=factor,
        n_clusters=5
    )

    labels = model.fit_predict(X)

    execution_time = time.time() - start_time

    subclusters = model.subcluster_centers_.shape[0]
    clusters = len(set(labels))

    ari = adjusted_rand_score(y, labels)

    silhouette = silhouette_score(X, labels)

    results.append({
        "factor": factor,
        "subclusters": subclusters,
        "clusters": clusters,
        "ari": ari,
        "silhouette": silhouette,
        "time": execution_time
    })

# STEP 4: Display Results
print("BIRCH BRANCHING FACTOR OPTIMIZATION")
print("--------------------------------------")

for result in results:

    print(f"\nBranching Factor: {result['factor']}")
    print("CF Subclusters:", result["subclusters"])
    print("Final Clusters:", result["clusters"])
    print("ARI:", round(result["ari"], 4))
    print("Silhouette:", round(result["silhouette"], 4))
    print("Execution Time:", round(result["time"], 5), "seconds")

# STEP 5: Identify Best Configuration
best_result = max(results, key=lambda item: item["ari"])

print("\nBEST CONFIGURATION BASED ON ARI")
print("--------------------------------------")
print("Branching Factor:", best_result["factor"])
print("ARI:", round(best_result["ari"], 4))
print("CF Subclusters:", best_result["subclusters"])

# STEP 6: Prepare Visualization
factors = [r["factor"] for r in results]
subclusters = [r["subclusters"] for r in results]
ari_scores = [r["ari"] for r in results]
silhouette_scores = [r["silhouette"] for r in results]
times = [r["time"] for r in results]

# STEP 7: Plot Results
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

axes[0, 0].plot(factors, subclusters, marker="o")
axes[0, 0].set_title("CF Subclusters vs Branching Factor")
axes[0, 0].set_xlabel("Branching Factor")
axes[0, 0].set_ylabel("Number of CF Subclusters")
axes[0, 0].grid(True)

axes[0, 1].plot(factors, ari_scores, marker="o")
axes[0, 1].set_title("ARI vs Branching Factor")
axes[0, 1].set_xlabel("Branching Factor")
axes[0, 1].set_ylabel("ARI")
axes[0, 1].grid(True)

axes[1, 0].plot(factors, silhouette_scores, marker="o")
axes[1, 0].set_title("Silhouette vs Branching Factor")
axes[1, 0].set_xlabel("Branching Factor")
axes[1, 0].set_ylabel("Silhouette Score")
axes[1, 0].grid(True)

axes[1, 1].plot(factors, times, marker="o")
axes[1, 1].set_title("Execution Time vs Branching Factor")
axes[1, 1].set_xlabel("Branching Factor")
axes[1, 1].set_ylabel("Seconds")
axes[1, 1].grid(True)

plt.suptitle("BIRCH Branching Factor Optimization")
plt.tight_layout()
plt.show()

print("\nBIRCH Branching Factor Optimization Completed Successfully!")
