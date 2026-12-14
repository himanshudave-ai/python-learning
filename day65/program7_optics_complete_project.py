
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import OPTICS
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Scale Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 3: Apply OPTICS
model = OPTICS(
    min_samples=5,
    max_eps=np.inf,
    cluster_method="xi",
    xi=0.05
)

labels = model.fit_predict(X_scaled)

# STEP 4: Calculate Results
clusters = set(labels) - {-1}
cluster_count = len(clusters)
noise_count = np.sum(labels == -1)

print("OPTICS CLUSTERING PROJECT")
print("-------------------------")
print("Total Data Points:", len(X))
print("Number of Clusters:", cluster_count)
print("Noise Points:", noise_count)

for cluster in sorted(clusters):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

# STEP 5: Calculate Silhouette Score
if cluster_count >= 2:
    score = silhouette_score(
        X_scaled[labels != -1],
        labels[labels != -1]
    )
    print("Silhouette Score:", round(score, 3))
else:
    print("Silhouette Score: Not available")

# STEP 6: Cluster Visualization
plt.figure(figsize=(9, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    edgecolors="black"
)

plt.title("Complete OPTICS Clustering Project")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.colorbar(label="Cluster")
plt.grid(True)
plt.show()

# STEP 7: Reachability Plot
reachability = model.reachability_[model.ordering_]

plt.figure(figsize=(9, 5))
plt.plot(reachability)
plt.title("OPTICS Reachability Plot")
plt.xlabel("Ordered Data Points")
plt.ylabel("Reachability Distance")
plt.grid(True)
plt.show()

# STEP 8: Final Summary
print("\nPROJECT SUMMARY")
print("----------------")
print("Algorithm: OPTICS")
print("Cluster Method: Xi")
print("Minimum Samples:", model.min_samples)
print("Project Status: Successfully Completed!")

print("\nOPTICS PROJECT COMPLETED!")
