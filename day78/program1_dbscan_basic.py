
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Standardize Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 3: Apply DBSCAN
model = DBSCAN(
    eps=0.3,
    min_samples=5
)

clusters = model.fit_predict(X_scaled)

# STEP 4: Display Results
unique_clusters = set(clusters)

print("BASIC DBSCAN CLUSTERING")
print("-----------------------")
print("Dataset Shape:", X_scaled.shape)
print("Number of Clusters:",
      len(unique_clusters) - (1 if -1 in clusters else 0))
print("Noise Points:", list(clusters).count(-1))

# STEP 5: Visualize Clusters
plt.figure(figsize=(9, 6))

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=clusters,
    cmap="viridis",
    s=35,
    edgecolors="black"
)

plt.title("Basic DBSCAN Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.colorbar(label="Cluster Label")
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nDBSCAN Completed Successfully!")
