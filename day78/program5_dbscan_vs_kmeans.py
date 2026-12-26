
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import KMeans, DBSCAN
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

# STEP 3: Apply K-Means
kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X_scaled)

# STEP 4: Apply DBSCAN
dbscan = DBSCAN(
    eps=0.3,
    min_samples=10
)

dbscan_labels = dbscan.fit_predict(X_scaled)

# STEP 5: Create Comparison
plt.figure(figsize=(14, 6))

# K-Means Visualization
plt.subplot(1, 2, 1)

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=kmeans_labels,
    cmap="viridis",
    s=40
)

plt.title("K-Means Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

# DBSCAN Visualization
plt.subplot(1, 2, 2)

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=dbscan_labels,
    cmap="viridis",
    s=40
)

plt.title("DBSCAN Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.tight_layout()
plt.show()

# STEP 6: Print Results
print("K-MEANS vs DBSCAN")
print("-------------------")

print(
    "K-Means Clusters:",
    len(set(kmeans_labels))
)

print(
    "DBSCAN Clusters:",
    len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
)

print(
    "DBSCAN Noise Points:",
    list(dbscan_labels).count(-1)
)

print("Comparison Completed Successfully!")
