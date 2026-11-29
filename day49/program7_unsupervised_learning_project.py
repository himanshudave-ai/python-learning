
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest

# Load Iris dataset
iris = load_iris()
X = iris.data

# Standardize dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Apply K-Means clustering
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

# Detect anomalies
isolation_forest = IsolationForest(
    contamination=0.05,
    random_state=42
)

anomalies = isolation_forest.fit_predict(X_scaled)

# Display results
print("UNSUPERVISED LEARNING PROJECT")
print("-----------------------------")

print("Total Samples:", len(X))
print("Number of Clusters:", len(set(clusters)))
print("Normal Samples:", np.sum(anomalies == 1))
print("Anomalies:", np.sum(anomalies == -1))

print("\nExplained Variance by PCA:")
print(
    round(sum(pca.explained_variance_ratio_) * 100, 2),
    "%"
)

print("\nFirst 10 Sample Results:")

for i in range(10):
    print(
        "Sample:", i + 1,
        "| Cluster:", clusters[i],
        "| Status:",
        "Normal" if anomalies[i] == 1 else "Anomaly"
    )

# Visualize PCA clusters
plt.figure(figsize=(9, 6))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=clusters,
    cmap="viridis",
    s=50
)

plt.title("Iris Dataset - K-Means Clustering with PCA")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.grid(True)

plt.show()
