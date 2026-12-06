
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage

# Load Iris Dataset
iris = load_iris()
X = iris.data

# Standardize Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Create Linkage Matrix
linked = linkage(X_scaled, method="ward")

# Plot Dendrogram
plt.figure(figsize=(12, 6))

dendrogram(
    linked,
    truncate_mode="lastp",
    p=30,
    leaf_rotation=90,
    leaf_font_size=10
)

plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Data Points / Clusters")
plt.ylabel("Euclidean Distance")
plt.grid(axis="y")

plt.show()

print("Dendrogram Generated Successfully!")
