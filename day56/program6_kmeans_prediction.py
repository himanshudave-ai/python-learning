
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

# Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    random_state=42
)

# Train K-Means Model
kmeans = KMeans(
    n_clusters=4,
    init="k-means++",
    n_init=10,
    random_state=42
)

kmeans.fit(X)

# Create New Data Points
new_points = [
    [0, 0],
    [5, 5],
    [-5, 5],
    [5, -5]
]

# Predict Clusters
predictions = kmeans.predict(new_points)

print("K-MEANS NEW DATA PREDICTION")
print("---------------------------")

for point, cluster in zip(new_points, predictions):
    print(f"Point {point} belongs to Cluster {cluster}")

# Visualization
plt.scatter(
    X[:, 0],
    X[:, 1],
    c=kmeans.labels_,
    cmap="viridis",
    alpha=0.5,
    label="Training Data"
)

plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    marker="X",
    s=200,
    color="red",
    label="Centroids"
)

plt.scatter(
    [p[0] for p in new_points],
    [p[1] for p in new_points],
    marker="*",
    s=250,
    color="black",
    label="New Data Points"
)

plt.title("K-Means New Data Prediction")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)

plt.show()

print("\nPrediction Completed Successfully!")
