
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

# Generate Sample Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=1.0,
    random_state=42
)

# Calculate Inertia for Different K Values
inertia_values = []

for k in range(1, 11):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X)

    inertia_values.append(kmeans.inertia_)

    print("K =", k, "| Inertia =", round(kmeans.inertia_, 2))

# Plot Elbow Curve
plt.figure(figsize=(9, 6))

plt.plot(
    range(1, 11),
    inertia_values,
    marker="o",
    linestyle="-"
)

plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(range(1, 11))
plt.grid(True)
plt.show()

print("\nElbow Method Analysis Completed!")
