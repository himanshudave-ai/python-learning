
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load Iris Dataset
iris = load_iris()

X = iris.data

# Standardize Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Find Optimal K using Elbow Method
inertias = []

for k in range(1, 11):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    model.fit(X_scaled)
    inertias.append(model.inertia_)

# Train Final K-Means Model
kmeans = KMeans(
    n_clusters=3,
    init="k-means++",
    n_init=10,
    random_state=42
)

labels = kmeans.fit_predict(X_scaled)

# Evaluate Model
score = silhouette_score(X_scaled, labels)

# Create Result DataFrame
results = pd.DataFrame({
    "Actual Species": iris.target_names[iris.target],
    "Cluster": labels
})

print("COMPLETE K-MEANS PROJECT")
print("------------------------")

print("\nFirst 10 Results:")
print(results.head(10))

print("\nModel Evaluation")
print("----------------")
print("Number of Clusters:", kmeans.n_clusters)
print("Inertia:", round(kmeans.inertia_, 2))
print("Silhouette Score:", round(score, 4))

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Elbow Method
axes[0].plot(
    range(1, 11),
    inertias,
    marker="o"
)

axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of Clusters")
axes[0].set_ylabel("Inertia")
axes[0].grid(True)

# Cluster Visualization
axes[1].scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="viridis"
)

axes[1].set_title("K-Means Clustering - Iris Dataset")
axes[1].set_xlabel("Sepal Length (Scaled)")
axes[1].set_ylabel("Sepal Width (Scaled)")
axes[1].grid(True)

plt.tight_layout()
plt.show()

print("\nK-Means Project Completed Successfully!")
