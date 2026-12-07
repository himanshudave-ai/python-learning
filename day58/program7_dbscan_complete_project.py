
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

# Step 1: Load Dataset
iris = load_iris()
X = iris.data

# Step 2: Standardize Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("COMPLETE DBSCAN CLUSTERING PROJECT")
print("----------------------------------")
print("Dataset:", "Iris")
print("Original Data Shape:", X.shape)

# Step 3: Test Different Epsilon Values
eps_values = [0.3, 0.5, 0.8, 1.0, 1.2]

best_score = -1
best_eps = None

print("\nEPSILON COMPARISON")
print("------------------")

for eps in eps_values:

    model = DBSCAN(
        eps=eps,
        min_samples=5
    )

    labels = model.fit_predict(X_scaled)

    unique_labels = set(labels)

    n_clusters = len(unique_labels) - (
        1 if -1 in labels else 0
    )

    n_noise = list(labels).count(-1)

    # Calculate Silhouette Score
    non_noise = labels != -1
    valid_labels = labels[non_noise]
    valid_data = X_scaled[non_noise]

    score = -1

    if (
        len(set(valid_labels)) >= 2
        and len(valid_labels) > len(set(valid_labels))
    ):
        score = silhouette_score(
            valid_data,
            valid_labels
        )

    print(
        f"eps={eps}, "
        f"Clusters={n_clusters}, "
        f"Noise={n_noise}, "
        f"Score={score:.4f}"
    )

    if score > best_score:
        best_score = score
        best_eps = eps

# Step 4: Apply Best DBSCAN Model
print("\nFINAL MODEL")
print("-----------")

final_model = DBSCAN(
    eps=best_eps,
    min_samples=5
)

final_labels = final_model.fit_predict(X_scaled)

clusters = sorted(set(final_labels))

n_clusters = len(clusters) - (
    1 if -1 in clusters else 0
)

n_noise = list(final_labels).count(-1)

print("Best Epsilon:", best_eps)
print("Best Silhouette Score:", round(best_score, 4))
print("Total Clusters:", n_clusters)
print("Total Noise Points:", n_noise)

# Step 5: Display Cluster Details
print("\nCLUSTER DETAILS")
print("---------------")

for cluster in clusters:

    count = sum(final_labels == cluster)

    if cluster == -1:
        print("Noise Points:", count)
    else:
        print(f"Cluster {cluster}: {count} samples")

# Step 6: Visualize Final Clusters
plt.figure(figsize=(9, 6))

scatter = plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=final_labels,
    cmap="viridis",
    s=50
)

plt.title("Complete DBSCAN Project - Iris Dataset")
plt.xlabel("Scaled Sepal Length")
plt.ylabel("Scaled Sepal Width")
plt.colorbar(scatter, label="Cluster")
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nDBSCAN PROJECT COMPLETED SUCCESSFULLY!")
