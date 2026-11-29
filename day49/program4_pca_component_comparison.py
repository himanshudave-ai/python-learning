
import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load Iris dataset
iris = load_iris()
X = iris.data

# Standardize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Compare different PCA components
print("PCA COMPONENT COMPARISON")
print("------------------------")

for n in range(1, 5):

    pca = PCA(n_components=n)
    X_reduced = pca.fit_transform(X_scaled)

    variance = sum(pca.explained_variance_ratio_) * 100

    print("\nNumber of Components:", n)
    print("Reduced Shape:", X_reduced.shape)
    print("Explained Variance:",
          round(variance, 2), "%")

print("\nOriginal Features:", X.shape[1])
print("PCA Comparison Completed!")
