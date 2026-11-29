
import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load Iris dataset
iris = load_iris()
X = iris.data

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Display results
print("BASIC PRINCIPAL COMPONENT ANALYSIS")
print("----------------------------------")

print("Original Dataset Shape:", X.shape)
print("Reduced Dataset Shape:", X_pca.shape)

print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("\nTotal Explained Variance:",
      round(sum(pca.explained_variance_ratio_) * 100, 2), "%")

print("\nFirst 5 Reduced Samples:")
print(X_pca[:5])
