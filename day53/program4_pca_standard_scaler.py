
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Load dataset
iris = load_iris()
X = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# PCA without scaling
pca_original = PCA(n_components=2)
X_original_pca = pca_original.fit_transform(X)

# Standardize dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA after scaling
pca_scaled = PCA(n_components=2)
X_scaled_pca = pca_scaled.fit_transform(X_scaled)

# Display explained variance
print("PCA WITHOUT STANDARDIZATION")
print("---------------------------")
print(
    pca_original.explained_variance_ratio_.round(4)
)

print("\nPCA WITH STANDARDIZATION")
print("------------------------")
print(
    pca_scaled.explained_variance_ratio_.round(4)
)

print("\nCOMPARISON")
print("Original Data Variance Retained:",
      round(sum(pca_original.explained_variance_ratio_) * 100, 2), "%")

print("Scaled Data Variance Retained:",
      round(sum(pca_scaled.explained_variance_ratio_) * 100, 2), "%")

print("\nPCA Scaling Comparison Completed!")
