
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

# Apply PCA with all components
pca = PCA()
pca.fit(X_scaled)

# Display explained variance
print("PCA EXPLAINED VARIANCE ANALYSIS")
print("--------------------------------")

for i, variance in enumerate(pca.explained_variance_ratio_):
    print("Principal Component", i + 1, ":",
          round(variance * 100, 2), "%")

# Calculate cumulative variance
cumulative_variance = np.cumsum(
    pca.explained_variance_ratio_
)

print("\nCumulative Explained Variance:")

for i, variance in enumerate(cumulative_variance):
    print("First", i + 1, "Components:",
          round(variance * 100, 2), "%")

# Find components needed for 95% variance
required_components = np.argmax(
    cumulative_variance >= 0.95
) + 1

print("\nComponents Required for 95% Variance:",
      required_components)
