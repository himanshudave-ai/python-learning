
import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error

# STEP 1: Generate Dataset
X, y = make_classification(
    n_samples=300,
    n_features=5,
    n_informative=4,
    n_redundant=1,
    random_state=42
)

# STEP 2: Standardize Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 3: Test Different PCA Components
components = [1, 2, 3, 4, 5]
reconstruction_errors = []

for n in components:

    pca = PCA(n_components=n)

    # Reduce Dimensions
    X_reduced = pca.fit_transform(X_scaled)

    # Reconstruct Original Data
    X_reconstructed = pca.inverse_transform(X_reduced)

    # Calculate Reconstruction Error
    error = mean_squared_error(
        X_scaled,
        X_reconstructed
    )

    reconstruction_errors.append(error)

    print(f"Components: {n}")
    print(f"Reconstruction Error: {error:.4f}")
    print("----------------------------")

# STEP 4: Visualize Reconstruction Error
plt.figure(figsize=(9, 6))

plt.plot(
    components,
    reconstruction_errors,
    marker="o",
    linewidth=2
)

plt.xlabel("Number of Principal Components")
plt.ylabel("Mean Squared Reconstruction Error")
plt.title("PCA Reconstruction Error Analysis")

plt.xticks(components)
plt.grid(True)

plt.tight_layout()
plt.show()

print("\nPCA Reconstruction Completed Successfully!")
