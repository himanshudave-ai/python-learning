
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# STEP 1: Generate Sample Dataset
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

# STEP 3: Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# STEP 4: Visualize PCA Results
plt.figure(figsize=(10, 7))

scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=y,
    cmap="viridis",
    s=50,
    edgecolors="black"
)

plt.title("PCA – 2D Data Visualization", fontsize=15)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.colorbar(scatter, label="Class")
plt.grid(True)

plt.tight_layout()
plt.show()

print("PCA Visualization Completed Successfully!")
