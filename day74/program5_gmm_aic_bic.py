
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# STEP 1: Generate Sample Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=1.0,
    random_state=42
)

# STEP 2: Test Different Components
components = range(1, 9)

aic_scores = []
bic_scores = []

for n in components:

    model = GaussianMixture(
        n_components=n,
        covariance_type="full",
        random_state=42
    )

    model.fit(X)

    aic_scores.append(model.aic(X))
    bic_scores.append(model.bic(X))

# STEP 3: Display Scores
print("GMM MODEL SELECTION RESULTS")
print("---------------------------")

for n, aic, bic in zip(
    components, aic_scores, bic_scores
):
    print(
        f"Components: {n} | "
        f"AIC: {aic:.2f} | "
        f"BIC: {bic:.2f}"
    )

# STEP 4: Plot AIC and BIC
plt.figure(figsize=(10, 6))

plt.plot(
    components,
    aic_scores,
    marker="o",
    label="AIC"
)

plt.plot(
    components,
    bic_scores,
    marker="s",
    label="BIC"
)

plt.xlabel("Number of Components")
plt.ylabel("Score")
plt.title("GMM Model Selection using AIC and BIC")

plt.xticks(list(components))
plt.legend()
plt.grid(True)
plt.show()

# STEP 5: Find Best Models
best_aic = list(components)[aic_scores.index(min(aic_scores))]
best_bic = list(components)[bic_scores.index(min(bic_scores))]

print("\nBest Components according to AIC:", best_aic)
print("Best Components according to BIC:", best_bic)

print("\nGMM Model Selection Completed Successfully!")
