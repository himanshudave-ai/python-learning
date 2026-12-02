
from sklearn.datasets import load_iris
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

# Load dataset
iris = load_iris()

X = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

y = iris.target

# Create model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Apply RFE
selector = RFE(
    estimator=model,
    n_features_to_select=2
)

selector.fit(X, y)

# Display results
results = pd.DataFrame({
    "Feature": X.columns,
    "Selected": selector.support_,
    "Ranking": selector.ranking_
})

print("RECURSIVE FEATURE ELIMINATION")
print("-----------------------------")

print(results.sort_values(
    by="Ranking"
))

print("\nSELECTED FEATURES:")

for feature in X.columns[selector.support_]:
    print(feature)

print("\nOriginal Features:", X.shape[1])
print("Selected Features:", selector.n_features_)
