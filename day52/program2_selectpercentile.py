
from sklearn.datasets import load_iris
from sklearn.feature_selection import SelectPercentile, f_classif
import pandas as pd

# Load dataset
iris = load_iris()

X = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

y = iris.target

# Apply SelectPercentile
selector = SelectPercentile(
    score_func=f_classif,
    percentile=75
)

X_selected = selector.fit_transform(X, y)

# Get selected feature names
selected_features = X.columns[
    selector.get_support()
]

# Display feature scores
print("SELECTPERCENTILE FEATURE SELECTION")
print("----------------------------------")

scores = pd.DataFrame({
    "Feature": X.columns,
    "Score": selector.scores_,
    "Selected": selector.get_support()
})

print(scores.sort_values(
    by="Score",
    ascending=False
))

print("\nSELECTED FEATURES:")
for feature in selected_features:
    print(feature)

print("\nOriginal Features:", X.shape[1])
print("Selected Features:", X_selected.shape[1])
