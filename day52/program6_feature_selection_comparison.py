
from sklearn.datasets import load_iris
from sklearn.feature_selection import SelectKBest, f_classif, RFE, SelectFromModel
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

# Load dataset
iris = load_iris()

X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

# Technique 1: SelectKBest
kbest = SelectKBest(score_func=f_classif, k=2)
kbest.fit(X, y)

kbest_features = X.columns[kbest.get_support()].tolist()

# Technique 2: RFE
model = RandomForestClassifier(n_estimators=100, random_state=42)

rfe = RFE(estimator=model, n_features_to_select=2)
rfe.fit(X, y)

rfe_features = X.columns[rfe.get_support()].tolist()

# Technique 3: SelectFromModel
selector = SelectFromModel(
    estimator=RandomForestClassifier(n_estimators=100, random_state=42),
    threshold="mean"
)

selector.fit(X, y)

model_features = X.columns[selector.get_support()].tolist()

# Display comparison
print("FEATURE SELECTION COMPARISON")
print("----------------------------")

print("\nSelectKBest:")
print(kbest_features)

print("\nRecursive Feature Elimination:")
print(rfe_features)

print("\nSelectFromModel:")
print(model_features)

print("\nSUMMARY")
print("-------")
print("SelectKBest selected:", len(kbest_features))
print("RFE selected:", len(rfe_features))
print("SelectFromModel selected:", len(model_features))

print("\nComparison Completed!")
